"""VTracer renk/spline izlemesini ölçüsel CAD uydurmayla birleştirir.

VTracer ayrı bir süreçte çalışır. Böylece yerel Python uzantısındaki bir native
çökme ana uygulamayı kapatmaz. SVG yalnız ara taşıyıcıdır; sonuç her zaman ortak
Document/Layer/Path modeline çevrilir ve CAD toleransıyla yeniden uydurulur.
"""
from __future__ import annotations

import math

# The executable path is resolved from our own bundle and shell mode is never used.
import subprocess  # nosec B404
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path as FilePath

import cv2
import numpy as np
from defusedxml import ElementTree as SafeET
from PIL import Image
from svgpathtools import Arc as SvgArc
from svgpathtools import CubicBezier as SvgCubic
from svgpathtools import Line as SvgLine
from svgpathtools import QuadraticBezier as SvgQuadratic
from svgpathtools import parse_path

from . import contours, fitting, geometry, imaging, segmentation
from .model import Document, Layer, Path, Region


@dataclass
class _RawLoop:
    color: tuple[int, int, int]
    points_px: np.ndarray
    svg_segments: tuple


def _bundle_root() -> FilePath:
    if getattr(sys, "frozen", False):
        return FilePath(getattr(sys, "_MEIPASS", FilePath(sys.executable).parent))
    return FilePath(__file__).resolve().parents[1]


def executable_path() -> FilePath:
    return _bundle_root() / "third_party" / "vtracer" / "bin" / "vtracer.exe"


def available() -> bool:
    return executable_path().is_file()


def _hex_color(value: str | None) -> tuple[int, int, int]:
    value = (value or "#000000").strip()
    if value.startswith("#") and len(value) == 7:
        return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))
    if value.startswith("#") and len(value) == 4:
        return tuple(int(value[i] * 2, 16) for i in (1, 2, 3))
    return (0, 0, 0)


def _sample_segment(segment) -> list[complex]:
    """SVG elemanını CAD uydurmasına yetecek yoğunlukta örnekler."""
    if isinstance(segment, SvgLine):
        return [segment.start, segment.end]
    if isinstance(segment, (SvgCubic, SvgQuadratic)):
        # VTracer'ın kendi kontrol poligonu uzunluğüne göre örnekle. En az 5
        # nokta yay/Bezier tanımaya, en çok 25 nokta ise belleği sınırlamaya yarar.
        control = [segment.start]
        if isinstance(segment, SvgCubic):
            control += [segment.control1, segment.control2]
        else:
            control += [segment.control]
        control += [segment.end]
        length = sum(abs(b - a) for a, b in zip(control, control[1:]))
        count = max(5, min(25, int(math.ceil(length / 2.0)) + 1))
        return [segment.point(t) for t in np.linspace(0.0, 1.0, count)]
    if isinstance(segment, SvgArc):
        count = max(7, min(37, int(math.ceil(abs(float(segment.delta)) / 10.0)) + 1))
        return [segment.point(t) for t in np.linspace(0.0, 1.0, count)]
    return [segment.point(t) for t in np.linspace(0.0, 1.0, 9)]


def _read_svg(svg_path: FilePath, image_shape: tuple[int, int]) -> list[_RawLoop]:
    root = SafeET.parse(svg_path).getroot()
    loops: list[_RawLoop] = []
    height, width = image_shape
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "path":
            continue
        data = element.attrib.get("d")
        if not data:
            continue
        color = _hex_color(element.attrib.get("fill"))
        try:
            parsed = parse_path(data)
        # VTracer can emit an isolated malformed path while the rest remains usable.
        except Exception:  # nosec B112
            continue
        for subpath in parsed.continuous_subpaths():
            if not subpath:
                continue
            points: list[complex] = []
            for segment in subpath:
                sampled = _sample_segment(segment)
                points.extend(sampled if not points else sampled[1:])
            if len(points) < 3:
                continue
            array = np.array([[p.real, p.imag] for p in points], dtype=float)
            if np.linalg.norm(array[0] - array[-1]) <= 0.05:
                array = array[:-1]
            if len(array) < 3:
                continue
            area = abs(cv2.contourArea(array.astype(np.float32)))
            # Şeffaf hazırlama geçişine rağmen oluşabilecek tam-tuval fonunu at.
            x, y, w, h = cv2.boundingRect(array.astype(np.float32))
            covers_canvas = w >= width * 0.97 and h >= height * 0.97
            if area >= 0.5 and not covers_canvas:
                loops.append(_RawLoop(color, array, tuple(subpath)))
    return loops


def _svg_primitives(loop: _RawLoop, scale) -> list[fitting.Primitive]:
    """VTracer'ın gerçek spline elemanlarını kayıpsız biçimde mm/CAD uzayına taşır."""
    def point(value: complex) -> tuple[float, float]:
        return (
            (float(value.real) - scale.px_min_x) * scale.scale,
            (scale.px_max_y - float(value.imag)) * scale.scale,
        )

    result: list[fitting.Primitive] = []
    for segment in loop.svg_segments:
        if isinstance(segment, SvgLine):
            result.append(fitting.Line(point(segment.start), point(segment.end)))
        elif isinstance(segment, SvgCubic):
            result.append(fitting.CubicBezier(
                point(segment.start), point(segment.control1),
                point(segment.control2), point(segment.end)))
        elif isinstance(segment, SvgQuadratic):
            p0, q, p3 = segment.start, segment.control, segment.end
            c1 = p0 + (q - p0) * (2.0 / 3.0)
            c2 = p3 + (q - p3) * (2.0 / 3.0)
            result.append(fitting.CubicBezier(
                point(p0), point(c1), point(c2), point(p3)))
        elif isinstance(segment, SvgArc):
            curve_count = max(1, int(math.ceil(abs(float(segment.delta)) / 90.0)))
            for cubic in segment.as_cubic_curves(curves=curve_count):
                result.append(fitting.CubicBezier(
                    point(cubic.start), point(cubic.control1),
                    point(cubic.control2), point(cubic.end)))
    return result


def _classify_holes(loops: list[_RawLoop]) -> list[bool]:
    result: list[bool] = []
    for index, loop in enumerate(loops):
        probe = tuple(map(float, loop.points_px[0]))
        depth = 0
        for other_index, other in enumerate(loops):
            if index == other_index:
                continue
            if cv2.pointPolygonTest(
                    other.points_px.astype(np.float32), probe, False) > 0:
                depth += 1
        result.append(bool(depth % 2))
    return result


def _run_vtracer(
    rgba: np.ndarray,
    output_svg: FilePath,
    *,
    color_count: int,
    detail_sensitivity: float,
    min_area: float,
) -> None:
    exe = executable_path()
    if not exe.is_file():
        raise RuntimeError("Akıllı Logo motoru bulunamadı.")
    input_png = output_svg.with_suffix(".png")
    Image.fromarray(rgba, "RGBA").save(input_png)
    detail = float(np.clip(detail_sensitivity, 2.0, 98.0))
    speckle = int(np.clip(round(min_area * (1.05 - detail / 125.0)), 0, 128))
    segment_length = float(np.clip(10.0 - detail * 0.066, 3.5, 10.0))
    color_precision = int(np.clip(math.ceil(math.log2(max(color_count, 2))) + 3, 3, 8))
    command = [
        str(exe), str(input_png), str(output_svg),
        "--preset", "poster",
        "--colormode", "color",
        "--hierarchical", "stacked",
        "--mode", "spline",
        "--filter-speckle", str(speckle),
        "--color-precision", str(color_precision),
        "--corner-threshold", "55",
        "--segment-length", f"{segment_length:.3f}",
        "--splice-threshold", "42",
        "--path-precision", "5",
        "--max-colors", str(int(np.clip(color_count, 1, 32))),
        "--optimize", "1",
    ]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    completed = subprocess.run(  # nosec B603
        command, capture_output=True, text=True, timeout=120,
        creationflags=flags, check=False,
    )
    if completed.returncode or not output_svg.is_file():
        message = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"Akıllı Logo motoru çalışmadı: {message or completed.returncode}")


def process_smart_document(rgba: np.ndarray, settings) -> Document:
    clean = imaging.edge_preserving_cleanup(rgba, settings.denoise)
    coverage = segmentation.foreground_coverage(
        clean, settings.background_tolerance, settings.background_colors)
    # Yarı saydam kenarı kaybetmeden arka planı gerçekten şeffaflaştır.
    # Hassasiyet yükseldikçe zayıf/ince renk farkları daha görünür alpha kazanır.
    level = 1.0 - float(np.clip(settings.detail_sensitivity, 2, 98)) / 100.0
    feather = 0.16
    adjusted = np.clip((coverage - level + feather) / (2.0 * feather), 0.0, 1.0)
    prepared = clean.copy()
    prepared[:, :, 3] = np.uint8(
        np.clip(adjusted * (clean[:, :, 3].astype(float) / 255.0) * 255.0, 0, 255))

    with tempfile.TemporaryDirectory(prefix="image2dxf-vtrace-") as tmp:
        svg_path = FilePath(tmp) / "trace.svg"
        _run_vtracer(
            prepared, svg_path, color_count=settings.color_count,
            detail_sensitivity=settings.detail_sensitivity,
            min_area=settings.min_area,
        )
        loops = _read_svg(svg_path, prepared.shape[:2])
    # VTracer'ın speckle filtresi çok ince JPEG kıymıklarını bazen kapalı yol
    # olarak bırakabiliyor. Kullanıcının minimum alanı burada da kesin kuraldır.
    minimum_loop_area = max(0.5, float(settings.min_area))
    loops = [
        loop for loop in loops
        if abs(cv2.contourArea(loop.points_px.astype(np.float32)))
        >= minimum_loop_area
    ]

    if not loops:
        return Document(0.0, 0.0, metadata={"engine": "smart-logo"})
    if not settings.include_holes:
        hole_flags = _classify_holes(loops)
        loops = [loop for loop, hole in zip(loops, hole_flags) if not hole]
    hole_flags = _classify_holes(loops)

    as_contours = [
        contours.Contour(loop.points_px, hole)
        for loop, hole in zip(loops, hole_flags)
    ]
    global_scale = geometry.scale_to_mm(
        as_contours, settings.target_mm, settings.scale_ref)
    scaled = geometry.scale_to_mm_with_reference(
        as_contours, global_scale.scale, global_scale.px_min_x, global_scale.px_max_y)

    grouped: dict[tuple[int, int, int], list[tuple[int, contours.Contour]]] = {}
    for index, (loop, contour) in enumerate(zip(loops, scaled)):
        grouped.setdefault(loop.color, []).append((index, contour))

    layers: list[Layer] = []
    preview_primitives = []
    tolerance = max(float(settings.fit_tol), 0.005)
    max_fit_deviation = 0.0
    fit_strategies: dict[str, int] = {}
    for layer_id, (color, items) in enumerate(grouped.items()):
        regions = []
        for region_id, (source_index, contour) in enumerate(items):
            model_path = Path(contour.points, True, contour.is_hole)
            primitives, deviation, strategy = fitting.fit_contour_verified(
                contour.points, tolerance, 5.0, 10.0, 0.25,
                source_resolution=global_scale.scale)
            traced = _svg_primitives(loops[source_index], global_scale)
            if traced and len(traced) < len(primitives):
                traced = fitting.close_primitive_chain(
                    traced, max(tolerance*3.0, global_scale.scale*2.1))
                traced_deviation = fitting.primitive_deviation(
                    contour.points, traced, tolerance) if traced else float("inf")
                traced_limit = max(tolerance, global_scale.scale * 0.8) * 1.08
                if traced_deviation <= traced_limit:
                    primitives = traced
                    deviation = traced_deviation
                    strategy = "vtracer-bezier"
            max_fit_deviation = max(max_fit_deviation, deviation)
            fit_strategies[strategy] = fit_strategies.get(strategy, 0) + 1
            model_path.segments = fitting.primitives_to_segments(primitives)
            preview_primitives.append(primitives)
            regions.append(Region(region_id, color, [model_path]))
        layers.append(Layer(
            layer_id, f"RENK_{layer_id + 1}", color, settings.operation, regions))

    document = Document(global_scale.width_mm, global_scale.height_mm, layers)
    document.metadata.update({
        "engine": "smart-logo",
        "mm_scale": global_scale.scale,
        "px_min_x": global_scale.px_min_x,
        "px_max_y": global_scale.px_max_y,
        "effective_fit_tol": tolerance,
        "raster_resolution_mm": global_scale.scale,
        "px_contours": [
            contours.Contour(loop.points_px, hole)
            for loop, hole in zip(loops, hole_flags)
        ],
        "primitives": preview_primitives,
        "max_fit_deviation_mm": max_fit_deviation,
        "fit_strategies": fit_strategies,
    })
    return document
