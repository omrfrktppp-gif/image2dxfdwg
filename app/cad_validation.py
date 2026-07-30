"""Yazılmış DXF'i geri okuyup üretim modeliyle ölçüsel olarak karşılaştırır."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from ezdxf import path as ezpath
from scipy.spatial import cKDTree

from . import quality
from .model import Document


@dataclass(frozen=True)
class CadRoundTripMetrics:
    entity_count: int
    entity_types: dict[str, int]
    layers: list[str]
    mean_deviation_mm: float
    p95_deviation_mm: float
    max_deviation_mm: float
    bbox_delta_mm: float
    width_delta_mm: float
    height_delta_mm: float
    dangling_endpoints: int
    max_endpoint_gap_mm: float
    reference_points: int
    dxf_points: int
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _densify(points: np.ndarray, step: float, closed: bool,
             max_points: int = 150000) -> np.ndarray:
    source = np.asarray(points, dtype=float)
    if len(source) < 2:
        return source
    chain = np.vstack([source, source[0]]) if closed else source
    pieces: list[np.ndarray] = []
    count_total = 0
    for start, end in zip(chain, chain[1:]):
        count = max(2, int(np.ceil(np.linalg.norm(end-start)/step))+1)
        count = min(count, 4096)
        pieces.append(np.linspace(start, end, count, endpoint=False))
        count_total += count
        if count_total >= max_points:
            break
    dense = np.vstack(pieces) if pieces else source
    if len(dense) > max_points:
        dense = dense[np.linspace(0, len(dense)-1, max_points).astype(int)]
    return dense


def _document_geometry(document: Document, step: float) -> list[np.ndarray]:
    arrays = []
    for layer in document.visible_layers():
        for region in layer.regions:
            for model_path in region.paths:
                points = quality._output_points(model_path)
                if len(points) >= 2:
                    arrays.append(_densify(points, step, model_path.closed))
    return arrays


def _entity_closed(entity) -> bool:
    kind = entity.dxftype()
    if kind in {"CIRCLE", "HATCH"}:
        return True
    if kind == "ELLIPSE":
        span = float(entity.dxf.end_param)-float(entity.dxf.start_param)
        return abs(abs(span)-2*np.pi) < 1e-7
    if kind == "LWPOLYLINE":
        return bool(entity.closed)
    if kind == "POLYLINE":
        return bool(entity.is_closed)
    if kind == "SPLINE":
        return bool(entity.closed)
    return False


def _flatten_entity(entity, tolerance: float) -> tuple[np.ndarray, bool] | None:
    try:
        path = ezpath.make_path(entity)
        vertices = list(path.flattening(
            distance=max(tolerance/5.0, 0.001), segments=8))
        points = np.asarray([(point.x, point.y) for point in vertices], float)
    except (TypeError, ValueError, AttributeError, ezdxf.DXFError):
        return None
    if len(points) < 2:
        return None
    closed = _entity_closed(entity)
    if closed and np.linalg.norm(points[0]-points[-1]) <= 1e-8:
        points = points[:-1]
    return points, closed


def _nearest_metrics(reference: np.ndarray, candidate: np.ndarray):
    forward = cKDTree(candidate).query(reference, k=1, workers=1)[0]
    backward = cKDTree(reference).query(candidate, k=1, workers=1)[0]
    distance = np.r_[forward, backward]
    return (
        float(np.mean(distance)),
        float(np.percentile(distance, 95)),
        float(np.max(distance)),
    )


def _bounds(points: np.ndarray) -> np.ndarray:
    return np.asarray([
        points[:, 0].min(), points[:, 1].min(),
        points[:, 0].max(), points[:, 1].max(),
    ])


def validate_dxf_roundtrip(
    document: Document,
    filename: str | Path,
    tolerance_mm: float | None = None,
) -> CadRoundTripMetrics:
    """DXF serileştirmesinin geometriyi ve ölçüyü bozmadığını doğrular.

    Değerlendirme yalnız DXF etiketlerini saymaz: dosyadaki gerçek LINE, ARC,
    bulge polyline, ELLIPSE ve SPLINE yolları yeniden örneklenir; kaynak iç
    modelle çift yönlü Hausdorff-benzeri mesafe ve bağlantı uçları ölçülür.
    """
    tolerance = max(float(
        tolerance_mm if tolerance_mm is not None
        else document.metadata.get("effective_fit_tol", 0.1)), 0.002)
    sample_step = max(min(tolerance/5.0, 0.02), 0.002)
    dxf = ezdxf.readfile(filename)
    entities = list(dxf.modelspace())

    reference_parts = _document_geometry(document, sample_step)
    dxf_parts: list[np.ndarray] = []
    open_endpoints: list[np.ndarray] = []
    for entity in entities:
        flattened = _flatten_entity(entity, tolerance)
        if flattened is None:
            continue
        points, closed = flattened
        dxf_parts.append(_densify(points, sample_step, closed))
        if not closed:
            open_endpoints.extend([points[0], points[-1]])

    counts = dict(sorted(Counter(e.dxftype() for e in entities).items()))
    layers = sorted({str(e.dxf.layer) for e in entities})
    if not reference_parts or not dxf_parts:
        return CadRoundTripMetrics(
            len(entities), counts, layers,
            float("inf"), float("inf"), float("inf"), float("inf"),
            float("inf"), float("inf"), len(open_endpoints), float("inf"),
            sum(map(len, reference_parts)), sum(map(len, dxf_parts)), False)

    reference = np.vstack(reference_parts)
    candidate = np.vstack(dxf_parts)
    mean, p95, maximum = _nearest_metrics(reference, candidate)
    ref_box, dxf_box = _bounds(reference), _bounds(candidate)
    box_delta = float(np.max(np.abs(ref_box-dxf_box)))
    width_delta = float(abs((ref_box[2]-ref_box[0])-(dxf_box[2]-dxf_box[0])))
    height_delta = float(abs((ref_box[3]-ref_box[1])-(dxf_box[3]-dxf_box[1])))

    dangling = 0
    max_gap = 0.0
    if len(open_endpoints) == 1:
        dangling, max_gap = 1, float("inf")
    elif len(open_endpoints) > 1:
        endpoints = np.asarray(open_endpoints, float)
        distances = cKDTree(endpoints).query(endpoints, k=2, workers=1)[0][:, 1]
        connection_limit = max(tolerance, 0.01)
        dangling = int(np.count_nonzero(distances > connection_limit))
        max_gap = float(np.max(distances))

    passed = (
        p95 <= tolerance*0.35
        and maximum <= tolerance
        and box_delta <= tolerance
        and dangling == 0
    )
    return CadRoundTripMetrics(
        len(entities), counts, layers, mean, p95, maximum, box_delta,
        width_delta, height_delta, dangling, max_gap,
        len(reference), len(candidate), passed)


def render_dxf_preview(
    filename: str | Path,
    *,
    max_side: int = 1400,
    padding: int = 48,
    line_width: int = 2,
) -> np.ndarray:
    """Diske yazılmış gerçek DXF'i yeniden okuyup temiz CAD görünümü üretir."""
    dxf = ezdxf.readfile(filename)
    paths: list[tuple[np.ndarray, bool]] = []
    for entity in dxf.modelspace():
        flattened = _flatten_entity(entity, 0.02)
        if flattened is not None:
            paths.append(flattened)
    if not paths:
        return np.full((320, 320, 4), 255, np.uint8)

    all_points = np.vstack([points for points, _closed in paths])
    bounds = _bounds(all_points)
    width = max(float(bounds[2] - bounds[0]), 1e-6)
    height = max(float(bounds[3] - bounds[1]), 1e-6)
    usable = max(64, int(max_side) - 2 * int(padding))
    scale = usable / max(width, height)
    canvas_width = max(160, int(np.ceil(width * scale)) + 2 * padding)
    canvas_height = max(160, int(np.ceil(height * scale)) + 2 * padding)
    canvas = np.full((canvas_height, canvas_width, 4), 255, np.uint8)
    for points, closed in paths:
        mapped = np.column_stack([
            padding + (points[:, 0] - bounds[0]) * scale,
            padding + (bounds[3] - points[:, 1]) * scale,
        ])
        integer = np.round(mapped).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            canvas, [integer], closed, (20, 20, 20, 255),
            max(1, int(line_width)), cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGRA2RGBA)
