"""Olceklenmis konturlari DXF dosyasina yaz (polyline veya spline).

Her kontur kapali bir egri olarak yazilir. Dis hatlar ve delikler
ayri varliklar olarak modelspace'e eklenir.

Spline modu: konturlar kontrol-noktali KAPALI periyodik B-spline olarak yazilir.
Bu, fit-point spline'in (uc nokta tekrari + closed) bazi CAD'lerde patlamasini
onler; B-spline kontrol noktalarinin disbukey zarfi icinde kalir -> tasma olmaz.
"""

from __future__ import annotations

import math
from pathlib import Path

import ezdxf
import numpy as np

from . import fitting as fit_mod
from .contours import Contour
from .model import ArcSegment, BezierSegment, Document, EllipseSegment, LineSegment

# Cikti geometri tipleri
OUT_POLYLINE = "polyline"
OUT_SPLINE = "spline"
OUT_CAD = "cad"


def _add_closed_spline(msp, pts, layer: str) -> None:
    """Noktalardan kapali, SINIRLI bir B-spline ekle.

    add_spline_control_frame: fit noktalarindan ACIK (kelepcelenmis) kontrol
    cercevesi hesaplar ve SPLINE varligina kontrol noktalarini + knot'lari
    DOGRUDAN yazar. Boylece CAD kendi yorumunu yapmaz; egri kontrol
    noktalarinin disbukey zarfinda kalir -> tasma/patlama olmaz.
    """
    # Tekrar eden ardisik noktalari ele (sifir-uzunluk segment cerceveyi bozar)
    cleaned = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - cleaned[-1][0]) > 1e-9 or abs(p[1] - cleaned[-1][1]) > 1e-9:
            cleaned.append(p)
    if len(cleaned) < 4:
        msp.add_lwpolyline(cleaned, close=True, dxfattribs={"layer": layer})
        return
    # Kapalı fit-point spline bazı CAD'lerde başlangıç noktasından orijine sıçrar.
    # Bunun yerine hata-sınırlı kübik Bézier'leri clamped B-spline olarak yaz.
    from .curve_fitting import fit as fit_beziers
    curves = fit_beziers(np.asarray(cleaned + [cleaned[0]], dtype=float), 0.05)
    for curve in curves:
        msp.add_open_spline(
            [curve.p0, curve.p1, curve.p2, curve.p3], degree=3,
            dxfattribs={"layer": layer})


def _write_primitive(msp, prim, scale: float, layer: str) -> None:
    """Tek bir CAD primitifini native DXF varligina yaz."""
    attr = {"layer": layer}
    s = scale
    if isinstance(prim, fit_mod.Line):
        msp.add_line(
            (prim.p1[0] * s, prim.p1[1] * s),
            (prim.p2[0] * s, prim.p2[1] * s),
            dxfattribs=attr,
        )
    elif isinstance(prim, fit_mod.Circle):
        msp.add_circle((prim.center[0] * s, prim.center[1] * s), prim.radius * s, dxfattribs=attr)
    elif isinstance(prim, fit_mod.Arc):
        msp.add_arc(
            (prim.center[0] * s, prim.center[1] * s),
            prim.radius * s,
            prim.start_angle,
            prim.end_angle,
            dxfattribs=attr,
        )
    elif isinstance(prim, fit_mod.Ellipse):
        msp.add_ellipse(
            (prim.center[0] * s, prim.center[1] * s),
            major_axis=(prim.major_axis[0] * s, prim.major_axis[1] * s),
            ratio=prim.ratio,
            start_param=prim.start_param,
            end_param=prim.end_param,
            dxfattribs=attr,
        )
    elif isinstance(prim, fit_mod.Spline):
        pts = [(float(x) * s, float(y) * s) for x, y in prim.points]
        if len(pts) >= 4:
            msp.add_spline_control_frame(fit_points=pts, degree=3, dxfattribs=attr)
        elif len(pts) >= 2:
            msp.add_lwpolyline(pts, dxfattribs=attr)


def write_cad_dxf(
    primitive_lists,
    path: str,
    layer: str = "OUTLINE",
    scale: float = 1.0,
) -> str:
    """CAD primitiflerini (kontur basina liste) native varliklar olarak yaz."""
    doc = ezdxf.new(setup=True)
    doc.header["$INSUNITS"] = 4
    doc.header["$MEASUREMENT"] = 1
    msp = doc.modelspace()
    if layer not in doc.layers:
        doc.layers.add(layer)
    for prims in primitive_lists:
        for prim in prims:
            _write_primitive(msp, prim, scale, layer)
    doc.saveas(path)
    return path


def write_dxf(
    contours: list[Contour],
    path: str,
    out_type: str = OUT_POLYLINE,
    layer: str = "OUTLINE",
    scale: float = 1.0,
) -> str:
    """Konturlari DXF olarak kaydet.

    Args:
        contours: mm koordinatlarinda konturlar (geometry.scale_to_mm ciktisi).
        path: hedef .dxf yolu.
        out_type: OUT_POLYLINE veya OUT_SPLINE.
        layer: katman adi.
        scale: koordinat carpani (CAD birim telafisi; 1.0 = degisiklik yok).

    Returns:
        Yazilan dosya yolu.
    """
    doc = ezdxf.new(setup=True)
    doc.header["$INSUNITS"] = 4      # 4 = milimetre
    doc.header["$MEASUREMENT"] = 1   # metrik
    msp = doc.modelspace()

    if layer not in doc.layers:
        doc.layers.add(layer)

    for c in contours:
        pts = [(float(x) * scale, float(y) * scale) for x, y in c.points]
        if len(pts) < 3:
            continue

        if out_type == OUT_SPLINE:
            _add_closed_spline(msp, pts, layer)
        else:
            msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": layer})

    doc.saveas(path)
    return path


def _safe_layer_name(name: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
    return cleaned[:255] or "LAYER"


def _write_model_path(msp, path, layer: str, profile: str) -> None:
    if profile == "r12":
        msp.add_polyline2d([(float(x), float(y)) for x, y in path.points],
                           close=path.closed, dxfattribs={"layer": layer})
        return
    if profile == "polyline" or not path.segments:
        msp.add_lwpolyline([(float(x), float(y)) for x, y in path.points],
                           close=path.closed, dxfattribs={"layer": layer})
        return
    if profile == "spline":
        _add_closed_spline(
            msp, [(float(x), float(y)) for x, y in path.points], layer)
        return
    # Bağlı LINE+ARC zinciri DXF bulge gösterimiyle tek ve kayıpsız
    # LWPOLYLINE olur. Bu hem yuvarlatılmış köşeleri gerçek yay olarak korur
    # hem yüzlerce ayrı CAD varlığını tek kesintisiz üretim yoluna indirir.
    analytic = _line_arc_polyline_vertices(path)
    if analytic is not None:
        msp.add_lwpolyline(
            analytic, format="xyb", close=path.closed,
            dxfattribs={"layer": layer})
        return

    def write_bezier_run(run):
        if not run:
            return
        # Parçalı kübik Bézier = iç knot çokluğu 3 olan tek clamped B-spline.
        # Kontrol noktaları ve knotlar doğrudan yazıldığı için dönüşüm kayıpsızdır.
        controls = [
            run[0].start, run[0].control1, run[0].control2, run[0].end]
        for curve in run[1:]:
            if not np.allclose(controls[-1], curve.start, atol=1e-7):
                msp.add_open_spline(
                    controls, degree=3, dxfattribs={"layer": layer})
                controls = [
                    curve.start, curve.control1, curve.control2, curve.end]
            else:
                controls.extend([curve.control1, curve.control2, curve.end])
        span_count = (len(controls)-1)//3
        knots = ([0.0]*4
                 + [float(k) for k in range(1, span_count) for _ in range(3)]
                 + [float(span_count)]*4)
        msp.add_open_spline(
            controls, degree=3, knots=knots, dxfattribs={"layer": layer})

    def write_single(segment):
        attr = {"layer": layer}
        if isinstance(segment, LineSegment):
            msp.add_line(segment.start, segment.end, dxfattribs=attr)
        elif isinstance(segment, ArcSegment):
            if abs(segment.end_angle - segment.start_angle) >= 359.999:
                msp.add_circle(segment.center, segment.radius, dxfattribs=attr)
            elif segment.end_angle < segment.start_angle:
                # Bağımsız DXF ARC yalnız CCW; ters uçlar aynı geometrik
                # yayı verir. Bağlı yollarda yön bulge işaretinde korunur.
                msp.add_arc(segment.center, segment.radius, segment.end_angle,
                            segment.start_angle, dxfattribs=attr)
            else:
                msp.add_arc(segment.center, segment.radius, segment.start_angle,
                            segment.end_angle, dxfattribs=attr)
        elif isinstance(segment, EllipseSegment):
            msp.add_ellipse(segment.center, major_axis=segment.major_axis,
                            ratio=segment.ratio, start_param=segment.start_param,
                            end_param=segment.end_param, dxfattribs=attr)
        else:
            msp.add_lwpolyline(path.points, close=path.closed, dxfattribs=attr)

    def write_analytic_run(run):
        if not run:
            return
        vertices = _line_arc_vertices(run, closed=False)
        if vertices is not None:
            msp.add_lwpolyline(
                vertices, format="xyb", close=False,
                dxfattribs={"layer": layer})
        else:
            for item in run:
                write_single(item)

    bezier_run = []
    analytic_run = []
    for segment in path.segments:
        if isinstance(segment, BezierSegment):
            write_analytic_run(analytic_run)
            analytic_run = []
            bezier_run.append(segment)
            continue
        write_bezier_run(bezier_run)
        bezier_run = []
        if isinstance(segment, (LineSegment, ArcSegment)):
            analytic_run.append(segment)
        else:
            write_analytic_run(analytic_run)
            analytic_run = []
            write_single(segment)
    write_bezier_run(bezier_run)
    write_analytic_run(analytic_run)


def _line_arc_vertices(segments, closed: bool):
    if not segments or not all(
            isinstance(segment, (LineSegment, ArcSegment))
            for segment in segments):
        return None
    if any(isinstance(segment, ArcSegment)
           and abs(segment.end_angle-segment.start_angle) >= 359.999
           for segment in segments):
        return None

    tolerance = 1e-5
    current = np.asarray(segments[0].start, dtype=float)
    first = current.copy()
    vertices = []
    for segment in segments:
        start = np.asarray(segment.start, dtype=float)
        end = np.asarray(segment.end, dtype=float)
        if isinstance(segment, LineSegment):
            if np.linalg.norm(current-start) <= tolerance:
                next_point = end
            elif np.linalg.norm(current-end) <= tolerance:
                next_point = start
            else:
                return None
            bulge = 0.0
        else:
            span = segment.end_angle-segment.start_angle
            if np.linalg.norm(current-start) <= tolerance:
                next_point = end
                bulge = math.tan(math.radians(span)/4.0)
            elif np.linalg.norm(current-end) <= tolerance:
                next_point = start
                bulge = -math.tan(math.radians(span)/4.0)
            else:
                return None
        vertices.append((float(current[0]), float(current[1]), float(bulge)))
        current = next_point
    if closed and np.linalg.norm(current-first) > tolerance:
        return None
    if not closed:
        vertices.append((float(current[0]), float(current[1]), 0.0))
    return vertices


def _line_arc_polyline_vertices(path):
    return _line_arc_vertices(path.segments, path.closed)


def write_document_dxf(
    document: Document, path: str | Path, profile: str = "r2018",
    separate: bool = False,
) -> list[Path]:
    """Katmanlı belgeyi R2018 CAD veya sade R12 lazer profiliyle yazar."""
    destination = Path(path)
    layers = document.visible_layers()
    batches = [[layer] for layer in layers] if separate else [layers]
    outputs = []
    for selected in batches:
        suffix = "_" + _safe_layer_name(selected[0].name) if separate else ""
        target = destination.with_name(destination.stem + suffix).with_suffix(".dxf")
        doc = ezdxf.new("R12" if profile == "r12" else "R2018", setup=profile != "r12")
        doc.header["$INSUNITS"] = 4
        doc.header["$MEASUREMENT"] = 1
        msp = doc.modelspace()
        for layer in selected:
            name = _safe_layer_name(layer.name)
            if name not in doc.layers:
                doc.layers.add(name, color=7)
            for region in layer.regions:
                for model_path in region.paths:
                    _write_model_path(msp, model_path, name, profile)
        doc.saveas(target)
        outputs.append(target)
    return outputs


def estimate_document_entities(document: Document, profile: str = "r2018") -> int:
    """Yazmadan önce DXF'te oluşacak varlık sayısını hesaplar."""
    total = 0
    for layer in document.visible_layers():
        for region in layer.regions:
            for path in region.paths:
                if profile in {"r12", "polyline", "spline"} or not path.segments:
                    total += 1
                    continue
                if _line_arc_polyline_vertices(path) is not None:
                    total += 1
                    continue
                in_bezier_run = False
                analytic_run = []
                for segment in path.segments:
                    if isinstance(segment, BezierSegment):
                        if analytic_run:
                            total += (
                                1 if _line_arc_vertices(analytic_run, False)
                                is not None else len(analytic_run))
                            analytic_run = []
                        if not in_bezier_run:
                            total += 1
                            in_bezier_run = True
                    elif isinstance(segment, (LineSegment, ArcSegment)):
                        analytic_run.append(segment)
                        in_bezier_run = False
                    else:
                        if analytic_run:
                            total += (
                                1 if _line_arc_vertices(analytic_run, False)
                                is not None else len(analytic_run))
                            analytic_run = []
                        total += 1
                        in_bezier_run = False
                if analytic_run:
                    total += (
                        1 if _line_arc_vertices(analytic_run, False)
                        is not None else len(analytic_run))
    return total


def inspect_dxf(path: str | Path) -> dict[str, object]:
    doc = ezdxf.readfile(path)
    entities = list(doc.modelspace())
    return {
        "entities": len(entities),
        "types": sorted({entity.dxftype() for entity in entities}),
        "layers": sorted({entity.dxf.layer for entity in entities}),
        "units": doc.header.get("$INSUNITS", 0),
    }
