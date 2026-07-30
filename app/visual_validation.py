"""Alt-piksel sınır karşılaştırması ve görsel doğrulama katmanı."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import quality


@dataclass(frozen=True)
class EdgeMetrics:
    mean_px: float
    p50_px: float
    p95_px: float
    max_px: float
    within_half_pixel: float
    mean_mm: float
    p95_mm: float
    max_mm: float
    reference_points: int
    candidate_points: int

    def to_dict(self):
        return asdict(self)


def _densify(points: np.ndarray, step: float = 0.10,
             closed: bool = True, max_points: int = 120000) -> np.ndarray:
    source = np.asarray(points, dtype=float)
    if len(source) < 2:
        return source
    ring = np.vstack([source, source[0]]) if closed else source
    pieces = []
    total = 0
    for start, end in zip(ring, ring[1:]):
        count = max(2, int(np.ceil(np.linalg.norm(end-start)/step))+1)
        count = min(count, 2048)
        piece = np.linspace(start, end, count, endpoint=False)
        pieces.append(piece)
        total += len(piece)
        if total >= max_points:
            break
    result = np.vstack(pieces) if pieces else source
    if len(result) > max_points:
        result = result[
            np.linspace(0, len(result)-1, max_points).astype(int)]
    return result


def compare_edge_sets(reference, candidate, mm_per_pixel: float = 1.0,
                      sample_step_px: float = 0.10) -> EdgeMetrics:
    """İki sınır kümesini çift yönlü ve 0.1px örneklemeyle karşılaştırır."""
    ref_arrays = [
        _densify(np.asarray(item, float), sample_step_px)
        for item in reference if len(item) >= 2]
    out_arrays = [
        _densify(np.asarray(item, float), sample_step_px)
        for item in candidate if len(item) >= 2]
    if not ref_arrays or not out_arrays:
        return EdgeMetrics(
            *(float("inf"),)*8, 0, 0)
    ref = np.vstack(ref_arrays)
    out = np.vstack(out_arrays)
    forward = cKDTree(out).query(ref, k=1, workers=1)[0]
    backward = cKDTree(ref).query(out, k=1, workers=1)[0]
    distances = np.r_[forward, backward]
    scale = float(mm_per_pixel)
    return EdgeMetrics(
        float(np.mean(distances)),
        float(np.percentile(distances, 50)),
        float(np.percentile(distances, 95)),
        float(np.max(distances)),
        float(np.mean(distances <= 0.5)),
        float(np.mean(distances)*scale),
        float(np.percentile(distances, 95)*scale),
        float(np.max(distances)*scale),
        len(ref), len(out))


def document_edges_px(document) -> list[np.ndarray]:
    scale = float(document.metadata.get("mm_scale", 0.0))
    if scale <= 0:
        return []
    min_x = float(document.metadata.get("px_min_x", 0.0))
    max_y = float(document.metadata.get("px_max_y", 0.0))
    result = []
    for layer in document.layers:
        for region in layer.regions:
            for path in region.paths:
                points = quality._output_points(path)
                if not len(points):
                    continue
                result.append(np.column_stack([
                    points[:, 0]/scale+min_x,
                    max_y-points[:, 1]/scale,
                ]))
    return result


def source_edges_px(document) -> list[np.ndarray]:
    return [
        np.asarray(contour.points, dtype=float)
        for contour in document.metadata.get("px_contours", [])
        if len(contour.points) >= 2]


def validate_document_edges(document) -> EdgeMetrics:
    return compare_edge_sets(
        source_edges_px(document), document_edges_px(document),
        mm_per_pixel=float(document.metadata.get("mm_scale", 1.0)))


def render_overlay(rgba: np.ndarray, document, scale: int = 2) -> np.ndarray:
    """Kaynak sınırı kırmızı, nihai CAD sınırı camgöbeği görsel raporu."""
    height, width = rgba.shape[:2]
    canvas = cv2.resize(
        cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA),
        (width*scale, height*scale), interpolation=cv2.INTER_NEAREST)
    overlay = canvas.copy()

    def draw(arrays, color, thickness):
        for points in arrays:
            if len(points) < 2:
                continue
            integer = np.round(points*scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                overlay, [integer], True, color, thickness, cv2.LINE_AA)

    draw(source_edges_px(document), (40, 40, 255, 255), 2)
    draw(document_edges_px(document), (255, 220, 0, 255), 2)
    blended = cv2.addWeighted(canvas, 0.72, overlay, 0.78, 0)
    return cv2.cvtColor(blended, cv2.COLOR_BGRA2RGBA)
