"""Çok renkli rasterdan ortak katmanlı üretim belgesi oluşturur."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import contours, fitting, geometry, imaging, segmentation
from .model import Document, Layer, Operation, Path, Region


@dataclass
class DocumentSettings:
    target_mm: float = 100.0
    scale_ref: str = geometry.SCALE_WIDTH
    background_tolerance: float = 18.0
    background_colors: list[tuple[int, int, int]] | None = None
    color_count: int = 4
    denoise: int = 1
    min_area: float = 10.0
    simplify: float = 0.6
    fit_tol: float = 0.3
    operation: Operation = Operation.CUT
    detail_sensitivity: float = 65.0
    include_holes: bool = True
    engine: str = "technical-cad"

def process_document(rgba: np.ndarray, settings: DocumentSettings) -> Document:
    if settings.engine == "smart-logo":
        from .smart_vectorizer import process_smart_document
        return process_smart_document(rgba, settings)
    technical = _process_technical_document(rgba, settings)
    if settings.engine != "auto":
        return technical
    entity_count = sum(
        len(path.segments)
        for layer in technical.layers for region in layer.regions
        for path in region.paths
    )
    contour_count = sum(
        len(region.paths) for layer in technical.layers for region in layer.regions
    )
    if entity_count <= 300 and contour_count <= 60:
        technical.metadata["engine"] = "technical-cad"
        return technical
    try:
        from .smart_vectorizer import process_smart_document
        smart = process_smart_document(rgba, settings)
        smart_entities = sum(
            len(path.segments)
            for layer in smart.layers for region in layer.regions
            for path in region.paths
        )
        # Akıllı motor boş/bozuk dönerse güvenli teknik sonucu koru. Aksi halde
        # yalnız daha kompakt sonucu seç; Auto hiçbir zaman varlık sayısını artırmaz.
        if smart.layers and smart_entities and smart_entities < entity_count:
            smart.metadata["auto_compared_entities"] = (entity_count, smart_entities)
            return smart
    except Exception as exc:
        technical.metadata["smart_engine_error"] = str(exc)
    technical.metadata["engine"] = "technical-cad"
    return technical


def _process_technical_document(rgba: np.ndarray, settings: DocumentSettings) -> Document:
    clean = imaging.edge_preserving_cleanup(rgba, settings.denoise)
    foreground_coverage = segmentation.foreground_coverage(
        clean, settings.background_tolerance, settings.background_colors)
    foreground = np.uint8(np.clip(foreground_coverage * 255.0, 0, 255))
    colors = segmentation.segment_colors(
        clean, foreground, settings.color_count, int(settings.min_area))
    raw_layers = []
    all_contours = []
    for item in colors:
        found = contours.extract_subpixel_contours(
            item.coverage if item.coverage is not None else item.mask / 255.0,
            simplify=0.0, min_area=settings.min_area,
            level=1.0 - np.clip(settings.detail_sensitivity, 2, 98) / 100.0)
        if not settings.include_holes:
            found = [contour for contour in found if not contour.is_hole]
        if found:
            raw_layers.append((item.color, found))
            all_contours.extend(found)
    if not all_contours:
        return Document(0.0, 0.0)
    global_scale = geometry.scale_to_mm(
        all_contours, settings.target_mm, settings.scale_ref)
    layers = []
    # Toleransı sessizce piksel boyuna yükseltmek ayarın etkisini yok ediyordu.
    # Alt-piksel sınır alanı sayesinde kullanıcı değeri doğrudan uygulanabilir;
    # piksel/mm çözünürlüğü yalnız bilgi ve kalite uyarısı olarak saklanır.
    effective_fit_tol = max(float(settings.fit_tol), 0.005)
    preview_primitives = []
    max_fit_deviation = 0.0
    fit_strategies: dict[str, int] = {}
    for layer_id, (color, found) in enumerate(raw_layers):
        scaled = geometry.scale_to_mm_with_reference(
            found, global_scale.scale, global_scale.px_min_x, global_scale.px_max_y)
        regions = []
        for region_id, contour in enumerate(scaled):
            path = Path(contour.points, True, contour.is_hole)
            fitted, deviation, strategy = fitting.fit_contour_verified(
                contour.points, effective_fit_tol, 5.0, 12.0, 1.0,
                source_resolution=global_scale.scale)
            max_fit_deviation = max(max_fit_deviation, deviation)
            fit_strategies[strategy] = fit_strategies.get(strategy, 0) + 1
            preview_primitives.append(fitted)
            path.segments = fitting.primitives_to_segments(fitted)
            regions.append(Region(region_id, color, [path]))
        layers.append(Layer(layer_id, f"RENK_{layer_id + 1}", color,
                            settings.operation, regions))
    document = Document(global_scale.width_mm, global_scale.height_mm, layers)
    document.metadata.update({
        "mm_scale": global_scale.scale,
        "px_min_x": global_scale.px_min_x,
        "px_max_y": global_scale.px_max_y,
        "effective_fit_tol": effective_fit_tol,
        "raster_resolution_mm": global_scale.scale,
        "engine": "technical-cad",
        "max_fit_deviation_mm": max_fit_deviation,
        "fit_strategies": fit_strategies,
        "px_contours": [contour for _color, found in raw_layers for contour in found],
        "primitives": preview_primitives,
    })
    return document
