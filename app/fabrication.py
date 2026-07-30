"""Lazer kesim için kerf/ofset ve üretim hazırlığı."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from shapely.geometry import Polygon

from .model import Document, Operation, Path


def offset_document(document: Document, kerf_mm: float, mode: str = "outside") -> Document:
    """Kesim yollarına kerf telafisi uygular; deliklerde yönü ters çevirir."""
    if mode not in {"outside", "inside", "center"}:
        raise ValueError("Ofset modu outside, inside veya center olmalı.")
    result = deepcopy(document)
    if mode == "center" or abs(kerf_mm) < 1e-12:
        return result
    base = abs(float(kerf_mm)) / 2.0
    direction = 1.0 if mode == "outside" else -1.0
    for layer in result.layers:
        if layer.operation != Operation.CUT:
            continue
        for region in layer.regions:
            replacement = []
            for path in region.paths:
                if not path.closed or len(path.points) < 3:
                    replacement.append(path)
                    continue
                distance = direction * base * (-1.0 if path.is_hole else 1.0)
                buffered = Polygon(path.points).buffer(distance, join_style="mitre")
                if buffered.is_empty:
                    continue
                geometries = list(buffered.geoms) if buffered.geom_type == "MultiPolygon" else [buffered]
                for geometry in geometries:
                    points = np.asarray(geometry.exterior.coords[:-1], dtype=float)
                    replacement.append(Path(points, True, path.is_hole))
            region.paths = replacement
    return result
