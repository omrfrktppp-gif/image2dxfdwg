"""Üretim geometrisi kalite kontrolleri."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import Document, Operation


@dataclass
class Issue:
    severity: str
    code: str
    message: str
    layer_id: int
    region_id: int

@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    path_count: int = 0
    point_count: int = 0
    segment_count: int = 0

    @property
    def valid(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

def _segments_intersect(a, b, c, d) -> bool:
    def ccw(p, q, r):
        return (r[1]-p[1])*(q[0]-p[0]) > (q[1]-p[1])*(r[0]-p[0])
    return ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d)

def _self_intersects(points: np.ndarray, closed: bool) -> bool:
    n = len(points)
    edge_count = n if closed else n - 1
    for i in range(edge_count):
        a, b = points[i], points[(i + 1) % n]
        for j in range(i + 2, edge_count):
            if closed and i == 0 and j == edge_count - 1:
                continue
            c, d = points[j], points[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                return True
    return False

def validate_document(document: Document) -> ValidationReport:
    report = ValidationReport()
    for layer in document.layers:
        for region in layer.regions:
            for path in region.paths:
                report.path_count += 1
                report.point_count += len(path.points)
                report.segment_count += len(path.segments)
                if layer.operation == Operation.CUT and not path.closed:
                    report.issues.append(Issue(
                        "error", "OPEN_CUT", "Kesim yolu kapalı değil.", layer.id, region.id))
                if len(path.points) < 3 and path.closed:
                    report.issues.append(Issue(
                        "error", "TOO_FEW_POINTS", "Kapalı yol için nokta yetersiz.",
                        layer.id, region.id))
                elif len(path.points) < 3000 and _self_intersects(path.points, path.closed):
                    report.issues.append(Issue(
                        "error", "SELF_INTERSECTION", "Yol kendi kendini kesiyor.",
                        layer.id, region.id))
    return report
