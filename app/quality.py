"""Çözünürlük kararlılığı ve geometrik kalite metrikleri."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.ops import unary_union

from .model import ArcSegment, BezierSegment, Document, EllipseSegment, LineSegment


def _output_points(path) -> np.ndarray:
    if not path.segments:
        return path.points
    result = []
    for segment in path.segments:
        if isinstance(segment, LineSegment):
            points = np.asarray([segment.start, segment.end])
        elif isinstance(segment, ArcSegment):
            raw_span = segment.end_angle - segment.start_angle
            span = raw_span
            if abs(raw_span) >= 359.999:
                span = math.copysign(360.0, raw_span)
            count = max(16, int(abs(span)/2)+1)
            angles = np.radians(np.linspace(segment.start_angle,
                                             segment.start_angle+span, count))
            points = np.column_stack([
                segment.center[0] + segment.radius*np.cos(angles),
                segment.center[1] + segment.radius*np.sin(angles)])
        elif isinstance(segment, BezierSegment):
            from .curve_fitting import Cubic, evaluate
            points = evaluate(Cubic(segment.start, segment.control1,
                                    segment.control2, segment.end),
                              np.linspace(0, 1, 64))
        elif isinstance(segment, EllipseSegment):
            major = np.asarray(segment.major_axis)
            a = np.linalg.norm(major)
            b = a*segment.ratio
            angle = np.arctan2(major[1], major[0])
            t = np.linspace(segment.start_param, segment.end_param, 180)
            points = np.column_stack([
                segment.center[0] + a*np.cos(t)*np.cos(angle)-b*np.sin(t)*np.sin(angle),
                segment.center[1] + a*np.cos(t)*np.sin(angle)+b*np.sin(t)*np.cos(angle)])
        else:
            points = path.points
        if result and np.allclose(result[-1][-1], points[0]):
            points = points[1:]
        result.append(points)
    return np.vstack(result) if result else path.points

@dataclass
class QualityMetrics:
    max_deviation_mm: float
    mean_deviation_mm: float
    path_count: int
    point_count: int
    segment_count: int

def document_points(document: Document) -> np.ndarray:
    arrays = [path.points for layer in document.layers for region in layer.regions
              for path in region.paths if len(path.points)]
    return np.vstack(arrays) if arrays else np.zeros((0, 2))

def compare_documents(first: Document, second: Document) -> QualityMetrics:
    a, b = document_points(first), document_points(second)
    if not len(a) or not len(b):
        return QualityMetrics(float("inf"), float("inf"), 0, 0, 0)
    def geometry(document):
        lines = []
        for layer in document.layers:
            for region in layer.regions:
                for path in region.paths:
                    pts = _output_points(path)
                    if path.closed and len(pts):
                        pts = np.vstack([pts, pts[0]])
                    if len(pts) >= 2:
                        lines.append(LineString(pts))
        return unary_union(lines)
    ga, gb = geometry(first), geometry(second)
    max_deviation = float(ga.hausdorff_distance(gb))
    def sample(g, count=2000):
        return np.asarray([
            g.interpolate(i/(count-1), normalized=True).coords[0]
            for i in range(count)
        ])
    sa, sb = sample(ga), sample(gb)
    da = cKDTree(sb).query(sa)[0]
    db = cKDTree(sa).query(sb)[0]
    paths = [path for layer in second.layers for region in layer.regions
             for path in region.paths]
    return QualityMetrics(
        max_deviation,
        float(np.r_[da, db].mean()),
        len(paths), sum(len(path.points) for path in paths),
        sum(len(path.segments) for path in paths),
    )
