"""Formatlardan bağımsız üretim geometrisi ve katman veri modeli."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

Point = tuple[float, float]


class Operation(str, Enum):
    CUT = "cut"
    ENGRAVE = "engrave"


@dataclass
class LineSegment:
    start: Point
    end: Point


@dataclass
class ArcSegment:
    start: Point
    end: Point
    center: Point
    radius: float
    start_angle: float
    end_angle: float


@dataclass
class EllipseSegment:
    center: Point
    major_axis: Point
    ratio: float
    start_param: float = 0.0
    end_param: float = math.tau


@dataclass
class BezierSegment:
    start: Point
    control1: Point
    control2: Point
    end: Point


Segment = LineSegment | ArcSegment | EllipseSegment | BezierSegment


@dataclass
class Path:
    points: np.ndarray
    closed: bool = True
    is_hole: bool = False
    parent_id: int | None = None
    segments: list[Segment] = field(default_factory=list)


@dataclass
class Region:
    id: int
    color: tuple[int, int, int]
    paths: list[Path] = field(default_factory=list)


@dataclass
class Layer:
    id: int
    name: str
    color: tuple[int, int, int]
    operation: Operation = Operation.CUT
    regions: list[Region] = field(default_factory=list)
    visible: bool = True
    locked: bool = False


@dataclass
class Document:
    width_mm: float
    height_mm: float
    layers: list[Layer] = field(default_factory=list)
    source_path: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def visible_layers(self) -> list[Layer]:
        return [layer for layer in self.layers if layer.visible]
