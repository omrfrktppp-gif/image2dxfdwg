"""Global DP/MDL CAD modelinin sentetik kabul testleri."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from app import fitting


def _dense_rectangle():
    return np.vstack([
        np.column_stack([np.linspace(0, 40, 80, endpoint=False), np.zeros(80)]),
        np.column_stack([np.full(40, 40), np.linspace(0, 20, 40, endpoint=False)]),
        np.column_stack([np.linspace(40, 0, 80, endpoint=False), np.full(80, 20)]),
        np.column_stack([np.zeros(40), np.linspace(20, 0, 40, endpoint=False)]),
    ])


def _arc(cx, cy, radius, start, end, count=30):
    angle = np.linspace(
        math.radians(start), math.radians(end), count, endpoint=False)
    return np.column_stack([
        cx+radius*np.cos(angle), cy+radius*np.sin(angle)])


def _rounded_rectangle():
    return np.vstack([
        np.column_stack([np.linspace(5, 35, 40, endpoint=False), np.zeros(40)]),
        _arc(35, 5, 5, -90, 0),
        np.column_stack([np.full(20, 40), np.linspace(5, 15, 20, endpoint=False)]),
        _arc(35, 15, 5, 0, 90),
        np.column_stack([np.linspace(35, 5, 40, endpoint=False), np.full(40, 20)]),
        _arc(5, 15, 5, 90, 180),
        np.column_stack([np.zeros(20), np.linspace(15, 5, 20, endpoint=False)]),
        _arc(5, 5, 5, 180, 270),
    ])


def test_global_rectangle_is_exactly_four_lines():
    primitives, deviation, strategy = fitting.fit_contour_verified(
        _dense_rectangle(), 0.05, source_resolution=0)
    assert strategy == "global-mdl"
    assert Counter(type(item).__name__ for item in primitives) == {"Line": 4}
    assert deviation <= 0.05*1.08


def test_global_rounded_rectangle_is_four_lines_four_arcs():
    primitives, deviation, strategy = fitting.fit_contour_verified(
        _rounded_rectangle(), 0.08, source_resolution=0)
    assert strategy == "global-mdl"
    assert Counter(type(item).__name__ for item in primitives) == {
        "Line": 4, "Arc": 4}
    assert deviation <= 0.08*1.08
