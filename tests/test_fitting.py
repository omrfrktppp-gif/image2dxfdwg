"""Geometrik tanima motoru (fitting) testleri.

Sentetik PNG sekiller uretip primitif SAYISI ve olcusunu dogrular:
dikdortgen->4 LINE, daire->1 CIRCLE, yuvarlak-kose->LINE+ARC, elips->1 ELLIPSE.
"""

from __future__ import annotations

import os
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import ezdxf  # noqa: E402

from app import dxf_writer as dxf  # noqa: E402
from app import pipeline as pl  # noqa: E402


def _save(mask_rgba, path):
    Image.fromarray(mask_rgba, "RGBA").save(path)


def _rect(size=400, m=60):
    a = np.zeros((size, size, 4), np.uint8)
    a[m : size - m, m : size - m] = (0, 0, 0, 255)
    return a


def _circle(size=400, r=150):
    a = np.zeros((size, size, 4), np.uint8)
    cv2.circle(a, (size // 2, size // 2), r, (0, 0, 0, 255), -1)
    return a


def _ellipse(size=400):
    a = np.zeros((size, size, 4), np.uint8)
    cv2.ellipse(a, (size // 2, size // 2), (170, 90), 0, 0, 360, (0, 0, 0, 255), -1)
    return a


def _rounded_rect(size=400, m=60, rad=50):
    a = np.zeros((size, size, 4), np.uint8)
    x0, y0, x1, y1 = m, m, size - m, size - m
    cv2.rectangle(a, (x0 + rad, y0), (x1 - rad, y1), (0, 0, 0, 255), -1)
    cv2.rectangle(a, (x0, y0 + rad), (x1, y1 - rad), (0, 0, 0, 255), -1)
    for cx, cy in [(x0 + rad, y0 + rad), (x1 - rad, y0 + rad),
                   (x0 + rad, y1 - rad), (x1 - rad, y1 - rad)]:
        cv2.circle(a, (cx, cy), rad, (0, 0, 0, 255), -1)
    return a


def _counts(prims):
    kinds = {}
    for p in prims:
        kinds[type(p).__name__] = kinds.get(type(p).__name__, 0) + 1
    return kinds


def _fit_first(rgba, **kw):
    s = pl.Settings(out_type=dxf.OUT_CAD, smooth=3, target_mm=100, **kw)
    res = pl.process(rgba, s)
    assert res.primitives, "primitif yok"
    return res.primitives[0], res


def test_rectangle_four_lines():
    r, _ = _fit_first(_rect())
    k = _counts(r)
    assert k.get("Line", 0) == 4, k
    assert set(k) == {"Line"}, k


def test_circle_single():
    r, res = _fit_first(_circle())
    k = _counts(r)
    assert k == {"Circle": 1}, k
    # yaricap: 300px cap -> 100mm hedef genislik => yaricap ~50mm
    circ = r[0]
    assert abs(circ.radius - 50.0) < 2.0, circ.radius


def test_ellipse_single():
    r, _ = _fit_first(_ellipse(), fit_tol=0.6)
    k = _counts(r)
    assert k == {"Ellipse": 1}, k


def test_rounded_rect_lines_and_arcs():
    r, _ = _fit_first(_rounded_rect(), fit_tol=0.5)
    k = _counts(r)
    assert k.get("Line", 0) == 4, k
    assert k.get("Arc", 0) == 4, k


def test_cad_dxf_entities_written():
    with tempfile.TemporaryDirectory() as d:
        png = os.path.join(d, "rr.png")
        out = os.path.join(d, "rr.dxf")
        _save(_rounded_rect(), png)
        s = pl.Settings(out_type=dxf.OUT_CAD, fit_tol=0.5, target_mm=100)
        pl.run(png, out, s)
        doc = ezdxf.readfile(out)
        types = [e.dxftype() for e in doc.modelspace()]
        assert types.count("LINE") == 4, types
        assert types.count("ARC") == 4, types
        assert doc.header["$INSUNITS"] == 4
