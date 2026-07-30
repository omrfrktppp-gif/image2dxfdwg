"""Cekirdek donusum hatti testleri (GUI'siz).

Sentetik PNG'ler uretip olcek, Y-cevirme ve delik mantigini dogrular.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
from PIL import Image

# app paketini bulabilmek icin proje kokunu yola ekle
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import ezdxf  # noqa: E402

from app import dxf_writer as dxf  # noqa: E402
from app import geometry as geo  # noqa: E402
from app import pipeline as pl  # noqa: E402


def _make_rect_png(path: str, w: int, h: int, margin: int = 20) -> None:
    """Beyaz arka plan uzerine siyah dolu dikdortgen PNG (seffaf degil)."""
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    arr[margin : h - margin, margin : w - margin] = 0  # siyah nesne
    Image.fromarray(arr, "RGB").save(path)


def _make_donut_png(path: str, size: int = 200) -> None:
    """Seffaf arka planli, ortasi delikli halka (donut) PNG."""
    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = size / 2
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (r < size * 0.45) & (r > size * 0.2)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[ring] = (0, 0, 0, 255)
    Image.fromarray(rgba, "RGBA").save(path)


def test_scale_width_aspect_ratio():
    """200x100 px nesne, genislik 100mm -> 100x50 mm olmali (en-boy korunur)."""
    with tempfile.TemporaryDirectory() as d:
        png = os.path.join(d, "rect.png")
        # margin 0 -> nesne tam 200x100; ama esik icin kenar gerekli, margin kullan
        _make_rect_png(png, 240, 140, margin=20)  # nesne ic kismi 200x100
        s = pl.Settings(target_mm=100.0, scale_ref=geo.SCALE_WIDTH, simplify=0.5)
        rgba = pl.load_rgba(png)
        res = pl.process(rgba, s)
        assert res.contours_mm, "kontur bulunamadi"
        # nesne 200x100 px -> 100x50 mm (tolerans birkac piksel)
        assert abs(res.width_mm - 100.0) < 2.0, res.width_mm
        assert abs(res.height_mm - 50.0) < 2.0, res.height_mm


def test_y_axis_not_flipped_shape():
    """Y cevirme sonrasi tum koordinatlar pozitif ve origin (0,0)'a oturmus olmali."""
    with tempfile.TemporaryDirectory() as d:
        png = os.path.join(d, "rect.png")
        _make_rect_png(png, 240, 140, margin=20)
        s = pl.Settings(target_mm=100.0)
        rgba = pl.load_rgba(png)
        res = pl.process(rgba, s)
        all_pts = np.vstack([c.points for c in res.contours_mm])
        assert all_pts.min() >= -0.01, "koordinatlar negatif (origin oturmamis)"
        assert abs(all_pts[:, 0].min()) < 0.5, "x origin'e oturmamis"
        assert abs(all_pts[:, 1].min()) < 0.5, "y origin'e oturmamis"


def test_holes_toggle_count():
    """Donut: delikler dahil -> 2 kontur, sadece dis -> 1 kontur."""
    with tempfile.TemporaryDirectory() as d:
        png = os.path.join(d, "donut.png")
        _make_donut_png(png, 200)
        rgba = pl.load_rgba(png)

        s_out = pl.Settings(include_holes=False, simplify=1.0, min_area=20)
        res_out = pl.process(rgba, s_out)
        assert len(res_out.contours_mm) == 1, len(res_out.contours_mm)

        s_holes = pl.Settings(include_holes=True, simplify=1.0, min_area=20)
        res_holes = pl.process(rgba, s_holes)
        assert len(res_holes.contours_mm) == 2, len(res_holes.contours_mm)
        # biri delik olmali
        assert any(c.is_hole for c in res_holes.contours_mm)


def test_dxf_written_and_readable():
    """Uretilen DXF gercekten acilabilir ve varlik icermeli."""
    with tempfile.TemporaryDirectory() as d:
        png = os.path.join(d, "rect.png")
        out = os.path.join(d, "out.dxf")
        _make_rect_png(png, 240, 140, margin=20)
        s = pl.Settings(target_mm=100.0, out_type=dxf.OUT_POLYLINE)
        pl.run(png, out, s)
        assert os.path.exists(out)
        doc = ezdxf.readfile(out)
        ents = list(doc.modelspace())
        assert len(ents) >= 1, "DXF bos"
        assert doc.header["$INSUNITS"] == 4, "birim mm degil"


def test_spline_output():
    """Spline modu da gecerli DXF uretmeli."""
    with tempfile.TemporaryDirectory() as d:
        png = os.path.join(d, "rect.png")
        out = os.path.join(d, "out.dxf")
        _make_rect_png(png, 240, 140, margin=20)
        s = pl.Settings(out_type=dxf.OUT_SPLINE)
        pl.run(png, out, s)
        doc = ezdxf.readfile(out)
        splines = [e for e in doc.modelspace() if e.dxftype() == "SPLINE"]
        assert len(splines) >= 1, "spline yazilmadi"


def test_spline_bounded_no_explosion():
    """Spline, kontur sinir kutusunu asmamali (patlamamali)."""
    with tempfile.TemporaryDirectory() as d:
        png = os.path.join(d, "donut.png")
        out = os.path.join(d, "out.dxf")
        _make_donut_png(png, 200)
        s = pl.Settings(out_type=dxf.OUT_SPLINE, include_holes=True,
                        smooth=6, simplify=1.5, target_mm=60, min_area=50)
        res = pl.run(png, out, s)
        cb = np.vstack([c.points for c in res.contours_mm])
        cbb = (cb[:, 0].min(), cb[:, 1].min(), cb[:, 0].max(), cb[:, 1].max())
        doc = ezdxf.readfile(out)
        sp = []
        for e in doc.modelspace():
            if e.dxftype() == "SPLINE":
                sp += [(q[0], q[1]) for q in e.flattening(0.1)]
        sp = np.array(sp)
        sbb = (sp[:, 0].min(), sp[:, 1].min(), sp[:, 0].max(), sp[:, 1].max())
        overshoot = max(abs(sbb[i] - cbb[i]) for i in range(4))
        assert overshoot < 3.0, f"spline patliyor, tasma={overshoot:.2f}mm"


def test_out_scale_compensation():
    """out_scale, DXF koordinatlarini carpmali (CAD birim telafisi)."""
    with tempfile.TemporaryDirectory() as d:
        png = os.path.join(d, "rect.png")
        out = os.path.join(d, "out.dxf")
        _make_rect_png(png, 240, 140, margin=20)
        s = pl.Settings(target_mm=40.0, out_scale=0.01)
        pl.run(png, out, s)
        doc = ezdxf.readfile(out)
        for e in doc.modelspace():
            if e.dxftype() == "LWPOLYLINE":
                xs = [p[0] for p in e.get_points()]
                assert abs((max(xs) - min(xs)) - 0.4) < 0.05  # 40mm * 0.01
                break
