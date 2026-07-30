"""Piksel koordinatlarini mm'ye olcekleme + DXF eksen donusumu.

Goruntu koordinati: sol-ust origin, Y asagi dogru artar.
DXF/CAD koordinati: sol-alt origin, Y yukari dogru artar.
Bu yuzden Y ekseni cevrilir.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contours import Contour

# Olcek referansi
SCALE_WIDTH = "width"
SCALE_HEIGHT = "height"


@dataclass
class ScaleResult:
    """Olceklenmis konturlar ve sonuc olculeri."""

    contours: list[Contour]   # mm koordinatlarinda, origin (0,0)'a oturtulmus
    width_mm: float
    height_mm: float
    scale: float              # mm / piksel
    px_min_x: float = 0.0     # mm->px geri donusum icin: x_px = x_mm/scale + px_min_x
    px_max_y: float = 0.0     # y_px = px_max_y - y_mm/scale


def _bbox(contours: list[Contour]) -> tuple[float, float, float, float]:
    """Tum konturlarin ortak sinir kutusu (min_x, min_y, max_x, max_y) piksel."""
    all_pts = np.vstack([c.points for c in contours])
    return (
        float(all_pts[:, 0].min()),
        float(all_pts[:, 1].min()),
        float(all_pts[:, 0].max()),
        float(all_pts[:, 1].max()),
    )


def scale_to_mm(
    contours: list[Contour],
    target_mm: float,
    reference: str = SCALE_WIDTH,
) -> ScaleResult:
    """Konturlari mm'ye olcekle (en-boy orani korunur), Y eksenini cevir,
    origin'i (0,0)'a oturt.

    Args:
        contours: piksel koordinatlarinda konturlar.
        target_mm: hedef olcu (mm).
        reference: SCALE_WIDTH -> hedef genislik; SCALE_HEIGHT -> hedef yukseklik.

    Returns:
        ScaleResult (mm koordinatlarinda konturlar + sonuc olculer).
    """
    if not contours:
        return ScaleResult(contours=[], width_mm=0.0, height_mm=0.0, scale=0.0)

    min_x, min_y, max_x, max_y = _bbox(contours)
    w_px = max(max_x - min_x, 1e-9)
    h_px = max(max_y - min_y, 1e-9)

    if reference == SCALE_HEIGHT:
        scale = target_mm / h_px
    else:
        scale = target_mm / w_px

    scaled: list[Contour] = []
    for c in contours:
        pts = c.points.copy()
        # origin'e tasi, olcekle
        pts[:, 0] = (pts[:, 0] - min_x) * scale
        # Y eksenini cevir: goruntu Y asagi -> CAD Y yukari
        pts[:, 1] = (max_y - pts[:, 1]) * scale
        scaled.append(Contour(points=pts, is_hole=c.is_hole))

    return ScaleResult(
        contours=scaled,
        width_mm=w_px * scale,
        height_mm=h_px * scale,
        scale=scale,
        px_min_x=min_x,
        px_max_y=max_y,
    )


def scale_to_mm_with_reference(
    contours: list[Contour], scale: float, px_min_x: float, px_max_y: float
) -> list[Contour]:
    """Renk katmanlarını aynı global koordinat sistemine taşır."""
    result = []
    for contour in contours:
        pts = contour.points.astype(float).copy()
        pts[:, 0] = (pts[:, 0] - px_min_x) * scale
        pts[:, 1] = (px_max_y - pts[:, 1]) * scale
        result.append(Contour(points=pts, is_hole=contour.is_hole))
    return result
