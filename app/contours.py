"""Ikili maskeden kontur (dis hat) cikarimi, yumusatma ve sadelestirme.

Piksel-izgarasi konturu eksen-hizali "merdiven basamagi" uretir. Bunu gidermek icin:
  1) Tam piksel konturu alinir (CHAIN_APPROX_NONE) -> her sinir pikseli.
  2) Kapali dizi uzerinde periyodik yumusatma (merdiven silinir, gercek aci ortaya cikar).
  3) approxPolyDP ile degisik-acili az sayida koseye sadelestirilir.

Kontur tipleri:
- DIS: sadece en distaki dis hatlar (RETR_EXTERNAL).
- DELIK: dis hatlar + ic bosluklar (RETR_CCOMP hiyerarsisi).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.measure import find_contours


@dataclass
class Contour:
    """Tek bir kapali kontur (piksel koordinatlarinda)."""

    points: np.ndarray  # Nx2 float dizi (x, y) piksel
    is_hole: bool       # True ise ic bosluk (delik)


def _smooth_closed(pts: np.ndarray, window: int) -> np.ndarray:
    """Kapali (periyodik) kontur dizisini hareketli ortalama ile yumusat.

    Merdiven basamaklarini siler, piksel gurultusunu azaltir. Dizi kapali
    oldugu icin uclar periyodik olarak birbirine baglanir (dikis izi olmaz).
    """
    n = len(pts)
    if window < 2 or n < 5:
        return pts
    w = min(int(window), n // 2)
    if w < 2:
        return pts
    kernel = np.ones(w) / w
    pad = w
    xp = np.concatenate([pts[-pad:, 0], pts[:, 0], pts[:pad, 0]])
    yp = np.concatenate([pts[-pad:, 1], pts[:, 1], pts[:pad, 1]])
    xs = np.convolve(xp, kernel, mode="same")[pad : pad + n]
    ys = np.convolve(yp, kernel, mode="same")[pad : pad + n]
    return np.column_stack([xs, ys])


def extract_contours(
    mask: np.ndarray,
    include_holes: bool = False,
    simplify: float = 1.0,
    min_area: float = 10.0,
    smooth: int = 3,
) -> list[Contour]:
    """Maskeden konturlari cikar, yumusat ve sadelestir.

    Args:
        mask: HxW uint8 ikili maske (255 = nesne).
        include_holes: True ise ic bosluklar da ayri kontur olarak dondurulur.
        simplify: approxPolyDP epsilon (piksel). 0 = ham, buyuk = daha az nokta.
        min_area: bu alandan (piksel^2) kucuk konturlar elenir.
        smooth: periyodik yumusatma pencere boyutu (piksel). 0 = kapali.

    Returns:
        Contour listesi. Bos olabilir.
    """
    retr = cv2.RETR_CCOMP if include_holes else cv2.RETR_EXTERNAL
    # CHAIN_APPROX_NONE: her sinir pikseli -> yumusatma icin gerekli
    found = cv2.findContours(mask, retr, cv2.CHAIN_APPROX_NONE)
    cnts, hierarchy = found[-2], found[-1]

    results: list[Contour] = []
    if cnts is None or len(cnts) == 0:
        return results

    hier = hierarchy[0] if hierarchy is not None else None

    for i, cnt in enumerate(cnts):
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        is_hole = False
        if include_holes and hier is not None:
            is_hole = hier[i][3] != -1

        pts = cnt.reshape(-1, 2).astype(float)

        # 1) merdiven basamagini sil
        if smooth and smooth > 0:
            pts = _smooth_closed(pts, smooth)

        # 2) degisik-acili kose sadelestirme
        if simplify and simplify > 0:
            approx = cv2.approxPolyDP(pts.astype(np.float32), float(simplify), True)
            pts = approx.reshape(-1, 2).astype(float)

        if len(pts) < 3:
            continue
        results.append(Contour(points=pts, is_hole=is_hole))

    return results


def extract_subpixel_contours(
    coverage: np.ndarray,
    simplify: float = 0.15,
    min_area: float = 10.0,
    level: float = 0.5,
) -> list[Contour]:
    """Sürekli doluluk alanından Marching Squares ile alt-piksel kontur çıkarır."""
    field = np.asarray(coverage, dtype=np.float32)
    if field.ndim != 2:
        raise ValueError("Coverage HxW olmalı.")
    # Kenara değen nesnelerin de kapalı çevrim vermesi için sıfır çerçeve.
    padded = np.pad(field, 1, mode="constant", constant_values=0.0)
    level = float(np.clip(level, 0.02, 0.98))
    raw = find_contours(
        padded, level, fully_connected="high", positive_orientation="high"
    )
    loops: list[np.ndarray] = []
    for rc in raw:
        if len(rc) < 4 or not np.allclose(rc[0], rc[-1], atol=1e-5):
            continue
        points = np.column_stack([rc[:-1, 1] - 1.0, rc[:-1, 0] - 1.0])
        if abs(cv2.contourArea(points.astype(np.float32))) < min_area:
            continue
        if simplify > 0:
            approx = cv2.approxPolyDP(
                points.astype(np.float32), float(simplify), True
            ).reshape(-1, 2)
            points = approx.astype(float)
        if len(points) >= 3:
            loops.append(points)

    # İç içe geçme derinliği tekse delik; yön bilgisine bağımlı değil.
    result = []
    for index, points in enumerate(loops):
        probe = tuple(map(float, points[0]))
        depth = 0
        for other_index, other in enumerate(loops):
            if index == other_index:
                continue
            if cv2.pointPolygonTest(other.astype(np.float32), probe, False) > 0:
                depth += 1
        result.append(Contour(points=points, is_hole=bool(depth % 2)))
    return result
