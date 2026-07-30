"""PNG -> DXF cekirdek donusum hatti (arayuzden bagimsiz).

Adimlar: PNG yukle -> maske -> kontur -> mm olcek -> DXF.
Hem arayuz hem testler bu modulu kullanir.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import contours as cnt_mod
from . import dxf_writer as dxf_mod
from . import fitting as fit_mod
from . import geometry as geo_mod
from . import imaging
from . import mask as mask_mod
from . import segmentation as seg_mod


@dataclass
class Settings:
    """Tum donusum ayarlari (arayuzden gelir, varsayilanlar makul)."""

    detect_mode: str = mask_mod.MODE_AUTO   # auto / alpha / threshold
    threshold: int = 128                    # 0 = Otsu otomatik (esik modunda)
    invert: bool = False
    morph: int = 0                          # kucuk gurultu temizligi cekirdek boyutu
    smooth: int = 3                         # merdiven-giderme yumusatma penceresi (piksel)
    simplify: float = 1.0                   # approxPolyDP epsilon (piksel)
    min_area: float = 10.0                  # min kontur alani (piksel^2)
    include_holes: bool = False             # ic bosluklari dahil et
    out_type: str = dxf_mod.OUT_CAD         # cad / polyline / spline
    target_mm: float = 100.0                # hedef olcu
    scale_ref: str = geo_mod.SCALE_WIDTH    # width / height
    out_scale: float = 1.0                  # DXF koordinat carpani (CAD birim telafisi)
    # CAD (geometrik tanima) ayarlari
    fit_tol: float = 0.3                    # uydurma toleransi (mm)
    angle_tol: float = 8.0                  # esdogrusal cizgi birlestirme aci esigi (derece)
    min_arc_angle: float = 15.0             # min yay taramasi (derece)
    min_arc_radius: float = 2.0             # bundan kucuk yaricap kose sayilir (mm)


@dataclass
class Result:
    """Donusum sonucu (onizleme ve raporlama icin)."""

    contours_mm: list = field(default_factory=list)   # mm koordinatli konturlar
    contours_px: list = field(default_factory=list)   # piksel koordinatli (onizleme)
    primitives: list = field(default_factory=list)    # cad modu: kontur basina primitif listesi
    width_mm: float = 0.0
    height_mm: float = 0.0
    image_size: tuple[int, int] = (0, 0)              # (W, H) piksel
    # mm -> piksel geri donusum (onizleme overlay icin)
    mm_scale: float = 0.0                             # mm / piksel
    px_min_x: float = 0.0
    px_max_y: float = 0.0


def load_rgba(png_path: str) -> np.ndarray:
    """Desteklenen raster dosyasını yönü düzeltilmiş RGBA dizi olarak yükle."""
    return imaging.load_rgba(png_path)


def process(rgba: np.ndarray, s: Settings) -> Result:
    """Goruntuyu ayarlara gore isle, mm konturlari uret (DXF YAZMADAN).

    Onizleme icin idealdir: hizli, dosyaya yazmaz.
    """
    h, w = rgba.shape[:2]
    m = mask_mod.build_mask(
        rgba,
        mode=s.detect_mode,
        threshold=s.threshold,
        invert=s.invert,
        morph=s.morph,
    )
    # CAD modu fit motoru kendi sadelestirmesini yapar -> yogun (yumusatilmis)
    # noktalar ver (approxPolyDP kose-indirgemesi cember/yay tespitini bozar).
    extract_simplify = 0.0 if s.out_type == dxf_mod.OUT_CAD else s.simplify
    if s.out_type == dxf_mod.OUT_CAD and not s.invert and not s.morph:
        coverage = seg_mod.foreground_coverage(rgba, tolerance=max(1, s.threshold / 8))
        px_contours = cnt_mod.extract_subpixel_contours(
            coverage, simplify=0.0, min_area=s.min_area)
        if not s.include_holes:
            px_contours = [c for c in px_contours if not c.is_hole]
    else:
        px_contours = cnt_mod.extract_contours(
            m, include_holes=s.include_holes, simplify=extract_simplify,
            min_area=s.min_area, smooth=s.smooth)
    scaled = geo_mod.scale_to_mm(px_contours, s.target_mm, s.scale_ref)
    primitives = []
    if s.out_type == dxf_mod.OUT_CAD:
        primitives = fit_mod.fit_contours(
            scaled.contours,
            tol=s.fit_tol,
            angle_tol=s.angle_tol,
            min_arc_angle=s.min_arc_angle,
            min_arc_radius=s.min_arc_radius,
        )
    return Result(
        contours_mm=scaled.contours,
        contours_px=px_contours,
        primitives=primitives,
        width_mm=scaled.width_mm,
        height_mm=scaled.height_mm,
        image_size=(w, h),
        mm_scale=scaled.scale,
        px_min_x=scaled.px_min_x,
        px_max_y=scaled.px_max_y,
    )


def run(
    png_path: str, dxf_path: str, s: Settings, exclude: set[int] | None = None
) -> Result:
    """Tam hat: PNG yukle -> isle -> DXF kaydet. Sonuc raporu dondurur.

    exclude: DXF'e yazilmayacak kontur indeksleri (arayuzde tiklanip
    haric birakilanlar).
    """
    rgba = load_rgba(png_path)
    res = process(rgba, s)
    skip = exclude or set()
    if s.out_type == dxf_mod.OUT_CAD:
        prims = [p for i, p in enumerate(res.primitives) if i not in skip]
        dxf_mod.write_cad_dxf(prims, dxf_path, scale=s.out_scale)
    else:
        conts = [c for i, c in enumerate(res.contours_mm) if i not in skip]
        dxf_mod.write_dxf(conts, dxf_path, out_type=s.out_type, scale=s.out_scale)
    return res
