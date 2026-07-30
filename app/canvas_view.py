"""Etkilesimli onizleme tuvali: zoom / pan / kontur secimi.

- Fare tekerlegi: imlec merkezli yakinlastir/uzaklastir
- Orta veya sag tus surukle: kaydir (pan)
- Sol tik: kontura isabet -> dahil/haric degistir (haric = DXF'e yazilmaz)
- "Sigdir" butonu: goruntuyu pencereye sigdir

Cizim: CAD modunda fitted primitifler (yesil), haric konturlar kirmizi kesikli.
Goruntu zoom'da yalnizca GORUNEN bolge kirpilip olceklenir (buyuk PNG'de hizli).
"""

from __future__ import annotations

import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from . import fitting as fit_mod

HIT_RADIUS_PX = 10  # tiklama isabet yaricapi (ekran pikseli)
MIN_ZOOM = 0.02
MAX_ZOOM = 64.0


class CanvasView(tk.Frame):
    """Zoom/pan/secim destekli onizleme tuvali."""

    def __init__(self, master, on_selection_change=None, **kw):
        kw.setdefault("bg", "#0b1220")
        super().__init__(master, **kw)
        self.canvas = tk.Canvas(self, bg="#0b1220", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self.on_selection_change = on_selection_change

        self._pil_img: Image.Image | None = None   # orijinal goruntu
        self._tk_img = None                        # ekrandaki PhotoImage referansi
        self._result = None                        # pipeline.Result
        self.excluded: set[int] = set()            # haric kontur indeksleri

        # gorunum donusumu: canvas = img_px * scale + offset
        self._scale = 1.0
        self._ox = 0.0
        self._oy = 0.0
        self._fitted_once = False
        self._display_mode = "combined"

        c = self.canvas
        c.bind("<MouseWheel>", self._on_wheel)
        c.bind("<ButtonPress-2>", self._pan_start)
        c.bind("<B2-Motion>", self._pan_move)
        c.bind("<ButtonPress-3>", self._pan_start)
        c.bind("<B3-Motion>", self._pan_move)
        c.bind("<Button-1>", self._on_click)
        c.bind("<Configure>", lambda e: self._redraw())
        self._pan_anchor = None

    # ------------------------------------------------------------ public API
    def set_data(self, pil_img: Image.Image, result) -> None:
        """Yeni goruntu + islem sonucu ver. Ilk sefer otomatik sigdirilir."""
        new_image = self._pil_img is not pil_img
        self._pil_img = pil_img
        self._result = result
        # kontur sayisi degismisse eski haric secimleri gecersiz olabilir
        n = len(result.contours_px) if result else 0
        self.excluded = {i for i in self.excluded if i < n}
        if new_image or not self._fitted_once:
            self.fit_to_window()
            self._fitted_once = True
        else:
            self._redraw()

    def fit_to_window(self) -> None:
        if self._pil_img is None:
            return
        cw = max(self.canvas.winfo_width(), 50)
        ch = max(self.canvas.winfo_height(), 50)
        iw, ih = self._pil_img.size
        self._scale = min(cw / iw, ch / ih) * 0.95
        self._ox = (cw - iw * self._scale) / 2
        self._oy = (ch - ih * self._scale) / 2
        self._redraw()

    def zoom_by(self, factor: float) -> None:
        cw = self.canvas.winfo_width() / 2
        ch = self.canvas.winfo_height() / 2
        self._zoom_at(cw, ch, factor)

    def set_display_mode(self, mode: str) -> None:
        self._display_mode = (
            mode if mode in {"combined", "raster", "vector"} else "combined")
        self._redraw()

    @property
    def zoom_percent(self) -> int:
        return int(self._scale * 100)

    # ------------------------------------------------------------- eventler
    def _on_wheel(self, ev):
        factor = 1.2 if ev.delta > 0 else 1 / 1.2
        self._zoom_at(ev.x, ev.y, factor)

    def _zoom_at(self, cx, cy, factor):
        new_scale = min(max(self._scale * factor, MIN_ZOOM), MAX_ZOOM)
        factor = new_scale / self._scale
        # imlec altindaki nokta sabit kalsin
        self._ox = cx - (cx - self._ox) * factor
        self._oy = cy - (cy - self._oy) * factor
        self._scale = new_scale
        self._redraw()

    def _pan_start(self, ev):
        self._pan_anchor = (ev.x, ev.y, self._ox, self._oy)

    def _pan_move(self, ev):
        if self._pan_anchor is None:
            return
        x0, y0, ox0, oy0 = self._pan_anchor
        self._ox = ox0 + (ev.x - x0)
        self._oy = oy0 + (ev.y - y0)
        self._redraw()

    def _on_click(self, ev):
        """En yakin kontura isabet testi -> dahil/haric degistir."""
        if self._result is None or not self._result.contours_px:
            return
        # canvas -> goruntu pikseli
        ix = (ev.x - self._ox) / self._scale
        iy = (ev.y - self._oy) / self._scale
        best_i = -1
        best_d = float("inf")
        for i, c in enumerate(self._result.contours_px):
            p = c.points
            d = float(np.min(np.hypot(p[:, 0] - ix, p[:, 1] - iy)))
            if d < best_d:
                best_d = d
                best_i = i
        # isabet esigi ekran pikselinde
        if best_i >= 0 and best_d * self._scale <= HIT_RADIUS_PX:
            if best_i in self.excluded:
                self.excluded.discard(best_i)
            else:
                self.excluded.add(best_i)
            self._redraw()
            if self.on_selection_change:
                self.on_selection_change(self.excluded)

    # --------------------------------------------------------------- cizim
    def _mm_to_imgpx(self, pts_mm: np.ndarray) -> np.ndarray:
        """mm koordinatlarini goruntu pikseline cevir."""
        r = self._result
        s = r.mm_scale if r.mm_scale > 0 else 1.0
        x = pts_mm[:, 0] / s + r.px_min_x
        y = r.px_max_y - pts_mm[:, 1] / s
        return np.column_stack([x, y])

    def _to_canvas(self, pts_px: np.ndarray) -> list[float]:
        flat = []
        for x, y in pts_px:
            flat.append(x * self._scale + self._ox)
            flat.append(y * self._scale + self._oy)
        return flat

    def _redraw(self):
        c = self.canvas
        c.delete("all")
        self._draw_grid()
        if self._pil_img is None:
            return
        if self._display_mode != "vector":
            self._draw_image()
        if self._display_mode != "raster":
            self._draw_overlay()

    def _draw_grid(self):
        """Teknik görünüm için düşük kontrastlı sabit ekran ızgarası."""
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        for x in range(0, width, 40):
            self.canvas.create_line(x, 0, x, height, fill="#111c2f")
        for y in range(0, height, 40):
            self.canvas.create_line(0, y, width, y, fill="#111c2f")

    def _draw_image(self):
        """Yalnizca gorunen bolgeyi kirp + olcekle (buyuk goruntude hizli)."""
        img = self._pil_img
        iw, ih = img.size
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        # gorunen goruntu araligi
        x0 = max(0.0, (0 - self._ox) / self._scale)
        y0 = max(0.0, (0 - self._oy) / self._scale)
        x1 = min(float(iw), (cw - self._ox) / self._scale)
        y1 = min(float(ih), (ch - self._oy) / self._scale)
        if x1 <= x0 or y1 <= y0:
            return
        crop = img.crop((int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))))
        tw = max(1, int(crop.width * self._scale))
        th = max(1, int(crop.height * self._scale))
        resample = Image.NEAREST if self._scale > 4 else Image.BILINEAR
        disp = crop.resize((tw, th), resample)
        # seffaf goruntu koyu zeminle birlessin
        if disp.mode == "RGBA":
            bg = Image.new("RGBA", disp.size, (26, 26, 26, 255))
            bg.alpha_composite(disp)
            disp = bg.convert("RGB")
        self._tk_img = ImageTk.PhotoImage(disp)
        self.canvas.create_image(
            int(x0) * self._scale + self._ox,
            int(y0) * self._scale + self._oy,
            image=self._tk_img,
            anchor="nw",
        )

    def _draw_overlay(self):
        r = self._result
        if r is None:
            return
        lw = 2
        if r.primitives:
            # CAD modu: fitted primitifler (mm -> img px -> canvas)
            for i, prims in enumerate(r.primitives):
                color = "#ff5050" if i in self.excluded else "#3ce03c"
                dash = (4, 3) if i in self.excluded else None
                for prim in prims:
                    pts = fit_mod.sample_primitive(prim, step=max(r.width_mm, 1) / 300)
                    if len(pts) < 2:
                        continue
                    flat = self._to_canvas(self._mm_to_imgpx(pts))
                    self.canvas.create_line(*flat, fill=color, width=lw, dash=dash)
        else:
            # polyline/spline modu: ham konturlar (px)
            for i, cont in enumerate(r.contours_px):
                color = "#ff5050" if i in self.excluded else "#3ce03c"
                dash = (4, 3) if i in self.excluded else None
                if i in self.excluded:
                    pass
                p = cont.points
                flat = self._to_canvas(np.vstack([p, p[:1]]))
                self.canvas.create_line(*flat, fill=color, width=lw, dash=dash)
