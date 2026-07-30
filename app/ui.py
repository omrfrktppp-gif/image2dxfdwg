"""customtkinter arayuzu: PNG sec, ayarlari yap, canli onizle, DXF kaydet."""

from __future__ import annotations

import os
import queue
import threading
from copy import deepcopy
from tkinter import TclError, filedialog, messagebox

import customtkinter as ctk
import numpy as np
from PIL import Image
from tkinterdnd2 import COPY, DND_FILES, TkinterDnD

from . import (
    auto_settings,
    cad_validation,
    drop_support,
    fabrication,
    imaging,
    svg_writer,
    validation,
)
from . import contours as cnt_mod
from . import document_pipeline as doc_pipeline
from . import dxf_writer as dxf_mod
from . import geometry as geo_mod
from . import mask as mask_mod
from . import pipeline as pl
from .canvas_view import CanvasView
from .presets import PRESETS

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

PREVIEW_MAX = 560  # onizleme en uzun kenar (piksel)


class App(ctk.CTk, TkinterDnD.DnDWrapper):
    def __init__(self):
        super().__init__()
        TkinterDnD._require(self)
        self.title("Image2DXFDWG — Üretim Vektör Dönüştürücü")
        self.geometry("1240x780")
        self.minsize(1000, 650)
        self.configure(fg_color="#0b1120")

        self.png_path: str | None = None
        self.rgba: np.ndarray | None = None
        self.last_result: pl.Result | None = None
        self.last_document = None
        self._last_document_settings = None
        self._pil_img = None       # tuvale verilen PIL goruntu
        self._last_info = ""       # secim bilgisi eklenirken temel metin
        self._preview_generation = 0
        self._preview_after_id = None
        self._preview_queue = queue.Queue()
        self._drag_active = False

        self._build_layout()
        self._enable_drag_drop()
        self._bind_shortcuts()
        self.after(40, self._poll_preview_results)

    # ---------------------------------------------------------------- layout
    def _build_layout(self):
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(
            self, height=70, corner_radius=0, fg_color="#111827")
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_columnconfigure(1, weight=1)
        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="w", padx=(18, 10), pady=10)
        ctk.CTkLabel(
            brand, text="Image2DXFDWG",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color="#f8fafc").pack(anchor="w")
        ctk.CTkLabel(
            brand, text="Raster → doğrulanmış üretim geometrisi",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color="#94a3b8").pack(anchor="w")

        self.header_file_label = ctk.CTkLabel(
            header, text="Henüz dosya açılmadı", anchor="w",
            corner_radius=8, fg_color="#1f2937", text_color="#cbd5e1",
            padx=12)
        self.header_file_label.grid(
            row=0, column=1, sticky="ew", padx=12, pady=16)

        actions = ctk.CTkFrame(header, fg_color="transparent")
        actions.grid(row=0, column=2, sticky="e", padx=(0, 16), pady=10)
        ctk.CTkButton(
            actions, text="＋ Görsel Aç", width=108,
            command=self.pick_png).pack(side="left", padx=3)
        ctk.CTkButton(
            actions, text="Panodan", width=78,
            fg_color="#334155", hover_color="#475569",
            command=self.paste_image).pack(side="left", padx=3)
        self.header_dxf_button = ctk.CTkButton(
            actions, text="DXF Kaydet", width=92, state="disabled",
            fg_color="#15803d", hover_color="#166534",
            command=self.save_layered_dxf)
        self.header_dxf_button.pack(side="left", padx=(12, 3))
        self.header_svg_button = ctk.CTkButton(
            actions, text="SVG", width=58, state="disabled",
            fg_color="#334155", hover_color="#475569",
            command=self.save_svg)
        self.header_svg_button.pack(side="left", padx=3)

        # Sol panel: günlük kullanım ve uzman ayarları birbirinden ayrılır.
        self.sidebar = ctk.CTkFrame(
            self, width=330, corner_radius=12, fg_color="#111827")
        self.sidebar.grid(
            row=1, column=0, sticky="nsew", padx=(12, 8), pady=(10, 12))

        # Sag onizleme (etkilesimli tuval + arac cubugu)
        self.preview_frame = ctk.CTkFrame(
            self, corner_radius=12, fg_color="#111827")
        self.preview_frame.grid(
            row=1, column=1, sticky="nsew", padx=(0, 12), pady=(10, 12))
        self.preview_frame.grid_rowconfigure(1, weight=1)
        self.preview_frame.grid_columnconfigure(0, weight=1)

        toolbar = ctk.CTkFrame(self.preview_frame, fg_color="transparent")
        toolbar.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 2))
        ctk.CTkLabel(
            toolbar, text="Önizleme",
            font=ctk.CTkFont(family="Segoe UI", size=15, weight="bold"),
        ).pack(side="left", padx=(2, 12))
        ctk.CTkButton(toolbar, text="Sığdır", width=64,
                      fg_color="#334155", hover_color="#475569",
                      command=self._fit_view).pack(side="left", padx=2)
        ctk.CTkButton(toolbar, text="+", width=34,
                      fg_color="#334155", hover_color="#475569",
                      command=lambda: self._zoom(1.25)).pack(side="left", padx=2)
        ctk.CTkButton(toolbar, text="−", width=34,
                      fg_color="#334155", hover_color="#475569",
                      command=lambda: self._zoom(0.8)).pack(side="left", padx=2)
        self.zoom_label = ctk.CTkLabel(toolbar, text="%100", width=50)
        self.zoom_label.pack(side="left", padx=4)
        view_mode = ctk.CTkSegmentedButton(
            toolbar, width=210, values=["Birlikte", "Raster", "CAD"],
            command=self._on_view_mode)
        view_mode.set("Birlikte")
        view_mode.pack(side="left", padx=(8, 4))
        ctk.CTkLabel(
            toolbar,
            text="Tekerlek: zoom  ·  Sağ tuş: kaydır  ·  Sol tık: konturu çıkar",
            text_color="#64748b",
        ).pack(side="right", padx=10)

        self.canvas_view = CanvasView(
            self.preview_frame, on_selection_change=self._on_selection
        )
        self.canvas_view.grid(row=1, column=0, sticky="nsew", padx=10, pady=6)

        self._build_drop_overlay()

        status = ctk.CTkFrame(
            self.preview_frame, height=42, fg_color="#0f172a",
            corner_radius=8)
        status.grid(row=2, column=0, sticky="ew", padx=10, pady=(2, 10))
        status.grid_columnconfigure(1, weight=1)
        self.status_badge = ctk.CTkLabel(
            status, text="HAZIR", width=72, corner_radius=7,
            fg_color="#1e3a5f", text_color="#93c5fd")
        self.status_badge.grid(row=0, column=0, padx=7, pady=7)
        self.info_label = ctk.CTkLabel(
            status, text="Bir görsel açın veya pencereye sürükleyip bırakın.",
            anchor="w", text_color="#cbd5e1")
        self.info_label.grid(row=0, column=1, sticky="ew", padx=6)
        self.progress = ctk.CTkProgressBar(
            status, width=100, mode="indeterminate", progress_color="#38bdf8")
        self.progress.grid(row=0, column=2, padx=10)
        self.progress.grid_remove()

        self._build_controls()

    def _build_drop_overlay(self):
        self.drop_overlay = ctk.CTkFrame(
            self.canvas_view, corner_radius=18,
            border_width=2, border_color="#2563eb", fg_color="#111c31")
        ctk.CTkLabel(
            self.drop_overlay, text="⇩",
            font=ctk.CTkFont(family="Segoe UI Symbol", size=42, weight="bold"),
            text_color="#60a5fa").pack(pady=(20, 0))
        self.drop_title = ctk.CTkLabel(
            self.drop_overlay, text="Logoyu buraya sürükleyin",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color="#f8fafc")
        self.drop_title.pack(pady=(3, 2))
        self.drop_subtitle = ctk.CTkLabel(
            self.drop_overlay,
            text="PNG · JPEG · WebP · AVIF · BMP · TIFF\n"
                 "Arka plan, renk ve CAD toleransı otomatik ayarlanır.",
            justify="center", text_color="#94a3b8")
        self.drop_subtitle.pack(pady=(0, 12))
        row = ctk.CTkFrame(self.drop_overlay, fg_color="transparent")
        row.pack(pady=(0, 20))
        ctk.CTkButton(
            row, text="Dosya Seç", width=105,
            command=self.pick_png).pack(side="left", padx=4)
        ctk.CTkButton(
            row, text="Panodan Yapıştır", width=120,
            fg_color="#334155", hover_color="#475569",
            command=self.paste_image).pack(side="left", padx=4)
        self._show_drop_overlay()

    def _show_drop_overlay(self, dragging: bool = False):
        if dragging:
            self.drop_overlay.configure(
                border_color="#22c55e", fg_color="#10251d")
            self.drop_title.configure(text="Bırakın, otomatik işleyelim")
            self.drop_subtitle.configure(
                text="Desteklenen ilk görsel güvenli biçimde açılacak.")
        else:
            self.drop_overlay.configure(
                border_color="#2563eb", fg_color="#111c31")
            self.drop_title.configure(text="Logoyu buraya sürükleyin")
            self.drop_subtitle.configure(
                text="PNG · JPEG · WebP · AVIF · BMP · TIFF\n"
                     "Arka plan, renk ve CAD toleransı otomatik ayarlanır.")
        self.drop_overlay.place(
            relx=0.5, rely=0.5, anchor="center",
            relwidth=0.68, relheight=0.52)
        self.drop_overlay.lift()

    def _hide_drop_overlay(self):
        self.drop_overlay.place_forget()

    def _enable_drag_drop(self):
        self.drop_target_register(DND_FILES)
        self.dnd_bind("<<DropEnter>>", self._on_drop_enter)
        self.dnd_bind("<<DropLeave>>", self._on_drop_leave)
        self.dnd_bind("<<Drop>>", self._on_drop)

    def _bind_shortcuts(self):
        self.bind_all("<Control-o>", lambda _event: self.pick_png())
        self.bind_all("<Control-v>", lambda _event: self.paste_image())
        self.bind_all("<Control-s>", lambda _event: self.save_layered_dxf())
        self.bind_all("<Control-Shift-S>", lambda _event: self.save_svg())

    def _on_drop_enter(self, _event):
        self._drag_active = True
        self._show_drop_overlay(dragging=True)
        return COPY

    def _on_drop_leave(self, _event):
        self._drag_active = False
        if self.rgba is None:
            self._show_drop_overlay()
        else:
            self._hide_drop_overlay()
        return COPY

    def _on_drop(self, event):
        self._drag_active = False
        paths = drop_support.split_drop_data(event.data, self.tk.splitlist)
        accepted = drop_support.supported_files(paths)
        if not accepted:
            self._show_drop_overlay()
            self._set_status(
                "HATA", "Desteklenen bir görsel bulunamadı.",
                color="#7f1d1d", text_color="#fecaca")
            messagebox.showwarning(
                "Dosya bırakılamadı",
                "PNG, JPEG, WebP, AVIF, BMP veya TIFF dosyası bırakın.")
            return COPY
        if len(accepted) < len(paths):
            self._set_status(
                "BİLGİ",
                f"{len(paths)} öğeden desteklenen ilk görsel açılıyor.",
                color="#3f3f46", text_color="#e4e4e7")
        self._load_path(accepted[0])
        return COPY

    def _set_status(self, badge: str, text: str, *,
                    color: str = "#1e3a5f", text_color: str = "#93c5fd",
                    busy: bool = False):
        self.status_badge.configure(
            text=badge, fg_color=color, text_color=text_color)
        self.info_label.configure(text=text)
        if busy:
            self.progress.grid()
            self.progress.start()
        else:
            self.progress.stop()
            self.progress.grid_remove()

    def _fit_view(self):
        self.canvas_view.fit_to_window()
        self._update_zoom_label()

    def _on_view_mode(self, value):
        self.canvas_view.set_display_mode({
            "Birlikte": "combined", "Raster": "raster", "CAD": "vector",
        }.get(value, "combined"))

    def _zoom(self, f):
        self.canvas_view.zoom_by(f)
        self._update_zoom_label()

    def _update_zoom_label(self):
        self.zoom_label.configure(text=f"%{self.canvas_view.zoom_percent}")

    def _on_selection(self, excluded: set):
        n = len(excluded)
        if n:
            self.info_label.configure(
                text=self._last_info + f"   |   {n} kontur çıkarıldı (kırmızı)"
            )
        else:
            self.info_label.configure(text=self._last_info)

    def _build_controls(self):
        p = self.sidebar
        self._control_bindings = []
        self._syncing_controls = False

        # Tüm ayar değişkenleri tek yerde oluşturulur. Hızlı ve Gelişmiş
        # sekmeleri aynı modeli kontrol eder.
        self.auto_var = ctk.BooleanVar(value=True)
        self.quality_preset_var = ctk.StringVar(value="JPEG / WebP logo")
        self.engine_var = ctk.StringVar(value="Otomatik")
        self.bg_tolerance_var = ctk.DoubleVar(value=24.0)
        self.color_count_var = ctk.IntVar(value=4)
        self.denoise_var = ctk.IntVar(value=3)
        self.detail_var = ctk.IntVar(value=72)
        self.minarea_var = ctk.IntVar(value=8)
        self.holes_var = ctk.BooleanVar(value=True)
        self.outtype_var = ctk.StringVar(value=dxf_mod.OUT_CAD)
        self.fittol_var = ctk.DoubleVar(value=0.2)
        self.scaleref_var = ctk.StringVar(value=geo_mod.SCALE_WIDTH)
        self.outscale_var = ctk.StringVar(value="1")
        self.kerf_var = ctk.DoubleVar(value=0.0)
        self.kerf_mode_var = ctk.StringVar(value="outside")
        self.r12_var = ctk.BooleanVar(value=False)
        self.separate_layers_var = ctk.BooleanVar(value=False)

        # Eski API ile uyumluluk değişkenleri; ana işlem hattında görünmez.
        self.detect_var = ctk.StringVar(value=mask_mod.MODE_AUTO)
        self.threshold_var = ctk.IntVar(value=128)
        self.invert_var = ctk.BooleanVar(value=False)
        self.smooth_var = ctk.IntVar(value=0)
        self.simplify_var = ctk.DoubleVar(value=0)
        self.morph_var = ctk.IntVar(value=0)

        ctk.CTkLabel(
            p, text="İşleme Ayarları",
            font=ctk.CTkFont(family="Segoe UI", size=16, weight="bold"),
            anchor="w").pack(fill="x", padx=14, pady=(14, 4))
        ctk.CTkLabel(
            p, text="Otomatik sonuçla başlayın; gerekirse gelişmiş ayarlara geçin.",
            text_color="#64748b", justify="left", wraplength=290,
            anchor="w").pack(fill="x", padx=14, pady=(0, 8))

        tabs = ctk.CTkTabview(p, width=312)
        tabs.pack(fill="both", expand=True, padx=5, pady=(0, 5))
        quick_tab = tabs.add("Hızlı")
        advanced_tab = tabs.add("Gelişmiş")
        quick = ctk.CTkScrollableFrame(quick_tab, fg_color="transparent")
        quick.pack(fill="both", expand=True)
        advanced = ctk.CTkScrollableFrame(advanced_tab, fg_color="transparent")
        advanced.pack(fill="both", expand=True)

        ctk.CTkCheckBox(
            quick, text="Dosya açılınca otomatik ayarla",
            variable=self.auto_var,
        ).pack(fill="x", padx=8, pady=(6, 4))
        self.auto_summary_label = ctk.CTkLabel(
            quick,
            text="Görsel açıldığında arka plan, renk, detay ve CAD toleransı ölçülür.",
            anchor="w", justify="left", wraplength=270, text_color="#9ca3af",
        )
        self.auto_summary_label.pack(fill="x", padx=8, pady=(2, 7))
        ctk.CTkButton(
            quick, text="Görseli Yeniden Analiz Et",
            command=self._run_auto_analysis,
        ).pack(fill="x", padx=8, pady=(0, 12))

        ctk.CTkLabel(quick, text="Nihai ölçü", anchor="w").pack(
            fill="x", padx=8)
        scale_button = ctk.CTkSegmentedButton(
            quick, values=["Genişlik", "Yükseklik"],
            command=self._on_scaleref)
        scale_button.set("Genişlik")
        scale_button.pack(fill="x", padx=8, pady=3)
        row = ctk.CTkFrame(quick, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=(0, 10))
        self.target_entry = ctk.CTkEntry(row, placeholder_text="100")
        self.target_entry.insert(0, "100")
        self.target_entry.pack(side="left", fill="x", expand=True)
        self.target_entry.bind("<KeyRelease>", lambda _e: self._schedule_preview())
        ctk.CTkLabel(row, text="mm").pack(side="left", padx=(6, 0))

        ctk.CTkLabel(quick, text="Çıktı geometrisi", anchor="w").pack(
            fill="x", padx=8)
        seg = ctk.CTkSegmentedButton(
            quick, values=["CAD", "Polyline", "Spline"],
            command=self._on_outtype)
        seg.set("CAD")
        seg.pack(fill="x", padx=8, pady=(2, 12))

        ctk.CTkLabel(
            quick,
            text="Kaydetme işlemleri üst araç çubuğundadır.\n"
                 "Ctrl+S: DXF  ·  Ctrl+Shift+S: SVG",
            justify="left", text_color="#64748b",
        ).pack(fill="x", padx=8, pady=(4, 10))

        ctk.CTkLabel(advanced, text="Kalite Preseti", anchor="w").pack(
            fill="x", padx=8, pady=(5, 0))
        ctk.CTkOptionMenu(
            advanced, values=list(PRESETS), variable=self.quality_preset_var,
            command=self._apply_quality_preset).pack(
                fill="x", padx=8, pady=(2, 5))
        ctk.CTkLabel(advanced, text="Vektör motoru", anchor="w").pack(
            fill="x", padx=8)
        ctk.CTkSegmentedButton(
            advanced, values=["Otomatik", "CAD Teknik", "Logo Akıllı"],
            variable=self.engine_var, command=lambda _value: self._schedule_preview(),
        ).pack(fill="x", padx=8, pady=(2, 6))
        self._slider(advanced, "Arka plan toleransı", self.bg_tolerance_var,
                     2, 60, 58)
        self._slider(advanced, "Detay hassasiyeti", self.detail_var, 2, 98, 96)
        self._slider(advanced, "Renk katmanı", self.color_count_var, 1, 16, 15)
        self._slider(advanced, "Kenar koruyan temizlik",
                     self.denoise_var, 0, 8, 8)
        self._slider(advanced, "Minimum detay alanı (px)",
                     self.minarea_var, 0, 500, steps=100)
        ctk.CTkCheckBox(
            advanced, text="İç delikleri dahil et", variable=self.holes_var,
            command=self._schedule_preview,
        ).pack(fill="x", padx=8, pady=(2, 8))

        self._slider(advanced, "CAD sapma limiti mm (düşük = daha sadık)",
                     self.fittol_var, 0.03, 2.0, steps=79)
        ctk.CTkLabel(advanced, text="Üretim hazırlığı", anchor="w").pack(
            fill="x", padx=8, pady=(6, 0))
        self._slider(advanced, "Kerf (mm)", self.kerf_var, 0.0, 1.0, 40)
        ctk.CTkOptionMenu(
            advanced, values=["outside", "inside", "center"],
            variable=self.kerf_mode_var).pack(fill="x", padx=8, pady=2)
        ctk.CTkCheckBox(advanced, text="Lazer uyumlu DXF R12",
                        variable=self.r12_var).pack(fill="x", padx=8, pady=2)
        ctk.CTkCheckBox(advanced, text="Katmanları ayrı dosyalara yaz",
                        variable=self.separate_layers_var).pack(fill="x", padx=8, pady=2)
        ctk.CTkButton(
            advanced, text="Gelişmiş DXF Kaydet", command=self.save_layered_dxf,
        ).pack(fill="x", padx=8, pady=(10, 4))

    def _slider(self, parent, label, var, lo, hi, steps=None):
        lbl = ctk.CTkLabel(parent, text=f"{label}: {var.get()}", anchor="w")
        lbl.pack(fill="x", padx=8)

        def on_change(v):
            if self._syncing_controls:
                return
            val = round(float(v), 2)
            if isinstance(var, ctk.IntVar):
                val = int(round(val))
            var.set(val)
            lbl.configure(text=f"{label}: {val}")
            if hasattr(self, "auto_var"):
                self.auto_var.set(False)
            self._schedule_preview()

        n = steps if steps else int(hi - lo)
        s = ctk.CTkSlider(parent, from_=lo, to=hi, number_of_steps=n, command=on_change)
        s.set(var.get())
        s.pack(fill="x", padx=8, pady=(0, 6))
        self._control_bindings.append((var, s, lbl, label))

    def _sync_controls(self):
        self._syncing_controls = True
        try:
            for var, slider, label_widget, label in self._control_bindings:
                value = var.get()
                slider.set(value)
                label_widget.configure(text=f"{label}: {value}")
        finally:
            self._syncing_controls = False

    def _on_outtype(self, value):
        mapping = {
            "CAD": dxf_mod.OUT_CAD,
            "Polyline": dxf_mod.OUT_POLYLINE,
            "Spline": dxf_mod.OUT_SPLINE,
        }
        self.outtype_var.set(mapping.get(value, dxf_mod.OUT_CAD))
        self._schedule_preview()

    def _apply_quality_preset(self, name):
        preset = PRESETS[name]
        self.auto_var.set(False)
        self.bg_tolerance_var.set(preset["background_tolerance"])
        self.color_count_var.set(preset["color_count"])
        self.denoise_var.set(preset["denoise"])
        self._sync_controls()
        self._schedule_preview()

    def _on_scaleref(self, value):
        self.scaleref_var.set(
            geo_mod.SCALE_HEIGHT if value in {"Yükseklik", "Yukseklik"}
            else geo_mod.SCALE_WIDTH
        )
        self._schedule_preview()

    def _run_auto_analysis(self):
        if self.rgba is None:
            self.auto_summary_label.configure(
                text="Otomatik analiz için önce bir görsel açın.")
            return
        try:
            target = float(self.target_entry.get())
        except (ValueError, TypeError):
            target = 100.0
        try:
            result = auto_settings.analyze(
                self.rgba, self.png_path, target_mm=target)
        except Exception as exc:
            self.auto_summary_label.configure(
                text=f"Otomatik analiz tamamlanamadı: {exc}")
            self._schedule_preview(0)
            return

        self.bg_tolerance_var.set(result.background_tolerance)
        self.color_count_var.set(result.color_count)
        self.denoise_var.set(result.denoise)
        self.detail_var.set(result.detail_sensitivity)
        self.minarea_var.set(result.min_area)
        self.fittol_var.set(result.fit_tol)
        self.engine_var.set({
            "technical-cad": "CAD Teknik",
            "smart-logo": "Logo Akıllı",
        }.get(result.engine, "Otomatik"))
        if result.preset_name in PRESETS:
            self.quality_preset_var.set(result.preset_name)
        self._sync_controls()
        self.auto_summary_label.configure(
            text=f"%{round(result.confidence*100)} güven — {result.summary}")
        self._schedule_preview(0)

    # ------------------------------------------------------------- settings
    def _settings(self) -> pl.Settings:
        try:
            target = float(self.target_entry.get())
        except (ValueError, TypeError):
            target = 100.0
        try:
            out_scale = float(self.outscale_var.get())
        except (ValueError, TypeError):
            out_scale = 1.0
        return pl.Settings(
            detect_mode=self.detect_var.get(),
            threshold=self.threshold_var.get(),
            invert=self.invert_var.get(),
            morph=self.morph_var.get(),
            smooth=self.smooth_var.get(),
            simplify=self.simplify_var.get(),
            min_area=float(self.minarea_var.get()),
            include_holes=self.holes_var.get(),
            out_type=self.outtype_var.get(),
            target_mm=target,
            scale_ref=self.scaleref_var.get(),
            out_scale=out_scale,
            fit_tol=self.fittol_var.get(),
        )

    # --------------------------------------------------------------- actions
    def _prepare_new_image(self):
        self._pil_img = None
        self.last_document = None
        self.last_result = None
        self._last_document_settings = None
        self.canvas_view.excluded.clear()
        self.header_dxf_button.configure(state="disabled")
        self.header_svg_button.configure(state="disabled")
        self._hide_drop_overlay()

    def _load_path(self, path):
        path = os.fspath(path)
        try:
            rgba = pl.load_rgba(path)
        except Exception as exc:
            if self.rgba is None:
                self._show_drop_overlay()
            self._set_status(
                "HATA", f"Görsel açılamadı: {exc}",
                color="#7f1d1d", text_color="#fecaca")
            messagebox.showerror("Görsel açılamadı", str(exc))
            return False
        self.rgba = rgba
        self.png_path = path
        self._prepare_new_image()
        name = os.path.basename(path)
        height, width = rgba.shape[:2]
        self.header_file_label.configure(
            text=f"{name}   ·   {width} × {height} px")
        self._set_status(
            "ANALİZ", f"{name} inceleniyor…",
            color="#164e63", text_color="#a5f3fc", busy=True)
        if self.auto_var.get():
            self._run_auto_analysis()
        else:
            self.refresh_preview()
        return True

    def pick_png(self):
        path = filedialog.askopenfilename(
            title="Görsel seç",
            filetypes=[("Görüntüler", "*.png *.jpg *.jpeg *.webp *.avif *.bmp *.tif *.tiff"),
                       ("Tüm dosyalar", "*.*")],
        )
        if not path:
            return
        self._load_path(path)

    def paste_image(self):
        try:
            image = imaging.load_clipboard()
            self.rgba = np.asarray(image, dtype=np.uint8)
            self.png_path = None
        except Exception as exc:
            messagebox.showerror("Pano", str(exc))
            return
        self.png_path = None
        self._prepare_new_image()
        height, width = self.rgba.shape[:2]
        self.header_file_label.configure(
            text=f"Panodan görsel   ·   {width} × {height} px")
        self._set_status(
            "ANALİZ", "Panodaki görsel inceleniyor…",
            color="#164e63", text_color="#a5f3fc", busy=True)
        if self.auto_var.get():
            self._run_auto_analysis()
        else:
            self.refresh_preview()

    def _document_settings(self):
        settings = self._settings()
        engine = {
            "Otomatik": "auto",
            "CAD Teknik": "technical-cad",
            "Logo Akıllı": "smart-logo",
        }.get(self.engine_var.get(), "auto")
        return doc_pipeline.DocumentSettings(
            target_mm=settings.target_mm, scale_ref=settings.scale_ref,
            min_area=settings.min_area, simplify=max(0.1, settings.simplify),
            fit_tol=settings.fit_tol, color_count=self.color_count_var.get(),
            background_tolerance=self.bg_tolerance_var.get(),
            denoise=self.denoise_var.get(),
            detail_sensitivity=self.detail_var.get(),
            include_holes=self.holes_var.get(),
            engine=engine,
        )

    def _document(self):
        settings = self._document_settings()
        if self.last_document is not None and settings == self._last_document_settings:
            return deepcopy(self.last_document)
        return doc_pipeline.process_document(self.rgba, settings)

    def _result_from_document(self, document):
        contours_mm = [
            cnt_mod.Contour(path.points, path.is_hole)
            for layer in document.layers for region in layer.regions
            for path in region.paths
        ]
        return pl.Result(
            contours_mm=contours_mm,
            contours_px=document.metadata.get("px_contours", []),
            primitives=document.metadata.get("primitives", []),
            width_mm=document.width_mm,
            height_mm=document.height_mm,
            image_size=(self.rgba.shape[1], self.rgba.shape[0]),
            mm_scale=document.metadata.get("mm_scale", 0.0),
            px_min_x=document.metadata.get("px_min_x", 0.0),
            px_max_y=document.metadata.get("px_max_y", 0.0),
        )

    def _without_excluded(self, document):
        result = deepcopy(document)
        index = 0
        for layer in result.layers:
            kept = []
            for region in layer.regions:
                if index not in self.canvas_view.excluded:
                    kept.append(region)
                index += len(region.paths)
            layer.regions = kept
        return result

    def _schedule_preview(self, delay: int = 300):
        if self._preview_after_id is not None:
            try:
                self.after_cancel(self._preview_after_id)
            except TclError:
                pass
        self._preview_after_id = self.after(delay, self.refresh_preview)

    def refresh_preview(self):
        if self.rgba is None:
            return
        self._preview_after_id = None
        self._preview_generation += 1
        generation = self._preview_generation
        rgba = self.rgba
        settings = self._document_settings()
        self._set_status(
            "İŞLENİYOR",
            "Vektör hesaplanıyor… Arayüzü kullanmaya devam edebilirsiniz.",
            color="#164e63", text_color="#a5f3fc", busy=True)

        def worker():
            try:
                document = doc_pipeline.process_document(rgba, settings)
                error = None
            except Exception as exc:
                document, error = None, exc
            self._preview_queue.put(
                (generation, rgba, settings, document, error))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_preview_results(self):
        """İşçi sonuçlarını Tk ana iş parçacığında güvenle uygular."""
        try:
            while True:
                item = self._preview_queue.get_nowait()
                self._finish_preview(*item)
        except queue.Empty:
            pass
        try:
            self.after(40, self._poll_preview_results)
        except TclError:
            # Pencere kapanırken Tcl yorumlayıcısı artık mevcut olmayabilir.
            pass

    def _finish_preview(self, generation, rgba, settings, document, error):
        if generation != self._preview_generation or rgba is not self.rgba:
            return
        if error is not None:
            self._set_status(
                "HATA", f"İşleme tamamlanamadı: {error}",
                color="#7f1d1d", text_color="#fecaca")
            return
        res = self._result_from_document(document)
        self.last_document = document
        self._last_document_settings = settings
        self.last_result = res
        if self._pil_img is None:
            self._pil_img = Image.fromarray(self.rgba, "RGBA")
        self.canvas_view.set_data(self._pil_img, res)
        self._update_zoom_label()
        n = len(res.contours_mm)
        profile = {
            dxf_mod.OUT_CAD: "r2018",
            dxf_mod.OUT_POLYLINE: "polyline",
            dxf_mod.OUT_SPLINE: "spline",
        }.get(self.outtype_var.get(), "r2018")
        nprim = dxf_mod.estimate_document_entities(document, profile)
        detail = f"{nprim} DXF varlığı / {n} kontur"
        effective = document.metadata.get("effective_fit_tol", self.fittol_var.get())
        engine = {
            "smart-logo": "Logo Akıllı",
            "technical-cad": "CAD Teknik",
        }.get(document.metadata.get("engine"), str(document.metadata.get("engine", "?")))
        resolution = float(document.metadata.get("raster_resolution_mm", 0.0))
        deviation = float(document.metadata.get("max_fit_deviation_mm", 0.0))
        strategies = document.metadata.get("fit_strategies", {})
        global_count = sum(
            int(value) for key, value in strategies.items()
            if str(key).startswith("global-"))
        strategy_count = sum(int(value) for value in strategies.values())
        global_share = round(100*global_count/max(strategy_count, 1))
        self._last_info = (
            f"{engine} | {res.width_mm:.1f} x {res.height_mm:.1f} mm | {detail} | "
            f"maks sapma {deviation:.3f}/{effective:.3f} mm | "
            f"global model %{global_share} | kaynak pikseli ≈ {resolution:.3f} mm"
        )
        self._set_status(
            "HAZIR", self._last_info,
            color="#14532d", text_color="#bbf7d0")
        self.header_dxf_button.configure(state="normal")
        self.header_svg_button.configure(state="normal")
        self._on_selection(self.canvas_view.excluded)

    def save_dxf(self):
        if self.rgba is None:
            messagebox.showwarning("Uyari", "Önce bir görsel seçin.")
            return
        default = ((os.path.splitext(os.path.basename(self.png_path))[0]
                    if self.png_path else "pano") + ".dxf")
        out = filedialog.asksaveasfilename(
            title="DXF kaydet", defaultextension=".dxf", initialfile=default,
            filetypes=[("DXF dosyalari", "*.dxf")],
        )
        if not out:
            return
        try:
            document = self._without_excluded(self._document())
            profile = {
                dxf_mod.OUT_CAD: "r2018",
                dxf_mod.OUT_POLYLINE: "polyline",
                dxf_mod.OUT_SPLINE: "spline",
            }[self.outtype_var.get()]
            outputs = dxf_mod.write_document_dxf(document, out, profile=profile)
        except Exception as e:
            messagebox.showerror("Hata", f"DXF yazilamadi:\n{e}")
            return
        kept = sum(len(region.paths) for layer in document.layers
                   for region in layer.regions)
        messagebox.showinfo(
            "Tamam",
            f"DXF kaydedildi:\n{outputs[0]}\n\n"
            f"Ölçü: {document.width_mm:.1f} x {document.height_mm:.1f} mm\n"
            f"Kontur: {kept} yazildi"
            + (f", {len(self.canvas_view.excluded)} cikarildi"
               if self.canvas_view.excluded else ""),
        )

    def save_layered_dxf(self):
        if self.rgba is None:
            messagebox.showwarning("Uyarı", "Önce bir görsel seçin.")
            return
        out = filedialog.asksaveasfilename(
            title="Katmanlı DXF kaydet", defaultextension=".dxf",
            filetypes=[("DXF dosyaları", "*.dxf")])
        if not out:
            return
        try:
            document = self._document()
            document = self._without_excluded(document)
            document = fabrication.offset_document(
                document, self.kerf_var.get(), self.kerf_mode_var.get())
            report = validation.validate_document(document)
            if not report.valid:
                raise ValueError("; ".join(issue.message for issue in report.issues[:5]))
            outputs = dxf_mod.write_document_dxf(
                document, out, profile="r12" if self.r12_var.get() else "r2018",
                separate=self.separate_layers_var.get())
            if self.separate_layers_var.get():
                verification_documents = []
                for layer in document.visible_layers():
                    selected = deepcopy(document)
                    selected.layers = [deepcopy(layer)]
                    verification_documents.append(selected)
            else:
                verification_documents = [document]
            roundtrips = [
                cad_validation.validate_dxf_roundtrip(source, written)
                for source, written in zip(verification_documents, outputs)
            ]
        except Exception as exc:
            messagebox.showerror("DXF", f"Yazılamadı:\n{exc}")
            return
        failed = [item for item in roundtrips if not item.passed]
        metric = max((item.max_deviation_mm for item in roundtrips), default=0.0)
        text = (
            f"{len(outputs)} DXF kaydedildi ve geri okunarak doğrulandı.\n"
            f"Maksimum serileştirme sapması: {metric:.4f} mm\n"
            f"Kopuk uç: {sum(item.dangling_endpoints for item in roundtrips)}\n\n"
            + "\n".join(map(str, outputs)))
        if failed:
            messagebox.showwarning(
                "DXF doğrulama uyarısı",
                text + "\n\nDosya yazıldı fakat ölçüsel denetim sınırı aşıldı.")
        else:
            messagebox.showinfo("Tamam", text)

    def save_svg(self):
        if self.rgba is None:
            messagebox.showwarning("Uyarı", "Önce bir görsel seçin.")
            return
        out = filedialog.asksaveasfilename(
            title="SVG kaydet", defaultextension=".svg",
            filetypes=[("SVG dosyaları", "*.svg")])
        if not out:
            return
        try:
            document = self._document()
            document = self._without_excluded(document)
            document = fabrication.offset_document(
                document, self.kerf_var.get(), self.kerf_mode_var.get())
            outputs = svg_writer.write_svg(
                document, out, separate=self.separate_layers_var.get())
        except Exception as exc:
            messagebox.showerror("SVG", f"Yazılamadı:\n{exc}")
            return
        messagebox.showinfo("Tamam", f"{len(outputs)} SVG kaydedildi:\n" +
                            "\n".join(map(str, outputs)))


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
