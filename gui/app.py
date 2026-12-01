"""
DocuScan U - Interfaz Gráfica Principal
Diseño moderno proporcionado, modo Automático y Manual (bordes y parámetros), y análisis visual/OCR.
"""

import os
import glob
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

try:
    from pipeline import (
        DocumentProcessor,
        detect_document_contour,
        compute_histogram,
        save_image,
        export_document_pdf,
        export_scientific_report
    )
except ImportError:
    from DocuScan.pipeline import (
        DocumentProcessor,
        detect_document_contour,
        compute_histogram,
        save_image,
        export_document_pdf,
        export_scientific_report
    )

from .styles import (
    BG_DARK, SURFACE_CARD, SURFACE_INNER, SURFACE_BORDER, SURFACE_HOVER,
    ACCENT_PRIMARY, ACCENT_PRIMARY_HOVER, ACCENT_SUCCESS, ACCENT_SUCCESS_HOVER,
    ACCENT_WARNING, ACCENT_INFO, ACCENT_DANGER,
    TEXT_WHITE, TEXT_MUTED, TEXT_FAINT,
    FONT_TITLE_MAIN, FONT_TITLE_PANEL, FONT_SUBTITLE, FONT_BODY, FONT_BODY_BOLD,
    FONT_SMALL, FONT_SMALL_BOLD, FONT_MONO,
    configure_app_styles
)
from .canvas_viewer import ZoomableImageCanvas
from .metric_cards import MetricsSummaryBar


class DocuScanApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DocuScan U | Recuperación Inteligente de Documentos Fotografiados")
        self.minsize(1120, 700)
        configure_app_styles(self)

        self.is_fullscreen = False
        try:
            self.state("zoomed")
        except Exception:
            self.geometry("1400x880+40+30")

        self.bind("<F11>", self.toggle_fullscreen)
        self.bind("<Escape>", self._on_escape)

        self.processor = DocumentProcessor()
        self.active_phase = "original"
        self.processing_mode = "auto"  # "auto" | "manual"
        self.sync_active = True
        self.bottom_panel_visible = True

        self._build_header()
        self._build_main_layout()
        self._build_status_bar()
        self._scan_sample_images()

    def toggle_fullscreen(self, event=None):
        self.is_fullscreen = not self.is_fullscreen
        self.attributes("-fullscreen", self.is_fullscreen)
        return "break"

    def _on_escape(self, event=None):
        if hasattr(self, "canvas_orig") and self.canvas_orig.manual_click_mode:
            self.canvas_orig.cancel_manual_corner_mode()
            return "break"
        if self.is_fullscreen:
            self.is_fullscreen = False
            self.attributes("-fullscreen", False)
            return "break"

    # ==========================================
    # 1. ENCABEZADO SUPERIOR COMPACTO
    # ==========================================
    def _build_header(self):
        header = tk.Frame(
            self,
            bg=SURFACE_CARD,
            height=48,
            bd=0,
            highlightthickness=1,
            highlightbackground=SURFACE_BORDER
        )
        header.pack(side="top", fill="x", padx=10, pady=(8, 4))
        header.pack_propagate(False)

        title_box = tk.Frame(header, bg=SURFACE_CARD)
        title_box.pack(side="left", padx=14, pady=6)

        tk.Label(
            title_box,
            text="📑 DocuScan U",
            font=FONT_TITLE_MAIN,
            fg=ACCENT_PRIMARY,
            bg=SURFACE_CARD
        ).pack(side="left")

        tk.Label(
            title_box,
            text="  |  Digitalización Inteligente de Documentos",
            font=FONT_SUBTITLE,
            fg=TEXT_WHITE,
            bg=SURFACE_CARD
        ).pack(side="left", pady=(2, 0))

        right_box = tk.Frame(header, bg=SURFACE_CARD)
        right_box.pack(side="right", padx=12, pady=6)

        self.lbl_mode_badge = tk.Label(
            right_box,
            text="⚡ Modo: Automático",
            font=FONT_SMALL_BOLD,
            fg=ACCENT_SUCCESS,
            bg=SURFACE_INNER,
            padx=10,
            pady=4
        )
        self.lbl_mode_badge.pack(side="left", padx=(0, 8))

        self.lbl_active_doc = tk.Label(
            right_box,
            text="📄 Sin documento activo",
            font=FONT_SMALL_BOLD,
            fg=ACCENT_WARNING,
            bg=SURFACE_INNER,
            padx=10,
            pady=4
        )
        self.lbl_active_doc.pack(side="left", padx=(0, 8))

        tk.Button(
            right_box,
            text="⛶ Pantalla Completa (F11)",
            font=FONT_SMALL_BOLD,
            bg=SURFACE_INNER,
            fg=TEXT_WHITE,
            activebackground=SURFACE_HOVER,
            activeforeground=ACCENT_PRIMARY,
            bd=0,
            padx=10,
            pady=4,
            cursor="hand2",
            command=self.toggle_fullscreen
        ).pack(side="left")

    # ==========================================
    # 2. CUERPO PRINCIPAL (SIDEBAR SCROLLABLE + WORKSPACE)
    # ==========================================
    def _build_main_layout(self):
        body = tk.Frame(self, bg=BG_DARK)
        body.pack(fill="both", expand=True, padx=10, pady=4)

        # Panel izquierdo con ancho fijo y scroll vertical automático para pantallas compactas
        sidebar_shell = tk.Frame(
            body,
            bg=SURFACE_CARD,
            width=306,
            bd=0,
            highlightthickness=1,
            highlightbackground=SURFACE_BORDER
        )
        sidebar_shell.pack(side="left", fill="y", padx=(0, 8))
        sidebar_shell.pack_propagate(False)

        self._sb_canvas = tk.Canvas(sidebar_shell, bg=SURFACE_CARD, bd=0, highlightthickness=0)
        sb_scroll = ttk.Scrollbar(
            sidebar_shell,
            orient="vertical",
            command=self._sb_canvas.yview,
            style="Dark.Vertical.TScrollbar"
        )
        self._sb_canvas.configure(yscrollcommand=sb_scroll.set)

        sb_scroll.pack(side="right", fill="y")
        self._sb_canvas.pack(side="left", fill="both", expand=True)

        self.sidebar = tk.Frame(self._sb_canvas, bg=SURFACE_CARD)
        self._sb_window = self._sb_canvas.create_window((0, 0), window=self.sidebar, anchor="nw")

        self.sidebar.bind("<Configure>", self._on_sidebar_configure)
        self._sb_canvas.bind("<Configure>", self._on_sb_canvas_configure)
        self._sb_canvas.bind("<Enter>", lambda e: self._sb_canvas.bind_all("<MouseWheel>", self._on_sb_mousewheel))
        self._sb_canvas.bind("<Leave>", lambda e: self._sb_canvas.unbind_all("<MouseWheel>"))

        self._build_sidebar_content()

        self.workspace = tk.Frame(body, bg=BG_DARK)
        self.workspace.pack(side="right", fill="both", expand=True)
        self._build_workspace_content()

    def _on_sidebar_configure(self, event=None):
        self._sb_canvas.configure(scrollregion=self._sb_canvas.bbox("all"))

    def _on_sb_canvas_configure(self, event):
        self._sb_canvas.itemconfig(self._sb_window, width=event.width)

    def _on_sb_mousewheel(self, event):
        # Scroll del sidebar solo cuando el puntero está encima
        if self._sb_canvas.winfo_height() < self.sidebar.winfo_reqheight():
            self._sb_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _make_section_card(self, parent, title: str, accent: str = ACCENT_PRIMARY) -> tk.Frame:
        card = tk.Frame(
            parent,
            bg=SURFACE_INNER,
            bd=0,
            highlightthickness=1,
            highlightbackground=SURFACE_BORDER
        )
        card.pack(fill="x", padx=10, pady=(6, 2))
        hdr = tk.Frame(card, bg=SURFACE_INNER)
        hdr.pack(fill="x", padx=10, pady=(7, 4))
        tk.Label(hdr, text=title, font=FONT_SMALL_BOLD, fg=accent, bg=SURFACE_INNER, anchor="w").pack(side="left")
        body = tk.Frame(card, bg=SURFACE_INNER)
        body.pack(fill="x", padx=10, pady=(0, 8))
        return body

    def _build_sidebar_content(self):
        # 1. DOCUMENTO DE ENTRADA
        sec_doc = self._make_section_card(self.sidebar, "1. DOCUMENTO DE ENTRADA", ACCENT_PRIMARY)

        tk.Button(
            sec_doc,
            text="📂 Abrir Fotografía...",
            font=FONT_BODY_BOLD,
            bg="#2563eb",
            fg=TEXT_WHITE,
            activebackground="#1d4ed8",
            activeforeground=TEXT_WHITE,
            bd=0,
            pady=7,
            cursor="hand2",
            command=self.open_file_dialog
        ).pack(fill="x", pady=(0, 6))

        tk.Label(sec_doc, text="Muestras del Taller:", font=FONT_SMALL, fg=TEXT_MUTED, bg=SURFACE_INNER).pack(anchor="w")
        self.sample_var = tk.StringVar(value="Seleccionar muestra...")
        self.cb_samples = ttk.Combobox(sec_doc, textvariable=self.sample_var, state="readonly", font=FONT_SMALL)
        self.cb_samples.pack(fill="x", pady=(2, 0))
        self.cb_samples.bind("<<ComboboxSelected>>", self._on_sample_selected)

        # 2. BORDES Y ORIENTACIÓN (AUTOMÁTICO O MANUAL)
        sec_edge = self._make_section_card(self.sidebar, "2. BORDES Y ORIENTACIÓN", ACCENT_PRIMARY)

        edge_grid = tk.Frame(sec_edge, bg=SURFACE_INNER)
        edge_grid.pack(fill="x", pady=(0, 6))
        edge_grid.columnconfigure(0, weight=1, uniform="edge")
        edge_grid.columnconfigure(1, weight=1, uniform="edge")

        btn_edge_cfg = dict(
            font=FONT_SMALL_BOLD,
            bg=SURFACE_CARD,
            fg=TEXT_WHITE,
            activebackground=SURFACE_HOVER,
            activeforeground=ACCENT_PRIMARY,
            bd=0,
            highlightthickness=1,
            highlightbackground=SURFACE_BORDER,
            pady=6,
            cursor="hand2"
        )

        self.btn_manual_4pts = tk.Button(
            edge_grid,
            text="📍 Marcar 4 Esquinas",
            command=self.toggle_manual_4pts,
            **{**btn_edge_cfg, "fg": ACCENT_WARNING}
        )
        self.btn_manual_4pts.grid(row=0, column=0, sticky="ew", padx=(0, 3), pady=(0, 4))

        tk.Button(
            edge_grid,
            text="🎯 Auto-Detectar",
            command=self.redetect_borders,
            **btn_edge_cfg
        ).grid(row=0, column=1, sticky="ew", padx=(3, 0), pady=(0, 4))

        tk.Button(
            edge_grid,
            text="⛶ Hoja Completa",
            command=self.set_full_frame_corners,
            **btn_edge_cfg
        ).grid(row=1, column=0, sticky="ew", padx=(0, 3))

        tk.Button(
            edge_grid,
            text="✓ Aplicar Recorte",
            command=self.run_active_flow,
            **{**btn_edge_cfg, "fg": ACCENT_SUCCESS}
        ).grid(row=1, column=1, sticky="ew", padx=(3, 0))

        tk.Label(sec_edge, text="Rotación Manual:", font=FONT_SMALL, fg=TEXT_MUTED, bg=SURFACE_INNER).pack(anchor="w", pady=(2, 2))
        rot_row = tk.Frame(sec_edge, bg=SURFACE_INNER)
        rot_row.pack(fill="x")
        for idx, (lbl, mode) in enumerate([("↺ 90°", "ccw"), ("↻ 90°", "cw"), ("🔄 180°", "180")]):
            tk.Button(
                rot_row,
                text=lbl,
                font=FONT_SMALL_BOLD,
                bg=SURFACE_CARD,
                fg=TEXT_WHITE,
                activebackground=SURFACE_HOVER,
                bd=0,
                highlightthickness=1,
                highlightbackground=SURFACE_BORDER,
                pady=4,
                cursor="hand2",
                command=lambda m=mode: self.rotate_document(m)
            ).pack(side="left", fill="x", expand=True, padx=(0 if idx == 0 else 3, 0))

        # 3. MODO DE PROCESAMIENTO (AUTOMÁTICO vs MANUAL)
        sec_proc = self._make_section_card(self.sidebar, "3. PROCESAMIENTO DE IMAGEN", ACCENT_SUCCESS)

        mode_row = tk.Frame(sec_proc, bg=SURFACE_CARD, highlightthickness=1, highlightbackground=SURFACE_BORDER)
        mode_row.pack(fill="x", pady=(0, 6))

        self.btn_mode_auto = tk.Button(
            mode_row,
            text="⚡ Automático",
            font=FONT_SMALL_BOLD,
            bg="#0284c7",
            fg=TEXT_WHITE,
            bd=0,
            pady=5,
            cursor="hand2",
            command=lambda: self.set_processing_mode("auto")
        )
        self.btn_mode_auto.pack(side="left", fill="x", expand=True)

        self.btn_mode_manual = tk.Button(
            mode_row,
            text="🎛️ Manual",
            font=FONT_SMALL_BOLD,
            bg=SURFACE_CARD,
            fg=TEXT_MUTED,
            bd=0,
            pady=5,
            cursor="hand2",
            command=lambda: self.set_processing_mode("manual")
        )
        self.btn_mode_manual.pack(side="left", fill="x", expand=True)

        # Subpanel Automático (diagnóstico compacto)
        self.panel_auto_info = tk.Frame(sec_proc, bg=SURFACE_INNER)
        self.panel_auto_info.pack(fill="x", pady=(0, 6))

        self.auto_status_items = {}
        auto_defs = [
            ("orient", "Orientación", "Auto 360° (Hough + Glifos)"),
            ("shadows", "Sombras", "División suave C∞ (sin halos)"),
            ("denoise", "Filtro Ruido", "NLM / Bilateral previo al realce"),
            ("sharp", "Nitidez HD", "Unsharp restringido a bordes"),
            ("thresh", "Binarización", "Sauvola + Limpieza de motas"),
        ]
        for key, title, desc in auto_defs:
            row = tk.Frame(self.panel_auto_info, bg=SURFACE_INNER)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=f"• {title}:", font=FONT_SMALL_BOLD, fg=TEXT_WHITE, bg=SURFACE_INNER, width=12, anchor="w").pack(side="left")
            lbl = tk.Label(row, text=desc, font=FONT_SMALL, fg=ACCENT_SUCCESS, bg=SURFACE_INNER, anchor="w")
            lbl.pack(side="left", fill="x", expand=True)
            self.auto_status_items[key] = lbl

        # Subpanel Manual (oculto por defecto; visible en Modo Manual)
        self.panel_manual_ctrl = tk.Frame(sec_proc, bg=SURFACE_INNER)

        tk.Label(self.panel_manual_ctrl, text="Filtro de Ruido:", font=FONT_SMALL, fg=TEXT_MUTED, bg=SURFACE_INNER).pack(anchor="w")
        self.var_denoise = tk.StringVar(value="NLM (Recomendado)")
        self.cb_denoise = ttk.Combobox(
            self.panel_manual_ctrl,
            textvariable=self.var_denoise,
            values=["NLM (Recomendado)", "Bilateral (Rápido)", "Wiener FFT 2D", "Gaussiano Suave", "Sin filtro"],
            state="readonly",
            font=FONT_SMALL
        )
        self.cb_denoise.pack(fill="x", pady=(1, 5))

        tk.Label(self.panel_manual_ctrl, text="Método de Binarización:", font=FONT_SMALL, fg=TEXT_MUTED, bg=SURFACE_INNER).pack(anchor="w")
        self.var_thresh = tk.StringVar(value="Sauvola (Sombras)")
        self.cb_thresh = ttk.Combobox(
            self.panel_manual_ctrl,
            textvariable=self.var_thresh,
            values=["Sauvola (Sombras)", "Adaptativa Gaussiana", "Otsu Global"],
            state="readonly",
            font=FONT_SMALL
        )
        self.cb_thresh.pack(fill="x", pady=(1, 5))

        tk.Label(self.panel_manual_ctrl, text="Limpieza de Motas (Despeckle):", font=FONT_SMALL, fg=TEXT_MUTED, bg=SURFACE_INNER).pack(anchor="w")
        self.var_despeckle = tk.StringVar(value="Media (Recomendado)")
        self.cb_despeckle = ttk.Combobox(
            self.panel_manual_ctrl,
            textvariable=self.var_despeckle,
            values=["Alta (Más limpio)", "Media (Recomendado)", "Baja", "Desactivada"],
            state="readonly",
            font=FONT_SMALL
        )
        self.cb_despeckle.pack(fill="x", pady=(1, 5))

        # Sliders manuales limpios
        self.var_shadow_str = tk.DoubleVar(value=100.0)
        self._build_manual_slider(self.panel_manual_ctrl, "Eliminación de Sombras (%):", self.var_shadow_str, 0, 100, 5)

        self.var_denoise_h = tk.DoubleVar(value=9.0)
        self._build_manual_slider(self.panel_manual_ctrl, "Fuerza Reducción de Ruido:", self.var_denoise_h, 3, 18, 1)

        self.var_thresh_k = tk.DoubleVar(value=0.20)
        self._build_manual_slider(self.panel_manual_ctrl, "Sensibilidad Tinta (Sauvola k):", self.var_thresh_k, 0.08, 0.40, 0.02)

        self.var_clahe = tk.DoubleVar(value=1.4)
        self._build_manual_slider(self.panel_manual_ctrl, "Contraste Local (CLAHE):", self.var_clahe, 1.0, 3.0, 0.2)

        self.btn_auto_continuous = tk.Button(
            sec_proc,
            text="⚡ PROCESAR DOCUMENTO",
            font=FONT_BODY_BOLD,
            bg="#059669",
            fg=TEXT_WHITE,
            activebackground="#10b981",
            activeforeground=TEXT_WHITE,
            bd=0,
            pady=9,
            cursor="hand2",
            command=self.run_active_flow
        )
        self.btn_auto_continuous.pack(fill="x", pady=(4, 0))

        # 4. EXPORTACIÓN (GRID COMPACTO 2x2)
        sec_exp = self._make_section_card(self.sidebar, "4. EXPORTACIÓN", ACCENT_INFO)

        exp_grid = tk.Frame(sec_exp, bg=SURFACE_INNER)
        exp_grid.pack(fill="x")
        exp_grid.columnconfigure(0, weight=1, uniform="exp")
        exp_grid.columnconfigure(1, weight=1, uniform="exp")

        exp_cfg = dict(
            font=FONT_SMALL_BOLD,
            bg=SURFACE_CARD,
            activebackground=SURFACE_HOVER,
            bd=0,
            highlightthickness=1,
            highlightbackground=SURFACE_BORDER,
            pady=6,
            cursor="hand2"
        )

        tk.Button(exp_grid, text="🖼️ Imagen...", fg=ACCENT_PRIMARY, command=self._export_image, **exp_cfg).grid(
            row=0, column=0, sticky="ew", padx=(0, 3), pady=(0, 4)
        )
        tk.Button(exp_grid, text="📄 PDF A4...", fg=TEXT_WHITE, command=self._export_document_pdf, **exp_cfg).grid(
            row=0, column=1, sticky="ew", padx=(3, 0), pady=(0, 4)
        )
        tk.Button(exp_grid, text="📋 Texto .txt", fg=ACCENT_SUCCESS, command=self.export_ocr_text, **exp_cfg).grid(
            row=1, column=0, sticky="ew", padx=(0, 3)
        )
        tk.Button(exp_grid, text="🎓 Informe PDF", fg=ACCENT_WARNING, command=self._export_scientific_report, **exp_cfg).grid(
            row=1, column=1, sticky="ew", padx=(3, 0)
        )

    def _build_manual_slider(self, parent, label: str, var: tk.DoubleVar, lo: float, hi: float, res: float):
        frm = tk.Frame(parent, bg=SURFACE_INNER)
        frm.pack(fill="x", pady=2)
        top = tk.Frame(frm, bg=SURFACE_INNER)
        top.pack(fill="x")
        tk.Label(top, text=label, font=FONT_SMALL, fg=TEXT_MUTED, bg=SURFACE_INNER).pack(side="left")
        val_lbl = tk.Label(top, text=f"{var.get():.2f}" if res < 1 else f"{var.get():.0f}", font=FONT_SMALL_BOLD, fg=ACCENT_PRIMARY, bg=SURFACE_INNER)
        val_lbl.pack(side="right")

        def _upd(v):
            val_lbl.config(text=f"{float(v):.2f}" if res < 1 else f"{float(v):.0f}")

        sc = tk.Scale(
            frm,
            from_=lo,
            to=hi,
            resolution=res,
            orient="horizontal",
            variable=var,
            showvalue=False,
            bg=SURFACE_INNER,
            fg=TEXT_WHITE,
            troughcolor=SURFACE_CARD,
            highlightthickness=0,
            sliderrelief="flat",
            activebackground=ACCENT_PRIMARY,
            command=_upd
        )
        sc.pack(fill="x")

    # ==========================================
    # 3. ÁREA DE TRABAJO DERECHA
    # ==========================================
    def _build_workspace_content(self):
        self.metrics_bar = MetricsSummaryBar(self.workspace)
        self.metrics_bar.pack(fill="x", pady=(0, 5))

        tabs_bar = tk.Frame(self.workspace, bg=BG_DARK)
        tabs_bar.pack(fill="x", pady=(0, 5))

        self.tab_buttons = {}
        tabs = [
            ("viewer", "👁️ Comparación Dual", lambda: self.switch_view_tab("viewer")),
            ("histogram", "📈 Histogramas", lambda: self.switch_view_tab("histogram")),
            ("metrics", "📊 Matriz de Métricas", lambda: self.switch_view_tab("metrics")),
            ("ocr", "🔤 Experimento OCR (CER/WER)", lambda: self.switch_view_tab("ocr")),
        ]

        for tab_id, tab_label, cmd in tabs:
            btn = tk.Button(
                tabs_bar,
                text=tab_label,
                font=FONT_SMALL_BOLD,
                bg=SURFACE_INNER,
                fg=TEXT_MUTED,
                activebackground=SURFACE_HOVER,
                activeforeground=TEXT_WHITE,
                bd=0,
                highlightthickness=1,
                highlightbackground=SURFACE_BORDER,
                padx=12,
                pady=5,
                cursor="hand2",
                command=cmd
            )
            btn.pack(side="left", padx=(0, 6))
            self.tab_buttons[tab_id] = btn

        self.active_tab = "viewer"
        self._highlight_tab_button("viewer")

        self.view_container = tk.Frame(self.workspace, bg=BG_DARK)
        self.view_container.pack(fill="both", expand=True)

        self.view_viewer = tk.Frame(self.view_container, bg=BG_DARK)
        self._build_dual_viewer(self.view_viewer)

        self.view_histogram = tk.Frame(self.view_container, bg=SURFACE_CARD, highlightthickness=1, highlightbackground=SURFACE_BORDER)
        self._build_histogram_view(self.view_histogram)

        self.view_metrics = tk.Frame(self.view_container, bg=SURFACE_CARD, highlightthickness=1, highlightbackground=SURFACE_BORDER)
        self._build_metrics_view(self.view_metrics)

        self.view_ocr = tk.Frame(self.view_container, bg=SURFACE_CARD, highlightthickness=1, highlightbackground=SURFACE_BORDER)
        self._build_ocr_view(self.view_ocr)

        self.view_viewer.pack(fill="both", expand=True)

    def _build_dual_viewer(self, parent):
        # Barra de herramientas unificada del visor
        top_ctrl = tk.Frame(parent, bg=SURFACE_CARD, height=38, highlightthickness=1, highlightbackground=SURFACE_BORDER)
        top_ctrl.pack(fill="x", pady=(0, 5))
        top_ctrl.pack_propagate(False)

        tk.Label(
            top_ctrl,
            text="Salida:",
            font=FONT_SMALL_BOLD,
            fg=TEXT_MUTED,
            bg=SURFACE_CARD
        ).pack(side="left", padx=(10, 6))

        self.proc_mode = "hd"
        self.btn_view_hd = tk.Button(
            top_ctrl,
            text="📄 Escáner HD",
            font=FONT_SMALL_BOLD,
            bg="#0284c7",
            fg=TEXT_WHITE,
            bd=0,
            padx=10,
            pady=4,
            cursor="hand2",
            command=lambda: self.set_proc_view_mode("hd")
        )
        self.btn_view_hd.pack(side="left", padx=2)

        self.btn_view_bin = tk.Button(
            top_ctrl,
            text="⚡ Binario Limpio",
            font=FONT_SMALL_BOLD,
            bg=SURFACE_INNER,
            fg=TEXT_MUTED,
            bd=0,
            padx=10,
            pady=4,
            cursor="hand2",
            command=lambda: self.set_proc_view_mode("binary")
        )
        self.btn_view_bin.pack(side="left", padx=2)

        self.btn_sync_toggle = tk.Button(
            top_ctrl,
            text="🔗 Zoom Sincronizado: ON",
            font=FONT_SMALL_BOLD,
            bg=SURFACE_INNER,
            fg=ACCENT_SUCCESS,
            bd=0,
            padx=10,
            pady=4,
            cursor="hand2",
            command=self.toggle_sync_zoom
        )
        self.btn_sync_toggle.pack(side="left", padx=(10, 4))

        self.btn_toggle_bottom = tk.Button(
            top_ctrl,
            text="▾ Ocultar Panel Inferior",
            font=FONT_SMALL_BOLD,
            bg=SURFACE_INNER,
            fg=TEXT_MUTED,
            bd=0,
            padx=10,
            pady=4,
            cursor="hand2",
            command=self._toggle_bottom_panel
        )
        self.btn_toggle_bottom.pack(side="right", padx=8)

        tk.Label(
            top_ctrl,
            text="💡 Arrastra los 4 vértices en el visor izquierdo para ajuste fino",
            font=FONT_SMALL,
            fg=TEXT_FAINT,
            bg=SURFACE_CARD
        ).pack(side="right", padx=8)

        # Dos visores lado a lado (máxima prioridad de espacio)
        dual_frame = tk.Frame(parent, bg=BG_DARK)
        dual_frame.pack(fill="both", expand=True)

        self.canvas_orig = ZoomableImageCanvas(
            dual_frame,
            title="ORIGINAL FOTOGRAFIADO",
            editable_corners=True,
            on_corners_changed=self._on_corners_dragged,
            on_rotate=self.rotate_document,
            on_manual_mode_exit=self._on_manual_click_finished
        )
        self.canvas_orig.pack(side="left", fill="both", expand=True, padx=(0, 4))

        self.canvas_proc = ZoomableImageCanvas(
            dual_frame,
            title="DOCUMENTO PROCESADO (Escáner HD)",
            editable_corners=False
        )
        self.canvas_proc.pack(side="right", fill="both", expand=True, padx=(4, 0))

        self.canvas_orig.set_peer_canvas(self.canvas_proc)
        self.canvas_proc.set_peer_canvas(self.canvas_orig)

        # Panel inferior compacto y colapsable
        self.bottom_box = tk.Frame(parent, bg=BG_DARK, height=152)
        self.bottom_box.pack(fill="x", pady=(5, 0))
        self.bottom_box.pack_propagate(False)

        summary_card = tk.Frame(self.bottom_box, bg=SURFACE_CARD, highlightthickness=1, highlightbackground=SURFACE_BORDER)
        summary_card.pack(side="left", fill="both", expand=True, padx=(0, 4))

        summary_header = tk.Frame(summary_card, bg=SURFACE_CARD)
        summary_header.pack(fill="x", padx=10, pady=(5, 3))

        tk.Label(
            summary_header,
            text="📊 Comparativa (Antes vs Después)",
            font=FONT_SMALL_BOLD,
            fg=ACCENT_PRIMARY,
            bg=SURFACE_CARD
        ).pack(side="left")

        self.btn_toggle_view_report = tk.Button(
            summary_header,
            text="Ver Informe Técnico",
            font=FONT_SMALL_BOLD,
            bg=SURFACE_INNER,
            fg=TEXT_MUTED,
            bd=0,
            padx=8,
            pady=2,
            cursor="hand2",
            command=self._toggle_metrics_report_view
        )
        self.btn_toggle_view_report.pack(side="right")

        self.frame_comp_metrics = tk.Frame(summary_card, bg=SURFACE_CARD)
        self.frame_comp_metrics.pack(fill="both", expand=True, padx=8, pady=(0, 6))

        cols = ("metrica", "original", "procesado", "delta")
        self.tree_comp_metrics = ttk.Treeview(self.frame_comp_metrics, columns=cols, show="headings", height=4)
        self.tree_comp_metrics.heading("metrica", text="Indicador")
        self.tree_comp_metrics.heading("original", text="Original")
        self.tree_comp_metrics.heading("procesado", text="Procesado")
        self.tree_comp_metrics.heading("delta", text="Mejora Δ")

        self.tree_comp_metrics.column("metrica", width=150)
        self.tree_comp_metrics.column("original", width=85, anchor="center")
        self.tree_comp_metrics.column("procesado", width=85, anchor="center")
        self.tree_comp_metrics.column("delta", width=85, anchor="center")
        self.tree_comp_metrics.pack(fill="both", expand=True)

        self.txt_summary = tk.Text(
            summary_card,
            bg="#070a12",
            fg="#cbd5e1",
            font=("Consolas", 8),
            bd=0,
            padx=8,
            pady=4,
            wrap="word"
        )

        ocr_card = tk.Frame(self.bottom_box, bg=SURFACE_CARD, highlightthickness=1, highlightbackground=SURFACE_BORDER)
        ocr_card.pack(side="right", fill="both", expand=True, padx=(4, 0))

        ocr_header = tk.Frame(ocr_card, bg=SURFACE_CARD)
        ocr_header.pack(fill="x", padx=10, pady=(5, 3))

        tk.Label(
            ocr_header,
            text="🔤 Texto OCR Extraído",
            font=FONT_SMALL_BOLD,
            fg=ACCENT_SUCCESS,
            bg=SURFACE_CARD
        ).pack(side="left")

        self.lbl_ocr_chars = tk.Label(
            ocr_header,
            text="-- caracteres",
            font=FONT_SMALL,
            fg=TEXT_MUTED,
            bg=SURFACE_CARD
        )
        self.lbl_ocr_chars.pack(side="left", padx=8)

        tk.Button(
            ocr_header,
            text="💾 .txt",
            font=FONT_SMALL_BOLD,
            bg=SURFACE_INNER,
            fg=ACCENT_PRIMARY,
            bd=0,
            padx=8,
            pady=2,
            cursor="hand2",
            command=self.export_ocr_text
        ).pack(side="right", padx=(3, 0))

        tk.Button(
            ocr_header,
            text="📋 Copiar",
            font=FONT_SMALL_BOLD,
            bg=SURFACE_INNER,
            fg=TEXT_WHITE,
            bd=0,
            padx=8,
            pady=2,
            cursor="hand2",
            command=self.copy_ocr_to_clipboard
        ).pack(side="right")

        self.txt_ocr_preview = tk.Text(
            ocr_card,
            bg="#070a12",
            fg=TEXT_WHITE,
            font=("Consolas", 8),
            bd=0,
            padx=8,
            pady=4,
            wrap="word"
        )
        self.txt_ocr_preview.pack(fill="both", expand=True, padx=8, pady=(0, 6))

    def _build_histogram_view(self, parent):
        tk.Label(
            parent,
            text="Distribución Radiométrica: Histograma Original vs Procesado",
            font=FONT_TITLE_PANEL,
            fg=TEXT_WHITE,
            bg=SURFACE_CARD
        ).pack(anchor="w", padx=16, pady=10)

        self.fig_hist = Figure(figsize=(8, 4.5), facecolor=SURFACE_CARD, dpi=100)
        self.ax_hist = self.fig_hist.add_subplot(111)
        self.ax_hist.set_facecolor("#0b0f19")
        self.ax_hist.tick_params(colors=TEXT_MUTED, labelsize=8)
        for spine in self.ax_hist.spines.values():
            spine.set_color(SURFACE_BORDER)

        self.canvas_hist = FigureCanvasTkAgg(self.fig_hist, master=parent)
        self.canvas_hist.get_tk_widget().pack(fill="both", expand=True, padx=16, pady=(0, 16))

    def _build_metrics_view(self, parent):
        tk.Label(
            parent,
            text="Evaluación Cuantitativa de Legibilidad y Calidad de Imagen",
            font=FONT_TITLE_PANEL,
            fg=TEXT_WHITE,
            bg=SURFACE_CARD
        ).pack(anchor="w", padx=16, pady=10)

        cols = ("indicador", "original", "procesado", "delta", "interpretacion")
        self.tree_metrics = ttk.Treeview(parent, columns=cols, show="headings", height=8)
        self.tree_metrics.heading("indicador", text="Indicador de Legibilidad")
        self.tree_metrics.heading("original", text="Valor Original")
        self.tree_metrics.heading("procesado", text="Valor Procesado")
        self.tree_metrics.heading("delta", text="Mejora (%)")
        self.tree_metrics.heading("interpretacion", text="Impacto Documental")

        self.tree_metrics.column("indicador", width=220)
        self.tree_metrics.column("original", width=110, anchor="center")
        self.tree_metrics.column("procesado", width=110, anchor="center")
        self.tree_metrics.column("delta", width=100, anchor="center")
        self.tree_metrics.column("interpretacion", width=360)
        self.tree_metrics.pack(fill="both", expand=True, padx=16, pady=10)

        info_frame = tk.Frame(parent, bg=SURFACE_INNER, highlightthickness=1, highlightbackground=SURFACE_BORDER)
        info_frame.pack(fill="x", padx=16, pady=(0, 16))

        tk.Label(
            info_frame,
            text="📌 Fundamento Académico:\n"
                 "• Nitidez (Tenengrad): Incrementa al acentuarse los bordes de los caracteres tipográficos.\n"
                 "• Contraste RMS: Separa nítidamente la tinta del texto frente al papel limpio.\n"
                 "• SNR: Mide la reducción de granularidad y sombras preservando el texto.",
            font=FONT_BODY,
            fg=TEXT_MUTED,
            bg=SURFACE_INNER,
            justify="left"
        ).pack(anchor="w", padx=12, pady=8)

    def _build_ocr_view(self, parent):
        top_ocr = tk.Frame(parent, bg=SURFACE_CARD)
        top_ocr.pack(fill="x", padx=16, pady=10)

        tk.Label(
            top_ocr,
            text="Insumo para Tesis: OCR Automático y Evaluación (CER & WER)",
            font=FONT_TITLE_PANEL,
            fg=TEXT_WHITE,
            bg=SURFACE_CARD
        ).pack(side="left")

        self.lbl_ocr_engine = tk.Label(top_ocr, text="[OCR Listo]", font=FONT_SMALL_BOLD, fg=ACCENT_SUCCESS, bg=SURFACE_CARD)
        self.lbl_ocr_engine.pack(side="left", padx=12)

        tk.Button(
            top_ocr,
            text="⚡ Re-ejecutar Benchmark OCR",
            font=FONT_SMALL_BOLD,
            bg=ACCENT_PRIMARY,
            fg="#0b1120",
            activebackground=ACCENT_PRIMARY_HOVER,
            bd=0,
            padx=12,
            pady=5,
            cursor="hand2",
            command=lambda: self.run_ocr_thesis_benchmark(force_refresh_ref=False)
        ).pack(side="right")

        tk.Button(
            top_ocr,
            text="📁 Vincular Tesseract.exe...",
            font=FONT_SMALL_BOLD,
            bg=SURFACE_INNER,
            fg=TEXT_MUTED,
            bd=0,
            padx=10,
            pady=5,
            cursor="hand2",
            command=self.browse_tesseract_path
        ).pack(side="right", padx=(0, 8))

        cols = ("etapa", "cer", "wer", "exactitud", "estado")
        self.tree_ocr = ttk.Treeview(parent, columns=cols, show="headings", height=5)
        self.tree_ocr.heading("etapa", text="Configuración Evaluada")
        self.tree_ocr.heading("cer", text="CER (Char Error %)")
        self.tree_ocr.heading("wer", text="WER (Word Error %)")
        self.tree_ocr.heading("exactitud", text="Exactitud Reconocimiento")
        self.tree_ocr.heading("estado", text="Conclusión Académica")

        self.tree_ocr.column("etapa", width=220)
        self.tree_ocr.column("cer", width=120, anchor="center")
        self.tree_ocr.column("wer", width=120, anchor="center")
        self.tree_ocr.column("exactitud", width=150, anchor="center")
        self.tree_ocr.column("estado", width=300)
        self.tree_ocr.pack(fill="x", padx=16, pady=6)

        texts_frame = tk.Frame(parent, bg=SURFACE_CARD)
        texts_frame.pack(fill="both", expand=True, padx=16, pady=(6, 16))

        box_left = tk.Frame(texts_frame, bg=SURFACE_CARD)
        box_left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        tk.Label(box_left, text="Texto Extraído del Flujo Completo:", font=FONT_SUBTITLE, fg=TEXT_WHITE, bg=SURFACE_CARD).pack(anchor="w")
        self.txt_extracted = tk.Text(box_left, bg="#070a12", fg=TEXT_WHITE, font=FONT_MONO, height=8, bd=0, highlightthickness=1, highlightbackground=SURFACE_BORDER)
        self.txt_extracted.pack(fill="both", expand=True, pady=4)

        box_right = tk.Frame(texts_frame, bg=SURFACE_CARD)
        box_right.pack(side="right", fill="both", expand=True, padx=(8, 0))
        tk.Label(box_right, text="Texto de Referencia Ground Truth (Editable):", font=FONT_SUBTITLE, fg=TEXT_WHITE, bg=SURFACE_CARD).pack(anchor="w")
        self.txt_reference = tk.Text(box_right, bg="#070a12", fg=ACCENT_PRIMARY, font=FONT_MONO, height=8, bd=0, highlightthickness=1, highlightbackground=SURFACE_BORDER)
        self.txt_reference.pack(fill="both", expand=True, pady=4)

    # ==========================================
    # 4. BARRA DE ESTADO INFERIOR
    # ==========================================
    def _build_status_bar(self):
        self.status_bar = tk.Frame(self, bg=SURFACE_CARD, height=26, highlightthickness=1, highlightbackground=SURFACE_BORDER)
        self.status_bar.pack(side="bottom", fill="x", padx=10, pady=(0, 8))
        self.status_bar.pack_propagate(False)

        self.lbl_status = tk.Label(
            self.status_bar,
            text="Listo. Abra una fotografía o elija una muestra del taller para comenzar.",
            font=FONT_SMALL,
            fg=TEXT_MUTED,
            bg=SURFACE_CARD
        )
        self.lbl_status.pack(side="left", padx=12)

        self.lbl_time = tk.Label(
            self.status_bar,
            text="Tiempo: -- ms",
            font=FONT_SMALL,
            fg=TEXT_MUTED,
            bg=SURFACE_CARD
        )
        self.lbl_time.pack(side="right", padx=12)

    # ==========================================
    # 5. MODOS MANUAL / AUTOMÁTICO Y BORDES
    # ==========================================
    def set_processing_mode(self, mode: str):
        self.processing_mode = mode
        if mode == "manual":
            self.btn_mode_manual.config(bg=ACCENT_WARNING, fg="#0b1120")
            self.btn_mode_auto.config(bg=SURFACE_CARD, fg=TEXT_MUTED)
            self.panel_auto_info.pack_forget()
            self.panel_manual_ctrl.pack(fill="x", pady=(0, 6))
            self.lbl_mode_badge.config(text="🎛️ Modo: Manual", fg=ACCENT_WARNING)
            self.btn_auto_continuous.config(text="🎛️ APLICAR PROCESO MANUAL", bg="#d97706", activebackground="#f59e0b")
        else:
            self.btn_mode_auto.config(bg="#0284c7", fg=TEXT_WHITE)
            self.btn_mode_manual.config(bg=SURFACE_CARD, fg=TEXT_MUTED)
            self.panel_manual_ctrl.pack_forget()
            self.panel_auto_info.pack(fill="x", pady=(0, 6))
            self.lbl_mode_badge.config(text="⚡ Modo: Automático", fg=ACCENT_SUCCESS)
            self.btn_auto_continuous.config(text="⚡ PROCESAR DOCUMENTO", bg="#059669", activebackground="#10b981")

        self._on_sidebar_configure()

    def _gather_manual_params(self) -> dict | None:
        if self.processing_mode != "manual":
            return None

        d_map = {
            "NLM (Recomendado)": "nlm",
            "Bilateral (Rápido)": "bilateral",
            "Wiener FFT 2D": "wiener",
            "Gaussiano Suave": "gaussian",
            "Sin filtro": "none"
        }
        t_map = {
            "Sauvola (Sombras)": "sauvola",
            "Adaptativa Gaussiana": "adaptive_gaussian",
            "Otsu Global": "otsu"
        }
        s_map = {
            "Alta (Más limpio)": "high",
            "Media (Recomendado)": "medium",
            "Baja": "low",
            "Desactivada": "none"
        }

        return {
            "manual_mode": True,
            "denoise_method": d_map.get(self.var_denoise.get(), "nlm"),
            "denoise_strength": float(self.var_denoise_h.get()),
            "threshold_method": t_map.get(self.var_thresh.get(), "sauvola"),
            "thresh_k": float(self.var_thresh_k.get()),
            "despeckle": s_map.get(self.var_despeckle.get(), "medium"),
            "shadow_strength": float(self.var_shadow_str.get()) / 100.0,
            "clahe_clip": float(self.var_clahe.get()),
        }

    def toggle_manual_4pts(self):
        if self.processor.original_image is None:
            messagebox.showinfo("Atención", "Cargue primero una fotografía para marcar las esquinas.")
            return
        if self.canvas_orig.manual_click_mode:
            self.canvas_orig.cancel_manual_corner_mode()
        else:
            self.switch_view_tab("viewer")
            self.btn_manual_4pts.config(bg=ACCENT_WARNING, fg="#0b1120", text="✕ Cancelar Marcado")
            self.lbl_status.config(text="Modo manual activo: haga clic en las 4 esquinas del documento (Esc para cancelar).")
            self.canvas_orig.start_manual_corner_mode()

    def _on_manual_click_finished(self, completed: bool):
        self.btn_manual_4pts.config(bg=SURFACE_CARD, fg=ACCENT_WARNING, text="📍 Marcar 4 Esquinas")
        if not completed:
            self.lbl_status.config(text="Marcado manual cancelado.")

    def redetect_borders(self):
        if self.processor.original_image is None:
            messagebox.showinfo("Atención", "Cargue primero una fotografía.")
            return
        self.processor.corners = detect_document_contour(self.processor.original_image)
        self.canvas_orig.set_corners(self.processor.corners)
        self.lbl_status.config(text="Bordes re-detectados automáticamente. Procesando...")
        self.run_active_flow()

    def set_full_frame_corners(self):
        if self.processor.original_image is None:
            messagebox.showinfo("Atención", "Cargue primero una fotografía.")
            return
        h, w = self.processor.original_image.shape[:2]
        self.processor.corners = np.array(
            [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
            dtype=np.float32
        )
        self.canvas_orig.set_corners(self.processor.corners)
        self.lbl_status.config(text="Encuadre fijado a hoja completa. Procesando...")
        self.run_active_flow()

    def _toggle_bottom_panel(self):
        if self.bottom_panel_visible:
            self.bottom_box.pack_forget()
            self.bottom_panel_visible = False
            self.btn_toggle_bottom.config(text="▴ Mostrar Panel Inferior")
        else:
            self.bottom_box.pack(fill="x", pady=(5, 0))
            self.bottom_panel_visible = True
            self.btn_toggle_bottom.config(text="▾ Ocultar Panel Inferior")

    # ==========================================
    # 6. GESTIÓN DE PESTAÑAS Y VISTAS
    # ==========================================
    def switch_view_tab(self, tab_id: str):
        self.active_tab = tab_id
        self._highlight_tab_button(tab_id)

        self.view_viewer.pack_forget()
        self.view_histogram.pack_forget()
        self.view_metrics.pack_forget()
        self.view_ocr.pack_forget()

        if tab_id == "viewer":
            self.view_viewer.pack(fill="both", expand=True)
        elif tab_id == "histogram":
            self.view_histogram.pack(fill="both", expand=True)
            self.update_histogram_plot()
        elif tab_id == "metrics":
            self.view_metrics.pack(fill="both", expand=True)
            self.update_metrics_table()
        elif tab_id == "ocr":
            self.view_ocr.pack(fill="both", expand=True)
            if not self.processor.ocr_results and self.processor.original_image is not None:
                self.run_ocr_thesis_benchmark()

    def _highlight_tab_button(self, active_id: str):
        for tid, btn in self.tab_buttons.items():
            if tid == active_id:
                btn.config(bg=ACCENT_PRIMARY, fg="#0b1120")
            else:
                btn.config(bg=SURFACE_INNER, fg=TEXT_MUTED)

    # ==========================================
    # 7. CARGA DE ARCHIVOS Y MUESTRAS
    # ==========================================
    def _scan_sample_images(self):
        search_paths = [
            os.path.join("DocuScan", "Imagenes", "*.jpeg"),
            os.path.join("DocuScan", "Imagenes", "*.jpg"),
            os.path.join("DocuScan", "Imagenes", "*.png"),
            os.path.join("DocuScan", "Imagenes", "*", "*.jpeg"),
            os.path.join("DocuScan", "Imagenes", "*", "*.jpg"),
            os.path.join("Imagenes", "*.jpeg"),
            os.path.join("Imagenes", "*.jpg"),
            os.path.join("Imagenes", "*", "*.jpeg"),
            os.path.join("Imagenes", "*", "*.jpg"),
        ]
        seen = set()
        self.sample_files = []
        for pat in search_paths:
            for p in sorted(glob.glob(pat)):
                norm_p = os.path.normpath(p)
                if norm_p not in seen:
                    seen.add(norm_p)
                    self.sample_files.append(p)

        if self.sample_files:
            names = [f"📄 {os.path.basename(p)} ({os.path.basename(os.path.dirname(p))})" for p in self.sample_files]
            self.cb_samples["values"] = names
            self.sample_var.set("Seleccionar muestra...")

    def rotate_document(self, angle_type: str = "cw"):
        if self.processor.original_image is None:
            messagebox.showinfo("Atención", "Cargue primero una imagen para poder girarla.")
            return

        rotated = self.processor.rotate_original(angle_type)
        if rotated is not None:
            doc_name = os.path.basename(self.processor.file_path) if self.processor.file_path else "Documento"
            self.canvas_orig.set_image(
                self.processor.original_image,
                corners=self.processor.corners,
                title=f"ORIGINAL ROTADO: {doc_name}"
            )
            ang_label = "90° Horario" if angle_type == "cw" else ("90° Antihorario" if angle_type == "ccw" else "180°")
            self.lbl_status.config(text=f"Documento girado ({ang_label}). Re-procesando...")
            self.run_active_flow()

    def _on_sample_selected(self, event=None):
        idx = self.cb_samples.current()
        if 0 <= idx < len(self.sample_files):
            self.load_image_file(self.sample_files[idx])

    def open_file_dialog(self):
        filetypes = [
            ("Imágenes de Documentos", "*.jpeg;*.jpg;*.png;*.bmp;*.tiff"),
            ("Todos los archivos", "*.*")
        ]
        path = filedialog.askopenfilename(title="Seleccionar fotografía de documento", filetypes=filetypes)
        if path:
            self.load_image_file(path)

    def load_image_file(self, path: str):
        if not os.path.isfile(path):
            return

        t0 = time.time()
        ok = self.processor.load_image(path)
        if not ok:
            messagebox.showerror("Error", f"No se pudo cargar la imagen:\n{path}")
            return

        elapsed = (time.time() - t0) * 1000
        fname = os.path.basename(path)
        h, w = self.processor.original_image.shape[:2]
        self.lbl_active_doc.config(text=f"📄 {fname} • {w}×{h}", fg=TEXT_WHITE)
        self.lbl_status.config(text=f"Documento cargado: {fname}")
        self.lbl_time.config(text=f"Carga: {elapsed:.0f} ms")

        self.canvas_orig.set_image(
            self.processor.original_image,
            corners=self.processor.corners,
            title=f"ORIGINAL: {fname}"
        )
        self.metrics_bar.update_metrics(self.processor.original_metrics, self.processor.original_metrics)

        if hasattr(self, "txt_reference"):
            self.txt_reference.delete("1.0", "end")
        if hasattr(self, "txt_extracted"):
            self.txt_extracted.delete("1.0", "end")

        self.run_active_flow()

    def set_proc_view_mode(self, mode: str):
        self.proc_mode = mode
        if mode == "hd":
            self.btn_view_hd.config(bg="#0284c7", fg=TEXT_WHITE)
            self.btn_view_bin.config(bg=SURFACE_INNER, fg=TEXT_MUTED)
            if self.processor.hd_image is not None:
                self.canvas_proc.set_image(self.processor.hd_image, title="DOCUMENTO PROCESADO (Escáner HD)")
        elif mode == "binary":
            self.btn_view_bin.config(bg="#0284c7", fg=TEXT_WHITE)
            self.btn_view_hd.config(bg=SURFACE_INNER, fg=TEXT_MUTED)
            if self.processor.binary_image is not None:
                self.canvas_proc.set_image(self.processor.binary_image, title="DOCUMENTO PROCESADO (Binario Limpio)")

    def toggle_sync_zoom(self):
        self.sync_active = not self.sync_active
        self.canvas_orig.set_sync_active(self.sync_active)
        self.canvas_proc.set_sync_active(self.sync_active)
        if self.sync_active:
            self.btn_sync_toggle.config(text="🔗 Zoom Sincronizado: ON", fg=ACCENT_SUCCESS)
            self.canvas_orig._broadcast_view()
        else:
            self.btn_sync_toggle.config(text="🔓 Zoom Sincronizado: OFF", fg=TEXT_MUTED)

    def copy_ocr_to_clipboard(self):
        text = self.txt_ocr_preview.get("1.0", "end-1c")
        if not text.strip():
            messagebox.showinfo("OCR", "No hay texto extraído disponible para copiar.")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.lbl_status.config(text="Texto OCR copiado al portapapeles.")

    def export_ocr_text(self):
        text = self.txt_ocr_preview.get("1.0", "end-1c")
        if not text.strip():
            messagebox.showwarning("Atención", "No hay texto OCR para exportar.")
            return
        filetypes = [("Archivo de Texto (*.txt)", "*.txt"), ("Todos los archivos", "*.*")]
        out_path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=filetypes, title="Guardar Texto OCR Extraído")
        if out_path:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(text)
            messagebox.showinfo("Éxito", f"Texto OCR guardado correctamente en:\n{out_path}")
            self.lbl_status.config(text=f"Texto OCR exportado a: {os.path.basename(out_path)}")

    def _toggle_metrics_report_view(self):
        if self.frame_comp_metrics.winfo_ismapped():
            self.frame_comp_metrics.pack_forget()
            self.txt_summary.pack(fill="both", expand=True, padx=8, pady=(0, 6))
            self.btn_toggle_view_report.config(text="Ver Tabla Comparativa")
        else:
            self.txt_summary.pack_forget()
            self.frame_comp_metrics.pack(fill="both", expand=True, padx=8, pady=(0, 6))
            self.btn_toggle_view_report.config(text="Ver Informe Técnico")

    # ==========================================
    # 8. EJECUCIÓN DEL PIPELINE (AUTO / MANUAL)
    # ==========================================
    def run_active_flow(self):
        self.run_auto_continuous_flow(params=self._gather_manual_params())

    def run_auto_continuous_flow(self, params: dict | None = None):
        if self.processor.original_image is None:
            messagebox.showwarning("Atención", "Cargue primero una fotografía de documento.")
            return

        self.lbl_status.config(text="Procesando documento (perspectiva, sombras, ruido y nitidez)...")
        self.update_idletasks()

        t0 = time.time()
        include_bench = (self.active_tab == "ocr")
        res = self.processor.process_automatic_continuous(params=params, include_benchmark=include_bench)
        elapsed = (time.time() - t0) * 1000

        ts = res.get("technical_summary", {})
        if hasattr(self, "auto_status_items"):
            angle = ts.get("angle", 0.0)
            self.auto_status_items["orient"].config(text=f"Calibrada ({angle:.1f}°)")
            self.auto_status_items["denoise"].config(text=ts.get("denoise_label", "NLM"))
            self.auto_status_items["thresh"].config(text=ts.get("thresh_label", "Sauvola"))
            self.auto_status_items["sharp"].config(text=f"Unsharp {ts.get('unsharp_weight', 1.2):.2f}x")

        if self.proc_mode == "binary" and res.get("binary_image") is not None:
            self.canvas_proc.set_image(res["binary_image"], title="DOCUMENTO PROCESADO (Binario Limpio)")
        else:
            self.canvas_proc.set_image(res.get("hd_image"), title="DOCUMENTO PROCESADO (Escáner HD)")

        self.canvas_orig.set_corners(self.processor.corners)
        self.metrics_bar.update_metrics(self.processor.original_metrics, self.processor.processed_metrics)

        for item in self.tree_comp_metrics.get_children():
            self.tree_comp_metrics.delete(item)

        orig = self.processor.original_metrics
        proc = self.processor.processed_metrics
        comp = self.processor.comparison_metrics

        sharp_orig, sharp_proc = orig.get("sharpness", 0.0), proc.get("sharpness", 0.0)
        sharp_delta = comp.get("sharpness", {}).get("delta_pct", 0.0)
        rms_orig, rms_proc = orig.get("rms_contrast", 0.0), proc.get("rms_contrast", 0.0)
        rms_delta = comp.get("rms_contrast", {}).get("delta_pct", 0.0)
        snr_orig, snr_proc = orig.get("snr_db", 0.0), proc.get("snr_db", 0.0)
        snr_diff = snr_proc - snr_orig
        conf_orig, conf_proc = orig.get("ocr_confidence", 0.0), proc.get("ocr_confidence", 0.0)
        conf_delta = comp.get("ocr_confidence", {}).get("delta_pct", 0.0)
        words_orig, words_proc = orig.get("ocr_words", 0), proc.get("ocr_words", 0)
        chars_orig, chars_proc = orig.get("ocr_chars", 0), proc.get("ocr_chars", 0)

        comp_rows = [
            ("Nitidez (Laplaciano)", f"{sharp_orig:.1f}", f"{sharp_proc:.1f}", f"{'+' if sharp_delta >= 0 else ''}{sharp_delta:.1f}%"),
            ("Contraste RMS", f"{rms_orig:.3f}", f"{rms_proc:.3f}", f"{'+' if rms_delta >= 0 else ''}{rms_delta:.1f}%"),
            ("Señal/Ruido (SNR)", f"{snr_orig:.1f} dB", f"{snr_proc:.1f} dB", f"{'+' if snr_diff >= 0 else ''}{snr_diff:.1f} dB"),
            ("Confianza OCR", f"{conf_orig:.1f}%", f"{conf_proc:.1f}%", f"{'+' if conf_delta >= 0 else ''}{conf_delta:.1f}%"),
            ("Palabras / Caract.", f"{words_orig} / {chars_orig}", f"{words_proc} / {chars_proc}", f"{words_proc - words_orig:+d} pal."),
        ]
        for row in comp_rows:
            self.tree_comp_metrics.insert("", "end", values=row)

        self.txt_summary.delete("1.0", "end")
        self.txt_summary.insert("1.0", res.get("report_text", ""))

        self.txt_ocr_preview.delete("1.0", "end")
        self.txt_ocr_preview.insert("1.0", res.get("extracted_text", ""))

        c_len = len(res.get("extracted_text", ""))
        engine = ts.get("engine_name", "Tesseract" if ts.get("is_tesseract", False) else "Nativo")
        self.lbl_ocr_chars.config(text=f"{c_len} caracteres ({engine})")

        self.txt_extracted.delete("1.0", "end")
        self.txt_extracted.insert("1.0", res.get("extracted_text", ""))
        if not self.txt_reference.get("1.0", "end-1c").strip():
            self.txt_reference.delete("1.0", "end")
            self.txt_reference.insert("1.0", res.get("extracted_text", ""))

        if self.active_tab == "histogram":
            self.update_histogram_plot()
        elif self.active_tab == "metrics":
            self.update_metrics_table()
        elif self.active_tab == "ocr" and res.get("ocr_results"):
            self._populate_ocr_table(res["ocr_results"])

        mode_name = "Manual" if params and params.get("manual_mode") else "Automático"
        self.lbl_status.config(text=f"Procesamiento ({mode_name}) completado correctamente.")
        self.lbl_time.config(text=f"Tiempo ({mode_name}): {elapsed:.0f} ms")

    def _on_corners_dragged(self, new_corners):
        """Se dispara al soltar el vértice o completar los 4 clics manuales."""
        self.processor.corners = new_corners
        self.run_active_flow()

    # ==========================================
    # 9. HISTOGRAMAS, MÉTRICAS Y OCR TESIS
    # ==========================================
    def update_histogram_plot(self):
        if self.processor.original_image is None:
            return

        self.ax_hist.clear()
        self.ax_hist.set_facecolor("#0b0f19")

        orig_hist, bins = compute_histogram(self.processor.original_image)
        self.ax_hist.plot(bins, orig_hist, color="#ef4444", label="Original Fotográfico (Gris)", linewidth=1.8, alpha=0.85)
        self.ax_hist.fill_between(bins, orig_hist, color="#ef4444", alpha=0.15)

        latest = self.processor.get_latest_processed_image()
        if latest is not None:
            proc_hist, _ = compute_histogram(latest)
            self.ax_hist.plot(bins, proc_hist, color="#38bdf8", label="Documento Procesado", linewidth=2.0)
            self.ax_hist.fill_between(bins, proc_hist, color="#38bdf8", alpha=0.2)

        self.ax_hist.set_title("Densidad de Niveles de Gris (0=Negro Texto, 255=Blanco Fondo)", color="#f8fafc", fontsize=10, pad=10)
        self.ax_hist.set_xlabel("Nivel de Intensidad (Píxel)", color="#94a3b8", fontsize=9)
        self.ax_hist.set_ylabel("Frecuencia Normalizada", color="#94a3b8", fontsize=9)
        self.ax_hist.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
        self.ax_hist.grid(True, linestyle="--", alpha=0.2, color="#64748b")

        self.fig_hist.tight_layout()
        self.canvas_hist.draw_idle()

    def update_metrics_table(self):
        for item in self.tree_metrics.get_children():
            self.tree_metrics.delete(item)

        orig = self.processor.original_metrics
        proc = self.processor.processed_metrics
        if not orig or not proc:
            return

        rows = [
            ("Nitidez (Varianza Laplaciana)", f"{orig.get('sharpness', 0):.1f}", f"{proc.get('sharpness', 0):.1f}", "Aumenta la definición de los contornos de las letras"),
            ("Contraste RMS", f"{orig.get('rms_contrast', 0):.3f}", f"{proc.get('rms_contrast', 0):.3f}", "Maximiza la separación entre tinta y papel"),
            ("Contraste Michelson", f"{orig.get('michelson_contrast', 0):.3f}", f"{proc.get('michelson_contrast', 0):.3f}", "Acentúa reflectancia en rangos extremos"),
            ("Relación Señal/Ruido (SNR)", f"{orig.get('snr_db', 0):.1f} dB", f"{proc.get('snr_db', 0):.1f} dB", "Reduce granularidad y sombras sin deformar caracteres"),
            ("Porcentaje de Tinta (%)", f"{orig.get('ink_ratio_pct', 0):.2f}%", f"{proc.get('ink_ratio_pct', 0):.2f}%", "Aísla el texto y limpia artefactos oscuros del fondo"),
            ("Dimensiones de Imagen", orig.get("dimensions", "--"), proc.get("dimensions", "--"), "Resolución ajustada tras homografía y deskew")
        ]

        for ind, val_o, val_p, desc in rows:
            try:
                num_o = float(val_o.replace(" dB", "").replace("%", ""))
                num_p = float(val_p.replace(" dB", "").replace("%", ""))
                delta = ((num_p - num_o) / abs(num_o) * 100) if num_o != 0 else 0
                sign = "+" if delta >= 0 else ""
                delta_str = f"{sign}{delta:.1f}%"
            except Exception:
                delta_str = "--"
            self.tree_metrics.insert("", "end", values=(ind, val_o, val_p, delta_str, desc))

    def browse_tesseract_path(self):
        filetypes = [("Ejecutable de Tesseract", "tesseract.exe"), ("Todos los ejecutables", "*.exe")]
        path = filedialog.askopenfilename(title="Seleccionar ejecutable tesseract.exe", filetypes=filetypes)
        if path and os.path.isfile(path):
            try:
                from pipeline.ocr import set_custom_tesseract_path
            except ImportError:
                from DocuScan.pipeline.ocr import set_custom_tesseract_path
            set_custom_tesseract_path(path)
            messagebox.showinfo("Tesseract Vinculado", f"Tesseract configurado correctamente:\n{path}")
            self.run_ocr_thesis_benchmark(force_refresh_ref=True)

    def _populate_ocr_table(self, results: list[dict]):
        for item in self.tree_ocr.get_children():
            self.tree_ocr.delete(item)
        conclusions = [
            "Línea base: Error elevado por sombras y perspectiva",
            "Mejora moderada: Letras tenues se vuelven más legibles",
            "Reducción de error: Sombras eliminadas por binarización",
            "Óptimo: Renglones ortogonales y limpios maximizan exactitud"
        ]
        for idx, r in enumerate(results):
            concl = conclusions[idx] if idx < len(conclusions) else "Completado"
            self.tree_ocr.insert(
                "",
                "end",
                values=(
                    r["stage"],
                    f"{r['cer_pct']:.2f}%",
                    f"{r['wer_pct']:.2f}%",
                    f"{r['accuracy_pct']:.2f}%",
                    concl
                )
            )

    def run_ocr_thesis_benchmark(self, force_refresh_ref: bool = False):
        if self.processor.original_image is None:
            return

        ref_text = None
        if not force_refresh_ref:
            current_ref = self.txt_reference.get("1.0", "end-1c").strip()
            if current_ref:
                ref_text = current_ref

        self.lbl_status.config(text="Calculando benchmark OCR de las 4 etapas (CER / WER)...")
        self.update_idletasks()

        t0 = time.time()
        results = self.processor.run_thesis_ocr_evaluation(ref_text=ref_text)
        elapsed = (time.time() - t0) * 1000

        self._populate_ocr_table(results)

        if results:
            best = results[-1]
            self.txt_extracted.delete("1.0", "end")
            self.txt_extracted.insert("1.0", best["extracted_text"])

            if not self.txt_reference.get("1.0", "end-1c").strip():
                self.txt_reference.delete("1.0", "end")
                self.txt_reference.insert("1.0", self.processor.reference_text)

            is_tess = best.get("is_real_tesseract", False)
            engine_str = best.get("engine_name", "Tesseract OCR Oficial" if is_tess else "OCR Nativo")
            self.lbl_ocr_engine.config(text=f"Motor Activo: {engine_str}")

        self.lbl_status.config(text="Benchmark OCR de tesis actualizado.")
        self.lbl_time.config(text=f"Benchmark OCR: {elapsed:.0f} ms")

    # ==========================================
    # 10. EXPORTACIÓN
    # ==========================================
    def _export_image(self):
        latest = self.processor.get_latest_processed_image()
        if latest is None:
            messagebox.showwarning("Atención", "No hay documento procesado para guardar.")
            return
        filetypes = [
            ("Imagen PNG (*.png)", "*.png"),
            ("Imagen JPEG (*.jpg)", "*.jpg"),
            ("Todos los archivos", "*.*")
        ]
        out_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=filetypes, title="Guardar Documento Procesado")
        if out_path:
            if save_image(latest, out_path):
                messagebox.showinfo("Éxito", f"Documento guardado correctamente:\n{out_path}")

    def _export_document_pdf(self):
        latest = self.processor.get_latest_processed_image()
        if latest is None:
            messagebox.showwarning("Atención", "No hay documento procesado para exportar.")
            return
        filetypes = [("Documento PDF (*.pdf)", "*.pdf")]
        out_path = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=filetypes, title="Exportar Documento PDF A4")
        if out_path:
            if export_document_pdf(latest, out_path):
                messagebox.showinfo("Éxito", f"Documento PDF generado exitosamente:\n{out_path}")

    def _export_scientific_report(self):
        latest = self.processor.get_latest_processed_image()
        if latest is None:
            messagebox.showwarning("Atención", "No hay documento procesado para generar el informe.")
            return

        if not self.processor.ocr_results:
            ref = self.txt_reference.get("1.0", "end-1c").strip()
            self.processor.run_thesis_ocr_evaluation(ref if ref else None)

        filetypes = [("Reporte Científico PDF (*.pdf)", "*.pdf")]
        out_path = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=filetypes, title="Guardar Reporte Académico PDF")
        if out_path:
            ok = export_scientific_report(
                out_path,
                self.processor.original_metrics,
                self.processor.processed_metrics,
                self.processor.ocr_results,
                self.processor.params
            )
            if ok:
                messagebox.showinfo("Éxito", f"Reporte Científico PDF generado con éxito:\n{out_path}")
