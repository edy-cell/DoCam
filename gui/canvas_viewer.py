"""
DocuScan U - Visor Interactivo de Imágenes sobre Canvas
Soporta Zoom fluido, Paneo, Ajuste a Pantalla, Arrastre Suave de Esquinas con Lupa
y Modo de Marcado Manual de 4 Esquinas por Clics.
"""

import tkinter as tk
from PIL import Image, ImageTk
import numpy as np
import cv2
from .styles import (
    SURFACE_CARD, SURFACE_INNER, SURFACE_BORDER,
    ACCENT_PRIMARY, ACCENT_SUCCESS, ACCENT_WARNING,
    TEXT_WHITE, TEXT_MUTED
)

try:
    from pipeline.perspective import order_points
except ImportError:
    from DocuScan.pipeline.perspective import order_points


class ZoomableImageCanvas(tk.Frame):
    def __init__(
        self,
        parent,
        title="Documento",
        editable_corners=False,
        on_corners_changed=None,
        on_rotate=None,
        on_manual_mode_exit=None,
        **kwargs
    ):
        super().__init__(
            parent,
            bg=SURFACE_CARD,
            bd=0,
            highlightthickness=1,
            highlightbackground=SURFACE_BORDER,
            **kwargs
        )

        self.title_text = title
        self.editable_corners = editable_corners
        self.on_corners_changed = on_corners_changed
        self.on_rotate = on_rotate
        self.on_manual_mode_exit = on_manual_mode_exit

        self.cv_image: np.ndarray | None = None
        self.pil_image: Image.Image | None = None
        self.tk_image: ImageTk.PhotoImage | None = None
        self.loupe_tk: ImageTk.PhotoImage | None = None

        self.zoom_scale = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.drag_start_x = 0
        self.drag_start_y = 0

        # Puntos de perspectiva (esquinas cuadrilátero) en coordenadas originales [4, 2]
        self.corners: np.ndarray | None = None
        self.selected_corner_idx: int | None = None
        self._corners_dirty: bool = False
        self.handle_radius = 9

        # Modo de marcado manual por 4 clics
        self.manual_click_mode: bool = False
        self.manual_points: list[list[float]] = []
        self.mouse_img_pos: tuple[float, float] | None = None

        # Sincronización bidireccional de Zoom / Paneo con canvas par
        self.peer_canvas: 'ZoomableImageCanvas | None' = None
        self.sync_active: bool = True
        self._is_syncing: bool = False

        self._build_header()
        self._build_canvas()

    def _build_header(self):
        self.header_frame = tk.Frame(self, bg=SURFACE_CARD, height=34)
        self.header_frame.pack(side="top", fill="x", padx=8, pady=4)

        self.lbl_title = tk.Label(
            self.header_frame,
            text=self.title_text,
            font=("Segoe UI", 9, "bold"),
            fg=TEXT_WHITE,
            bg=SURFACE_CARD
        )
        self.lbl_title.pack(side="left")

        self.lbl_info = tk.Label(
            self.header_frame,
            text="Sin imagen",
            font=("Segoe UI", 8),
            fg=TEXT_MUTED,
            bg=SURFACE_CARD
        )
        self.lbl_info.pack(side="left", padx=8)

        btn_cfg = dict(
            font=("Segoe UI", 8, "bold"),
            bg=SURFACE_INNER,
            fg=TEXT_WHITE,
            bd=0,
            padx=7,
            pady=2,
            cursor="hand2",
            activebackground="#334155",
            activeforeground=ACCENT_PRIMARY,
        )

        self.btn_reset = tk.Button(
            self.header_frame,
            text="⛶ Ajustar",
            command=self.fit_to_canvas,
            **{**btn_cfg, "fg": ACCENT_PRIMARY}
        )
        self.btn_reset.pack(side="right", padx=2)

        self.btn_zoom_out = tk.Button(
            self.header_frame,
            text="－",
            command=lambda: self.zoom(0.8),
            **btn_cfg
        )
        self.btn_zoom_out.pack(side="right", padx=2)

        self.btn_zoom_in = tk.Button(
            self.header_frame,
            text="＋",
            command=lambda: self.zoom(1.25),
            **btn_cfg
        )
        self.btn_zoom_in.pack(side="right", padx=2)

        if self.on_rotate:
            self.btn_rot_cw = tk.Button(
                self.header_frame,
                text="↻ 90°",
                command=lambda: self.on_rotate("cw"),
                **btn_cfg
            )
            self.btn_rot_cw.pack(side="right", padx=(8, 2))

            self.btn_rot_ccw = tk.Button(
                self.header_frame,
                text="↺ 90°",
                command=lambda: self.on_rotate("ccw"),
                **btn_cfg
            )
            self.btn_rot_ccw.pack(side="right", padx=2)

    def _build_canvas(self):
        self.canvas = tk.Canvas(
            self,
            bg="#070a12",
            bd=0,
            highlightthickness=0,
            cursor="cross"
        )
        self.canvas.pack(fill="both", expand=True)

        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind("<ButtonPress-1>", self._on_button_press)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_button_release)
        self.canvas.bind("<Motion>", self._on_mouse_move)

    def start_manual_corner_mode(self):
        """Activa el modo de selección manual de 4 esquinas mediante clics."""
        if not self.pil_image:
            return
        self.manual_click_mode = True
        self.manual_points = []
        self.mouse_img_pos = None
        self.canvas.config(cursor="tcross")
        self._render()

    def cancel_manual_corner_mode(self):
        """Cancela el modo de marcado manual y restaura los vértices previos."""
        if self.manual_click_mode:
            self.manual_click_mode = False
            self.manual_points = []
            self.mouse_img_pos = None
            self.canvas.config(cursor="cross")
            self._render()
            if self.on_manual_mode_exit:
                self.on_manual_mode_exit(completed=False)

    def set_image(self, cv_img: np.ndarray | None, corners: np.ndarray | None = None, title: str | None = None):
        """Asigna una nueva imagen en formato OpenCV (BGR o Escala de Grises)."""
        if title:
            self.title_text = title
            self.lbl_title.config(text=title)

        self.manual_click_mode = False
        self.manual_points = []

        if cv_img is None:
            self.cv_image = None
            self.pil_image = None
            self.tk_image = None
            self.canvas.delete("all")
            self.lbl_info.config(text="Sin imagen")
            return

        self.cv_image = cv_img.copy()

        if len(cv_img.shape) == 2:
            self.pil_image = Image.fromarray(cv_img)
        elif cv_img.shape[2] == 3:
            rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            self.pil_image = Image.fromarray(rgb)
        elif cv_img.shape[2] == 4:
            rgba = cv2.cvtColor(cv_img, cv2.COLOR_BGRA2RGBA)
            self.pil_image = Image.fromarray(rgba)

        h, w = cv_img.shape[:2]
        self.lbl_info.config(text=f"{w}×{h} px")

        if corners is not None:
            self.corners = corners.copy().astype(np.float32)

        self.fit_to_canvas()

    def set_corners(self, corners: np.ndarray | None):
        """Actualiza los puntos de perspectiva a proyectar sobre la imagen."""
        if corners is not None:
            self.corners = corners.copy().astype(np.float32)
        else:
            self.corners = None
        self._render()

    def set_peer_canvas(self, peer: 'ZoomableImageCanvas'):
        """Asocia un visor par para sincronizar Zoom y Paneo bidireccionalmente."""
        self.peer_canvas = peer

    def set_sync_active(self, active: bool):
        """Activa o desactiva la sincronización con el visor par."""
        self.sync_active = active

    def _broadcast_view(self):
        """Transmite el nivel de zoom y centro de paneo normalizado al visor par."""
        if not self.peer_canvas or not self.sync_active or self._is_syncing:
            return
        if not self.pil_image or not self.peer_canvas.pil_image:
            return

        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        img_w, img_h = self.pil_image.size

        fit_scale = min(canvas_w / img_w, canvas_h / img_h) * 0.94
        rel_zoom = self.zoom_scale / max(1e-6, fit_scale)

        center_img_x = ((canvas_w / 2.0) - self.pan_x) / max(1e-6, self.zoom_scale)
        center_img_y = ((canvas_h / 2.0) - self.pan_y) / max(1e-6, self.zoom_scale)
        norm_x = center_img_x / max(1.0, float(img_w))
        norm_y = center_img_y / max(1.0, float(img_h))

        self.peer_canvas.receive_sync_view(rel_zoom, norm_x, norm_y)

    def receive_sync_view(self, rel_zoom: float, norm_x: float, norm_y: float):
        """Recibe y aplica los valores de zoom y paneo sincronizados."""
        if not self.pil_image:
            return
        self._is_syncing = True
        try:
            canvas_w = max(1, self.canvas.winfo_width())
            canvas_h = max(1, self.canvas.winfo_height())
            img_w, img_h = self.pil_image.size

            peer_fit = min(canvas_w / img_w, canvas_h / img_h) * 0.94
            self.zoom_scale = rel_zoom * peer_fit

            self.pan_x = (canvas_w / 2.0) - (norm_x * img_w * self.zoom_scale)
            self.pan_y = (canvas_h / 2.0) - (norm_y * img_h * self.zoom_scale)
            self._render()
        finally:
            self._is_syncing = False

    def fit_to_canvas(self):
        """Ajusta la imagen para ocupar el canvas disponible manteniendo proporción."""
        if not self.pil_image:
            return

        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()

        if canvas_w <= 1 or canvas_h <= 1:
            self.after(40, self.fit_to_canvas)
            return

        img_w, img_h = self.pil_image.size
        scale_w = canvas_w / img_w
        scale_h = canvas_h / img_h
        self.zoom_scale = min(scale_w, scale_h) * 0.94

        scaled_w = int(img_w * self.zoom_scale)
        scaled_h = int(img_h * self.zoom_scale)
        self.pan_x = (canvas_w - scaled_w) // 2
        self.pan_y = (canvas_h - scaled_h) // 2

        self._render()
        self._broadcast_view()

    def zoom(self, factor: float):
        """Aplica zoom centrado en la vista."""
        if not self.pil_image:
            return

        new_scale = self.zoom_scale * factor
        if new_scale < 0.05 or new_scale > 15.0:
            return

        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        center_x = canvas_w / 2
        center_y = canvas_h / 2

        self.pan_x = center_x - (center_x - self.pan_x) * factor
        self.pan_y = center_y - (center_y - self.pan_y) * factor
        self.zoom_scale = new_scale

        self._render()
        self._broadcast_view()

    def _on_resize(self, event):
        if self.pil_image and self.zoom_scale == 1.0:
            self.fit_to_canvas()
        else:
            self._render()

    def _on_mousewheel(self, event):
        if not self.pil_image:
            return
        factor = 1.15 if event.delta > 0 else 0.85
        self.zoom(factor)

    def _img_to_canvas_coords(self, x: float, y: float) -> tuple[float, float]:
        cx = (x * self.zoom_scale) + self.pan_x
        cy = (y * self.zoom_scale) + self.pan_y
        return cx, cy

    def _canvas_to_img_coords(self, cx: float, cy: float) -> tuple[float, float]:
        ix = (cx - self.pan_x) / self.zoom_scale
        iy = (cy - self.pan_y) / self.zoom_scale
        return ix, iy

    def _on_mouse_move(self, event):
        if self.manual_click_mode and self.pil_image:
            ix, iy = self._canvas_to_img_coords(event.x, event.y)
            w, h = self.pil_image.size
            self.mouse_img_pos = (max(0.0, min(float(w - 1), ix)), max(0.0, min(float(h - 1), iy)))
            self._render()

    def _on_button_press(self, event):
        self.drag_start_x = event.x
        self.drag_start_y = event.y

        # Si estamos en modo de marcado manual de 4 clics
        if self.manual_click_mode and self.pil_image:
            ix, iy = self._canvas_to_img_coords(event.x, event.y)
            w, h = self.pil_image.size
            ix = max(0.0, min(float(w - 1), ix))
            iy = max(0.0, min(float(h - 1), iy))
            self.manual_points.append([ix, iy])

            if len(self.manual_points) >= 4:
                ordered = order_points(np.array(self.manual_points[:4], dtype=np.float32))
                self.corners = ordered
                self.manual_click_mode = False
                self.manual_points = []
                self.mouse_img_pos = None
                self.canvas.config(cursor="cross")
                self._render()
                if self.on_manual_mode_exit:
                    self.on_manual_mode_exit(completed=True)
                if self.on_corners_changed:
                    self.on_corners_changed(self.corners.copy())
            else:
                self._render()
            return

        if self.editable_corners and self.corners is not None and self.pil_image:
            best_idx = None
            best_dist = 1e9
            for idx, pt in enumerate(self.corners):
                cx, cy = self._img_to_canvas_coords(pt[0], pt[1])
                dist = float(np.hypot(event.x - cx, event.y - cy))
                if dist <= (self.handle_radius + 8) and dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx is not None:
                self.selected_corner_idx = best_idx
                self._corners_dirty = False
                self.canvas.config(cursor="fleur")
                self._render()
                return

        self.selected_corner_idx = None
        self.canvas.config(cursor="hand1")

    def _on_mouse_drag(self, event):
        if not self.pil_image or self.manual_click_mode:
            return

        # Arrastre suave de vértice (solo render visual en tiempo real, SIN bloquear el hilo GUI)
        if self.selected_corner_idx is not None and self.corners is not None:
            ix, iy = self._canvas_to_img_coords(event.x, event.y)
            w, h = self.pil_image.size
            ix = max(0.0, min(float(w - 1), ix))
            iy = max(0.0, min(float(h - 1), iy))
            self.corners[self.selected_corner_idx] = [ix, iy]
            self._corners_dirty = True
            self._render()
            return

        dx = event.x - self.drag_start_x
        dy = event.y - self.drag_start_y
        self.pan_x += dx
        self.pan_y += dy
        self.drag_start_x = event.x
        self.drag_start_y = event.y
        self._render()
        self._broadcast_view()

    def _on_button_release(self, event):
        was_corner_drag = (self.selected_corner_idx is not None and self._corners_dirty)
        self.selected_corner_idx = None
        self._corners_dirty = False
        if not self.manual_click_mode:
            self.canvas.config(cursor="cross")
            self._render()

        if was_corner_drag and self.corners is not None:
            self.corners = order_points(self.corners)
            self._render()
            if self.on_corners_changed:
                self.on_corners_changed(self.corners.copy())

    def _draw_loupe(self, img_x: float, img_y: float):
        """Dibuja una lupa de precisión (2.5x) en la esquina superior derecha del canvas."""
        if not self.pil_image:
            return
        cw = self.canvas.winfo_width()
        if cw < 240:
            return

        w, h = self.pil_image.size
        patch_r = max(24, int(min(w, h) * 0.045))
        x0 = int(max(0, img_x - patch_r))
        y0 = int(max(0, img_y - patch_r))
        x1 = int(min(w, img_x + patch_r))
        y1 = int(min(h, img_y + patch_r))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return

        loupe_sz = 128
        crop = self.pil_image.crop((x0, y0, x1, y1)).resize((loupe_sz, loupe_sz), Image.Resampling.NEAREST)
        self.loupe_tk = ImageTk.PhotoImage(crop)

        lx = cw - loupe_sz - 14
        ly = 14
        self.canvas.create_rectangle(lx - 2, ly - 2, lx + loupe_sz + 2, ly + loupe_sz + 2, fill=SURFACE_CARD, outline=ACCENT_WARNING, width=2)
        self.canvas.create_image(lx, ly, anchor="nw", image=self.loupe_tk)

        # Mira en el punto exacto
        rel_x = ((img_x - x0) / max(1, x1 - x0)) * loupe_sz + lx
        rel_y = ((img_y - y0) / max(1, y1 - y0)) * loupe_sz + ly
        self.canvas.create_line(lx, rel_y, lx + loupe_sz, rel_y, fill=ACCENT_WARNING, width=1)
        self.canvas.create_line(rel_x, ly, rel_x, ly + loupe_sz, fill=ACCENT_WARNING, width=1)
        self.canvas.create_oval(rel_x - 4, rel_y - 4, rel_x + 4, rel_y + 4, outline="#ffffff", width=1.5)

    def _render(self):
        """Redibuja la imagen escalada, el polígono de bordes y los controles en el canvas."""
        self.canvas.delete("all")
        if not self.pil_image:
            cw = max(200, self.canvas.winfo_width())
            ch = max(200, self.canvas.winfo_height())
            self.canvas.create_text(
                cw // 2,
                ch // 2,
                text="Ningún documento cargado\nAbra una fotografía o seleccione una muestra",
                fill="#475569",
                font=("Segoe UI", 11),
                justify="center"
            )
            return

        orig_w, orig_h = self.pil_image.size
        scaled_w = max(1, int(orig_w * self.zoom_scale))
        scaled_h = max(1, int(orig_h * self.zoom_scale))

        resized = self.pil_image.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)
        self.tk_image = ImageTk.PhotoImage(resized)

        self.canvas.create_image(
            int(self.pan_x),
            int(self.pan_y),
            anchor="nw",
            image=self.tk_image
        )

        # Modo de marcado manual de 4 esquinas
        if self.manual_click_mode:
            step_names = ["1/4: Sup-Izq", "2/4: Sup-Der", "3/4: Inf-Der", "4/4: Inf-Izq"]
            idx_step = min(len(self.manual_points), 3)
            cw = max(240, self.canvas.winfo_width())
            self.canvas.create_rectangle(10, 10, min(cw - 10, 440), 38, fill="#1e293b", outline=ACCENT_WARNING, width=1.5)
            self.canvas.create_text(
                20, 24,
                text=f"📍 Clic {step_names[idx_step]}  |  (Esc para cancelar)",
                fill=ACCENT_WARNING,
                font=("Segoe UI", 9, "bold"),
                anchor="w"
            )

            c_pts = [self._img_to_canvas_coords(p[0], p[1]) for p in self.manual_points]
            for i in range(len(c_pts) - 1):
                self.canvas.create_line(c_pts[i][0], c_pts[i][1], c_pts[i + 1][0], c_pts[i + 1][1], fill=ACCENT_WARNING, width=2.5)
            if c_pts and self.mouse_img_pos is not None:
                mx, my = self._img_to_canvas_coords(*self.mouse_img_pos)
                self.canvas.create_line(c_pts[-1][0], c_pts[-1][1], mx, my, fill=ACCENT_WARNING, width=2, dash=(4, 4))
            for i, (cx, cy) in enumerate(c_pts):
                r = self.handle_radius
                self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=ACCENT_WARNING, outline="#ffffff", width=2)
                self.canvas.create_text(cx + 12, cy - 10, text=str(i + 1), fill=ACCENT_WARNING, font=("Segoe UI", 9, "bold"), anchor="w")
            if self.mouse_img_pos is not None:
                self._draw_loupe(*self.mouse_img_pos)

        # Mostrar polígono normal de 4 esquinas
        elif self.corners is not None and len(self.corners) == 4:
            canvas_pts = [self._img_to_canvas_coords(pt[0], pt[1]) for pt in self.corners]
            poly_coords = []
            for p in canvas_pts:
                poly_coords.extend([p[0], p[1]])

            self.canvas.create_polygon(
                poly_coords,
                outline=ACCENT_PRIMARY,
                width=2.2,
                fill="",
                dash=(6, 4)
            )

            labels = ["1: SI", "2: SD", "3: ID", "4: II"]
            colors = [ACCENT_PRIMARY, ACCENT_SUCCESS, ACCENT_SUCCESS, ACCENT_PRIMARY]

            for i, (cx, cy) in enumerate(canvas_pts):
                is_sel = (i == self.selected_corner_idx)
                r = self.handle_radius + (2 if is_sel else 0)
                fill_c = ACCENT_WARNING if is_sel else colors[i]
                self.canvas.create_oval(
                    cx - r, cy - r, cx + r, cy + r,
                    fill=fill_c,
                    outline="#ffffff",
                    width=2
                )
                self.canvas.create_text(
                    cx + 12,
                    cy - 10,
                    text=labels[i],
                    fill=ACCENT_WARNING if is_sel else ACCENT_PRIMARY,
                    font=("Segoe UI", 8, "bold"),
                    anchor="w"
                )

            if self.selected_corner_idx is not None:
                pt = self.corners[self.selected_corner_idx]
                self._draw_loupe(float(pt[0]), float(pt[1]))

        zoom_pct = int(self.zoom_scale * 100)
        ch = self.canvas.winfo_height()
        self.canvas.create_text(
            12,
            ch - 12 if ch > 30 else 20,
            text=f"Zoom: {zoom_pct}%",
            fill="#64748b",
            font=("Segoe UI", 8, "bold"),
            anchor="sw"
        )
