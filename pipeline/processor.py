"""
DocuScan U - Orquestador del Pipeline Documental
Gestiona el estado, caché de fases y ejecución secuencial o individual
"""

import cv2
import numpy as np
from .perspective import detect_document_contour, four_point_transform
from .enhancement import to_grayscale, apply_clahe, adjust_contrast_brightness, flatten_illumination, enhance_scan_hd
from .denoise import filter_noise
from .thresholding import apply_thresholding, despeckle_binary
from .deskew import deskew
from .metrics import compute_all_metrics, compute_histogram, compare_metrics
from .ocr import run_ocr, evaluate_thesis_stages, score_upright_orientation, detect_best_orientation_winrt


class DocumentProcessor:
    def __init__(self):
        self.original_image: np.ndarray | None = None
        self.file_path: str = ""
        
        # Imágenes intermedias de cada fase
        self.phase_images: dict[str, np.ndarray] = {
            "original": None,
            "fase1_perspective": None,
            "fase2_clahe": None,
            "fase3_denoise": None,
            "fase4_threshold": None,
            "fase5_deskew": None
        }

        # Puntos de perspectiva detectados o manuales
        self.corners: np.ndarray | None = None
        self.deskew_angle: float = 0.0
        self.manual_rotation_locked: bool = False
        self._oriented_on_load: bool = False

        # Parámetros activos del pipeline
        self.params = {
            "perspective": {"auto": True},
            "clahe": {"clip_limit": 1.6, "tile_size": 8},
            "denoise": {"method": "nlm", "h": 9.0, "psf_size": 5, "psf_sigma": 1.2, "k": 0.02, "d": 7, "sigma_color": 45.0, "sigma_space": 45.0},
            "threshold": {"method": "sauvola", "window_size": 31, "k": 0.2, "c": 12, "despeckle": "medium"},
            "deskew": {"method": "hough"}
        }

        # Métricas calculadas
        self.original_metrics: dict = {}
        self.processed_metrics: dict = {}
        self.comparison_metrics: dict = {}
        self.original_ocr = None
        self.processed_ocr = None
        self.ocr_results: list[dict] = []
        self.reference_text: str = ""

        # Salidas del procesamiento automático de alta calidad
        self.hd_image: np.ndarray | None = None
        self.binary_image: np.ndarray | None = None
        self.extracted_text: str = ""
        self.technical_summary: dict = {}

    @staticmethod
    def _measure_text_axis_scores(gray: np.ndarray) -> tuple[float, float]:
        """
        Mide si los renglones de texto están orientados horizontalmente vs verticalmente
        mediante morfología de palabras sobre máscara adaptativa de trazos de texto.
        """
        if len(gray.shape) == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

        h, w = gray.shape[:2]
        # Usar región central (84%) para reducir influencia de bordes de mesa o marco
        y0, y1 = int(h * 0.08), int(h * 0.92)
        x0, x1 = int(w * 0.08), int(w * 0.92)
        roi = gray[y0:y1, x0:x1] if (y1 - y0 > 40 and x1 - x0 > 40) else gray

        if float(np.mean(roi)) >= 115.0:
            bin_txt = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11)
        else:
            bin_txt = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11)

        # Filtrar ruido y bloques grandes no textuales
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bin_txt, connectivity=8)
        clean = np.zeros_like(bin_txt)
        rh, rw = roi.shape[:2]
        max_blob_area = 0.03 * rh * rw
        for idx in range(1, num_l):
            bx, by, bw, bh, area = [int(v) for v in stats[idx]]
            if 10 <= area <= max_blob_area and bw <= rw * 0.45 and bh <= rh * 0.45:
                clean[by:by+bh, bx:bx+bw] = np.maximum(
                    clean[by:by+bh, bx:bx+bw],
                    (labels[by:by+bh, bx:bx+bw] == idx).astype(np.uint8) * 255
                )

        # Unir letras en renglones horizontales vs columnas verticales
        h_dil = cv2.dilate(clean, cv2.getStructuringElement(cv2.MORPH_RECT, (18, 2)))
        v_dil = cv2.dilate(clean, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 18)))

        def _elongated_score(mask, horizontal=True):
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            sc = 0.0
            for c in cnts:
                _, _, cw, ch = cv2.boundingRect(c)
                if horizontal:
                    if cw >= 20 and ch >= 4 and cw >= 2.2 * ch:
                        sc += float(cw * ch)
                else:
                    if ch >= 20 and cw >= 4 and ch >= 2.2 * cw:
                        sc += float(cw * ch)
            return sc

        return _elongated_score(h_dil, True), _elongated_score(v_dil, False)

    @staticmethod
    def auto_orient_document(img: np.ndarray, use_ocr_verification: bool = True) -> tuple[np.ndarray, int]:
        """
        Analiza automáticamente la orientación en 360° (0°, 90°, 180°, 270°):
        1. Morfología de palabras sobre máscara adaptativa para distinguir eje horizontal vs vertical.
        2. Verificación en memoria vía Windows OCR (es-ES) o asimetría ascendentes/descendentes
           para garantizar que el texto quede completamente legible y al derecho.
        """
        h, w = img.shape[:2]
        scale = 900.0 / max(h, w) if max(h, w) > 900 else 1.0
        sw, sh = max(32, int(w * scale)), max(32, int(h * scale))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else img.copy()
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if len(small.shape) == 3 else small

        horiz_sc, vert_sc = DocumentProcessor._measure_text_axis_scores(gray)

        # Decidir si probar 2 ángulos del eje dominante o los 4 si hay ambigüedad
        ratio = max(horiz_sc, vert_sc) / max(min(horiz_sc, vert_sc), 1.0)
        if horiz_sc < 200 and vert_sc < 200:
            candidate_angles = [0, 90, 180, 270]
        elif ratio < 1.55:
            candidate_angles = [0, 90, 180, 270]
        elif vert_sc > horiz_sc:
            candidate_angles = [90, 270]
        else:
            candidate_angles = [0, 180]

        def _rot(src, ang):
            if ang == 90:
                return cv2.rotate(src, cv2.ROTATE_90_CLOCKWISE)
            elif ang == 180:
                return cv2.rotate(src, cv2.ROTATE_180)
            elif ang == 270:
                return cv2.rotate(src, cv2.ROTATE_90_COUNTERCLOCKWISE)
            return src

        best_ang = None
        if use_ocr_verification:
            cand_imgs = {ang: _rot(small, ang) for ang in candidate_angles}
            best_ang = detect_best_orientation_winrt(cand_imgs)

        if best_ang is None:
            pair = [90, 270] if vert_sc > horiz_sc * 1.15 else [0, 180]
            best_ang = pair[0]
            best_glyph_score = -1.0
            for ang in pair:
                sc = score_upright_orientation(_rot(gray, ang), max_samples=45)
                if sc > best_glyph_score:
                    best_glyph_score = sc
                    best_ang = ang

        return _rot(img, best_ang), best_ang

    @staticmethod
    def _rotate_points(pts: np.ndarray, img_w: int, img_h: int, ang: int) -> np.ndarray:
        """Rota coordenadas de 4 puntos al aplicar una rotación de 90°, 180° o 270°."""
        if ang == 0:
            return pts.copy()
        res = np.zeros_like(pts, dtype=np.float32)
        for i, (x, y) in enumerate(pts):
            if ang == 90:
                res[i] = [img_h - 1 - y, x]
            elif ang == 180:
                res[i] = [img_w - 1 - x, img_h - 1 - y]
            elif ang == 270:
                res[i] = [y, img_w - 1 - x]
        return res

    def load_image(self, file_path: str, auto_orient: bool = True) -> bool:
        """Carga una imagen con soporte EXIF, detección de documento, orientación 360° sobre la hoja y métricas."""
        try:
            from PIL import Image, ImageOps
            pil_img = Image.open(file_path)
            pil_img = ImageOps.exif_transpose(pil_img)
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            img = cv2.imread(file_path)

        if img is None:
            return False

        self.manual_rotation_locked = False
        self._oriented_on_load = False

        # Detectar bordes primero para evaluar la orientación directamente sobre el documento recortado
        pts = detect_document_contour(img)
        if auto_orient:
            h0, w0 = img.shape[:2]
            warped_preview = four_point_transform(img, pts)
            _, best_ang = self.auto_orient_document(warped_preview, use_ocr_verification=True)
            if best_ang == 90:
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                pts = self._rotate_points(pts, w0, h0, 90)
            elif best_ang == 180:
                img = cv2.rotate(img, cv2.ROTATE_180)
                pts = self._rotate_points(pts, w0, h0, 180)
            elif best_ang == 270:
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                pts = self._rotate_points(pts, w0, h0, 270)
            self._oriented_on_load = True

        self.file_path = file_path
        self.original_image = img
        self.phase_images["original"] = img.copy()

        self.original_ocr = None
        self.original_metrics = compute_all_metrics(img)

        for k in ["fase1_perspective", "fase2_clahe", "fase3_denoise", "fase4_threshold", "fase5_deskew"]:
            self.phase_images[k] = None
        self.hd_image = None
        self.binary_image = None
        self.extracted_text = ""
        self.technical_summary = {}

        from .perspective import order_points
        self.corners = order_points(pts)
        return True

    def rotate_original(self, angle_type: str = "cw") -> np.ndarray | None:
        """
        Gira la imagen original en 90° horario ('cw'), 90° antihorario ('ccw') o 180° ('180').
        Recalcula contornos de perspectiva y bloquea auto-rotación para respetar la elección manual.
        """
        if self.original_image is None:
            return None

        if angle_type == "cw":
            self.original_image = cv2.rotate(self.original_image, cv2.ROTATE_90_CLOCKWISE)
        elif angle_type == "ccw":
            self.original_image = cv2.rotate(self.original_image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif angle_type == "180":
            self.original_image = cv2.rotate(self.original_image, cv2.ROTATE_180)

        self.manual_rotation_locked = True
        self.phase_images["original"] = self.original_image.copy()
        self.original_ocr = None
        self.original_metrics = compute_all_metrics(self.original_image)

        for k in ["fase1_perspective", "fase2_clahe", "fase3_denoise", "fase4_threshold", "fase5_deskew"]:
            self.phase_images[k] = None

        self.corners = detect_document_contour(self.original_image)
        return self.original_image

    def run_phase_1_perspective(self, custom_corners=None) -> np.ndarray:
        """Fase 1: Corrección de Perspectiva."""
        if self.original_image is None:
            return None
        pts = custom_corners if custom_corners is not None else self.corners
        if pts is None:
            pts = detect_document_contour(self.original_image)
            self.corners = pts

        warped = four_point_transform(self.original_image, pts)
        self.phase_images["fase1_perspective"] = warped
        return warped

    def run_phase_2_clahe(self, input_img=None, clip_limit=None, tile_size=None) -> np.ndarray:
        """Fase 2: Escala de Grises y CLAHE."""
        if input_img is None:
            input_img = self.phase_images["fase1_perspective"]
            if input_img is None:
                input_img = self.run_phase_1_perspective()

        clip = clip_limit if clip_limit is not None else self.params["clahe"]["clip_limit"]
        ts = tile_size if tile_size is not None else self.params["clahe"]["tile_size"]
        self.params["clahe"]["clip_limit"] = clip
        self.params["clahe"]["tile_size"] = ts

        gray = to_grayscale(input_img)
        enhanced = apply_clahe(gray, clip_limit=clip, tile_size=ts)
        self.phase_images["fase2_clahe"] = enhanced
        return enhanced

    def run_phase_3_denoise(self, input_img=None, method=None, **kwargs) -> np.ndarray:
        """Fase 3: Filtrado de Ruido (Wiener, Bilateral, Gaussiano, Mediana)."""
        if input_img is None:
            input_img = self.phase_images["fase2_clahe"]
            if input_img is None:
                input_img = self.run_phase_2_clahe()

        m = method if method is not None else self.params["denoise"]["method"]
        self.params["denoise"]["method"] = m

        call_kwargs = dict(self.params["denoise"])
        call_kwargs.update(kwargs)
        call_kwargs.pop("method", None)
        denoised = filter_noise(input_img, method=m, **call_kwargs)
        self.phase_images["fase3_denoise"] = denoised
        return denoised

    def run_phase_4_threshold(self, input_img=None, method=None, **kwargs) -> np.ndarray:
        """Fase 4: Umbralización Adaptativa."""
        if input_img is None:
            input_img = self.phase_images["fase3_denoise"]
            if input_img is None:
                input_img = self.run_phase_3_denoise()

        m = method if method is not None else self.params["threshold"]["method"]
        self.params["threshold"]["method"] = m

        binary = apply_thresholding(input_img, method=m, **kwargs)
        self.phase_images["fase4_threshold"] = binary
        return binary

    def run_phase_5_deskew(self, input_img=None, method=None) -> tuple[np.ndarray, float]:
        """Fase 5: Corrección de Inclinación."""
        if input_img is None:
            input_img = self.phase_images["fase4_threshold"]
            if input_img is None:
                input_img = self.run_phase_4_threshold()

        m = method if method is not None else self.params["deskew"]["method"]
        self.params["deskew"]["method"] = m

        corrected, angle = deskew(input_img, method=m)
        self.phase_images["fase5_deskew"] = corrected
        self.deskew_angle = angle

        # Actualizar métricas finales
        self.processed_metrics = compute_all_metrics(corrected)
        return corrected, angle

    def run_full_pipeline(self) -> np.ndarray:
        """Ejecuta secuencialmente las 5 fases de transformación en 1 solo clic."""
        if self.original_image is None:
            return None
        self.run_phase_1_perspective()
        self.run_phase_2_clahe()
        self.run_phase_3_denoise()
        self.run_phase_4_threshold()
        final_img, _ = self.run_phase_5_deskew()
        return final_img

    def process_automatic_continuous(self, params: dict | None = None, include_benchmark: bool = False) -> dict:
        """
        Ejecuta la optimización documental en un solo flujo continuo (Automático o Manual):
        1. Homografía ortogonal (4 vértices automáticos o ajustados manualmente).
        2. Corrección de inclinación (Deskew Hough) y orientación 360° (si no está bloqueada).
        3. Aplanamiento suave de sombras (dilatación elíptica + Gaussiano C∞, sin halos en bloque).
        4. Filtrado de ruido preservador de bordes (NLM / Bilateral / Wiener) ANTES del realce.
        5. Ajuste tonal Escáner HD (#FFFFFF puro y nitidez restringida a bordes de letras).
        6. Binarización adaptativa (Sauvola / Gaussiana / Otsu) + despeckling por componentes conexos.
        7. Reconocimiento OCR y resumen técnico integral.
        """
        if self.original_image is None:
            return {}

        # 0. ANÁLISIS DE CALIDAD DE LA IMAGEN Y DECISIÓN AUTOMÁTICA DE PARÁMETROS
        raw_gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY) if len(self.original_image.shape) == 3 else self.original_image
        raw_sharpness = float(cv2.Laplacian(raw_gray, cv2.CV_64F).var())
        mean_lum = float(np.mean(raw_gray))
        std_lum = float(np.std(raw_gray))
        rms_cont = float(std_lum / 255.0)

        # Calibración dinámica automática
        if rms_cont < 0.16 or std_lum < 38:
            auto_clahe_clip = 1.8
        elif rms_cont > 0.30:
            auto_clahe_clip = 1.1
        else:
            auto_clahe_clip = 1.4

        if raw_sharpness < 80.0:
            auto_unsharp_weight = 1.35
        elif raw_sharpness < 250.0:
            auto_unsharp_weight = 1.22
        else:
            auto_unsharp_weight = 1.12

        snr_est = float(10.0 * np.log10(max((mean_lum ** 2) / (max(std_lum, 1.0) ** 2), 1e-4)))
        auto_denoise_method = "nlm" if snr_est < 16.0 else "bilateral"
        auto_thresh_method = "sauvola" if std_lum > 48 else "gaussian"

        is_manual = bool(params and params.get("manual_mode", False))
        opts = {
            "manual_mode": False,
            "auto_orient": not self.manual_rotation_locked,
            "shadow_strength": 1.0,
            "clahe_clip": auto_clahe_clip,
            "denoise_method": auto_denoise_method,
            "denoise_strength": 9.0,
            "threshold_method": auto_thresh_method,
            "thresh_k": 0.20,
            "thresh_c": 12,
            "despeckle": "medium",
            "unsharp_weight": auto_unsharp_weight,
            "wiener_k": 0.02,
            "wiener_psf": 5
        }
        if params:
            opts.update(params)

        applied_transformations = []

        # 1. Corrección de Perspectiva (Orto-rectificación)
        pts = self.corners if self.corners is not None else detect_document_contour(self.original_image)
        self.corners = pts
        warped = four_point_transform(self.original_image, pts)
        self.phase_images["fase1_perspective"] = warped
        applied_transformations.append({
            "fase": "Perspectiva y Encuadre",
            "tecnica": "Homografía proyectiva (Four-Point Transform)",
            "detalle": f"4 vértices proyectados. Dimensiones normalizadas a {warped.shape[1]}x{warped.shape[0]} px."
        })

        # 2. Corrección de Inclinación (Deskew) y Orientación de Lectura
        deskewed_img, angle = deskew(warped)
        extra_rot = 0
        if opts.get("auto_orient", True) and not self._oriented_on_load:
            deskewed_img, extra_rot = self.auto_orient_document(deskewed_img, use_ocr_verification=True)
        self.deskew_angle = angle + extra_rot
        self.phase_images["fase5_deskew"] = deskewed_img
        applied_transformations.append({
            "fase": "Alineación Geométrica & Orientación",
            "tecnica": "Transformada de Hough + Correlación de Glifos",
            "detalle": f"Inclinación corregida ({angle:.2f}°) y rotación de lectura ({extra_rot}°)."
        })

        gray = to_grayscale(deskewed_img)
        h_doc, w_doc = gray.shape[:2]

        # 3. Aplanamiento Suave de Sombras (sin halos rectangulares)
        shadow_str = float(opts.get("shadow_strength", 1.0))
        flattened = flatten_illumination(gray, kernel_divisor=18, strength=shadow_str)
        applied_transformations.append({
            "fase": "Corrección Radiométrica y Sombras",
            "tecnica": "División de Fondo Suavizado (Dilatación Elíptica + Gaussiano C∞)",
            "detalle": f"Intensidad={shadow_str:.0%}. Gradientes de luz eliminados sin halos en bloque."
        })

        # 4. Filtrado de Ruido ANTES de realzar nitidez (evita amplificar ruido alrededor de letras)
        denoise_m = str(opts.get("denoise_method", "nlm")).lower()
        d_strength = float(opts.get("denoise_strength", 9.0))
        if "nlm" in denoise_m:
            denoised = filter_noise(flattened, method="nlm", h=d_strength)
            denoise_label = f"Fast Non-Local Means (h={d_strength:.0f})"
        elif "wiener" in denoise_m:
            denoised = filter_noise(flattened, method="wiener", k=float(opts.get("wiener_k", 0.02)), psf_size=int(opts.get("wiener_psf", 5)))
            denoise_label = f"Filtro de Wiener FFT 2D (K={opts.get('wiener_k', 0.02)})"
        elif "gaussian" in denoise_m:
            denoised = filter_noise(flattened, method="gaussian", ksize=5, sigma=1.1)
            denoise_label = "Filtro Gaussiano Suave (5x5)"
        elif "none" in denoise_m:
            denoised = flattened.copy()
            denoise_label = "Sin filtrado de ruido"
        else:
            sc = max(25.0, d_strength * 5.0)
            denoised = filter_noise(flattened, method="bilateral", d=7, sigma_color=sc, sigma_space=sc)
            denoise_label = f"Filtro Bilateral preservador de bordes (σ={sc:.0f})"

        self.phase_images["fase3_denoise"] = denoised

        # 5. Contraste Local Controlado (CLAHE solo sobre zonas de tinta/bajo contraste) + Escáner HD limpio
        clahe_clip = float(opts.get("clahe_clip", 1.4))
        if clahe_clip > 1.05:
            clahe_img = apply_clahe(denoised, clip_limit=clahe_clip, tile_size=8)
            blended_clahe = cv2.addWeighted(denoised, 0.45, clahe_img, 0.55, 0)
            # Proteger el fondo del papel (> 205) para evitar nubes grises de los tiles de CLAHE
            toned_input = np.where(denoised < 205, blended_clahe, denoised)
        else:
            clahe_img = denoised.copy()
            toned_input = denoised
        self.phase_images["fase2_clahe"] = clahe_img

        unsharp_w = float(opts.get("unsharp_weight", 1.22))
        scanned_hd = enhance_scan_hd(toned_input, white_margin=10.0, unsharp_weight=unsharp_w)
        self.hd_image = scanned_hd
        applied_transformations.append({
            "fase": "Filtrado, Contraste y Escáner HD",
            "tecnica": f"{denoise_label} + CLAHE ({clahe_clip:.1f}) + Unsharp en bordes ({unsharp_w:.2f}x)",
            "detalle": "Denoise previo al realce: letras nítidas y fondo #FFFFFF libre de halos."
        })

        # 6. Binarización Adaptativa + Limpieza de Motas (Despeckling)
        win_sz = max(25, min(55, (min(h_doc, w_doc) // 35) | 1))
        thresh_m = str(opts.get("threshold_method", "sauvola")).lower()
        despeckle_lvl = str(opts.get("despeckle", "medium")).lower()
        thresh_k = float(opts.get("thresh_k", 0.20))
        thresh_c = int(opts.get("thresh_c", 12))

        if "sauvola" in thresh_m:
            cleaned_binary = apply_thresholding(denoised, method="sauvola", window_size=win_sz, k=thresh_k, despeckle=despeckle_lvl)
            thresh_label = f"Sauvola (ventana={win_sz}, k={thresh_k:.2f}, despeckle={despeckle_lvl})"
        elif "otsu" in thresh_m:
            cleaned_binary = apply_thresholding(denoised, method="otsu", despeckle=despeckle_lvl)
            thresh_label = f"Umbralización Global de Otsu (despeckle={despeckle_lvl})"
        else:
            cleaned_binary = apply_thresholding(denoised, method="adaptive_gaussian", block_size=win_sz, c=thresh_c, despeckle=despeckle_lvl)
            thresh_label = f"Adaptativa Gaussiana (bloque={win_sz}, C={thresh_c}, despeckle={despeckle_lvl})"

        self.binary_image = cleaned_binary
        self.phase_images["fase4_threshold"] = cleaned_binary
        applied_transformations.append({
            "fase": "Segmentación Binarizada Limpia",
            "tecnica": thresh_label,
            "detalle": "Componentes conexos filtrados para suprimir motas alrededor de las letras."
        })

        # 7. Reconocimiento OCR y Métricas Comparativas (usando Escáner HD anti-aliased para máxima precisión)
        ocr_input = scanned_hd if float(np.median(gray)) >= 95.0 else cleaned_binary
        self.processed_ocr = run_ocr(ocr_input)
        self.extracted_text = self.processed_ocr.text
        self.processed_metrics = compute_all_metrics(scanned_hd, ocr_data=self.processed_ocr)

        if self.original_ocr is None and self.original_image is not None:
            try:
                self.original_ocr = run_ocr(self.original_image)
            except Exception:
                self.original_ocr = None
            self.original_metrics = compute_all_metrics(self.original_image, ocr_data=self.original_ocr)

        self.comparison_metrics = compare_metrics(self.original_metrics, self.processed_metrics)

        if include_benchmark:
            thesis_results = self.run_thesis_ocr_evaluation(ref_text=None)
        else:
            self.ocr_results = []
            thesis_results = []

        # 8. Resumen Técnico Integral
        orig_sharp = self.original_metrics.get("sharpness", 0.0)
        new_sharp = self.processed_metrics.get("sharpness", 0.0)
        delta_sharpness = ((new_sharp - orig_sharp) / orig_sharp * 100.0) if orig_sharp > 0 else 0.0
        delta_snr = self.processed_metrics.get("snr_db", 0.0) - self.original_metrics.get("snr_db", 0.0)

        conf_orig = self.original_metrics.get("ocr_confidence", 0.0)
        conf_proc = self.processed_metrics.get("ocr_confidence", 0.0)
        words_orig = self.original_metrics.get("ocr_words", 0)
        words_proc = self.processed_metrics.get("ocr_words", 0)
        chars_orig = self.original_metrics.get("ocr_chars", 0)
        chars_proc = self.processed_metrics.get("ocr_chars", 0)

        is_tess = getattr(self.processed_ocr, "is_tesseract", False)
        engine_name = getattr(self.processed_ocr, "engine_name", "Tesseract OCR" if is_tess else "OCR Nativo")
        mode_tag = "MANUAL" if is_manual else "AUTOMÁTICO"

        technical_report = (
            f"=== REPORTE TÉCNICO DE PROCESAMIENTO ({mode_tag}) ===\n"
            f"• Archivo: {self.file_path}\n"
            f"• Dimensiones Originales: {self.original_metrics.get('dimensions', '--')}\n"
            f"• Dimensiones Procesadas: {self.processed_metrics.get('dimensions', '--')}\n\n"
            f"1. GEOMETRÍA Y ORIENTACIÓN:\n"
            f"   - Homografía ortogonal: 4 vértices proyectados a vista plana frontal.\n"
            f"   - Corrección de inclinación (Deskew): {angle:.2f}° | Rotación: {extra_rot}°.\n\n"
            f"2. FILTROS Y MEJORA RADIOMÉTRICA:\n"
            f"   - Sombras: División de superficie suavizada C∞ (fuerza {shadow_str:.0%}).\n"
            f"   - Reducción de ruido previa: {denoise_label}.\n"
            f"   - Contraste y Nitidez: CLAHE ({clahe_clip:.1f}) + Unsharp en bordes ({unsharp_w:.2f}x).\n"
            f"   - Binarización: {thresh_label}.\n\n"
            f"3. EVALUACIÓN OBJETIVA DE CALIDAD (ANTES vs DESPUÉS):\n"
            f"   - Nitidez Laplaciana: {orig_sharp:.1f} ➔ {new_sharp:.1f} ({'+' if delta_sharpness >= 0 else ''}{delta_sharpness:.1f}%)\n"
            f"   - Relación Señal/Ruido (SNR): {self.original_metrics.get('snr_db', 0.0):.1f} dB ➔ {self.processed_metrics.get('snr_db', 0.0):.1f} dB ({'+' if delta_snr >= 0 else ''}{delta_snr:.1f} dB)\n"
            f"   - Contraste RMS: {self.original_metrics.get('rms_contrast', 0.0):.3f} ➔ {self.processed_metrics.get('rms_contrast', 0.0):.3f}\n"
            f"   - Porcentaje de Tinta: {self.original_metrics.get('ink_ratio_pct', 0.0):.2f}% ➔ {self.processed_metrics.get('ink_ratio_pct', 0.0):.2f}%\n\n"
            f"4. RECONOCIMIENTO ÓPTICO DE CARACTERES (OCR):\n"
            f"   - Motor OCR: {engine_name}\n"
            f"   - Confianza Promedio OCR: {conf_orig:.1f}% ➔ {conf_proc:.1f}%\n"
            f"   - Palabras Detectadas: {words_orig} ➔ {words_proc}\n"
            f"   - Caracteres Detectados: {chars_orig} ➔ {chars_proc}\n"
        )

        self.technical_summary = {
            "mode": mode_tag,
            "transformations": applied_transformations,
            "report_text": technical_report,
            "angle": self.deskew_angle,
            "denoise_label": denoise_label,
            "thresh_label": thresh_label,
            "clahe_clip": clahe_clip,
            "unsharp_weight": unsharp_w,
            "is_tesseract": is_tess,
            "engine_name": engine_name,
            "extracted_text": self.extracted_text,
            "delta_sharpness": delta_sharpness,
            "delta_snr": delta_snr,
            "ocr_confidence": conf_proc,
            "ocr_words": words_proc,
            "ocr_chars": chars_proc
        }

        return {
            "hd_image": self.hd_image,
            "binary_image": self.binary_image,
            "extracted_text": self.extracted_text,
            "ocr_result": self.processed_ocr,
            "ocr_results": thesis_results,
            "original_metrics": self.original_metrics,
            "processed_metrics": self.processed_metrics,
            "comparison_metrics": self.comparison_metrics,
            "technical_summary": self.technical_summary,
            "report_text": technical_report
        }

    def run_thesis_ocr_evaluation(self, ref_text: str | None = None) -> list[dict]:
        """
        Ejecuta el experimento de tesis con las 4 configuraciones clave del taller:
        1. Original (Sin procesar)
        2. Solo CLAHE
        3. Solo Umbralización
        4. Flujo Completo
        Reconoce automáticamente el texto real de la imagen.
        """
        if self.original_image is None:
            return []

        # Asegurar imágenes de comparación
        orig_gray = to_grayscale(self.original_image)
        solo_clahe = apply_clahe(orig_gray, self.params["clahe"]["clip_limit"], self.params["clahe"]["tile_size"])
        solo_thresh = apply_thresholding(orig_gray, self.params["threshold"]["method"])
        
        # Asegurar flujo completo
        flujo_completo = self.phase_images["fase5_deskew"]
        if flujo_completo is None:
            flujo_completo = self.run_full_pipeline()

        use_ref = ref_text if ref_text and ref_text.strip() else (self.reference_text if self.reference_text.strip() else None)

        self.ocr_results = evaluate_thesis_stages(
            orig_gray,
            solo_clahe,
            solo_thresh,
            flujo_completo,
            use_ref
        )

        # Si no había texto de referencia fijado, actualizar con el texto extraído del flujo completo
        if not self.reference_text and self.ocr_results:
            self.reference_text = self.ocr_results[-1].get("extracted_text", "")

        return self.ocr_results

    def get_latest_processed_image(self) -> np.ndarray | None:
        """Retorna la imagen más avanzada procesada hasta el momento."""
        if self.hd_image is not None:
            return self.hd_image
        for key in ["fase5_deskew", "fase4_threshold", "fase3_denoise", "fase2_clahe", "fase1_perspective"]:
            if self.phase_images[key] is not None:
                return self.phase_images[key]
        return self.original_image

