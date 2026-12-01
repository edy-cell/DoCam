"""
DocuScan U - Módulo de Escala de Grises, Corrección de Iluminación y CLAHE
Fase 2 del Pipeline: Normalización radiométrica suave, eliminación de sombras y mejora de contraste local
"""

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convierte una imagen a escala de grises si es BGR o RGB."""
    if len(image.shape) == 2:
        return image.copy()
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def flatten_illumination(gray: np.ndarray, kernel_divisor: int = 28, strength: float = 1.0) -> np.ndarray:
    """
    Elimina sombras e iluminación desigual mediante estimación suave de la superficie del papel:
    1. Dilatación elíptica para suprimir trazos oscuros (letras/líneas).
    2. Desenfoque Gaussiano amplio sobre el fondo dilatado para obtener una superficie continua C∞
       sin halos ni bloques rectangulares alrededor de los párrafos.
    3. División radiométrica controlada que protege zonas muy oscuras (evita amplificar ruido).
    """
    if len(gray.shape) == 3:
        gray = to_grayscale(gray)

    if strength <= 0.0:
        return gray.copy()

    # Si la tarjeta/documento es predominantemente oscuro (p.ej. carnet negro), no lavar el fondo
    if float(np.median(gray)) < 95.0:
        return gray.copy()

    h, w = gray.shape[:2]
    k_size = max(21, min(65, (min(h, w) // max(10, int(kernel_divisor))) | 1))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    dilated = cv2.dilate(gray, se)
    bg_smooth = cv2.GaussianBlur(dilated, (0, 0), sigmaX=max(8.0, k_size * 0.45))

    # Piso de seguridad para no explotar el ruido del sensor en sombras extremas
    bg_safe = np.maximum(bg_smooth.astype(np.float32), 45.0)
    divided = np.clip((gray.astype(np.float32) / bg_safe) * 255.0, 0.0, 255.0)

    if strength < 1.0:
        divided = (1.0 - strength) * gray.astype(np.float32) + strength * divided

    return divided.astype(np.uint8)


def apply_clahe(gray: np.ndarray, clip_limit: float = 1.6, tile_size: int = 8) -> np.ndarray:
    """
    Aplica CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Mejora el contraste local de trazos débiles sin sobreexponer ni amplificar ruido en el fondo.
    """
    if len(gray.shape) == 3:
        gray = to_grayscale(gray)

    tile_size = max(2, int(tile_size))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile_size, tile_size))
    enhanced = clahe.apply(gray)
    return enhanced


def enhance_scan_hd(denoised: np.ndarray, white_margin: float = 12.0, unsharp_weight: float = 1.25) -> np.ndarray:
    """
    Genera la salida 'Escáner HD' libre de ruido alrededor de las letras:
    1. Estira niveles llevando el papel limpio a #FFFFFF (255) y oscureciendo las tintas.
    2. Aplica nitidez (Unsharp) SOLO sobre una máscara de bordes tipográficos,
       manteniendo el fondo 100% puro sin halos ni granularidad.
    """
    if len(denoised.shape) == 3:
        denoised = to_grayscale(denoised)

    img_f = denoised.astype(np.float32)
    is_dark_card = float(np.median(img_f)) < 105.0

    if not is_dark_card:
        # Estimar nivel del papel (percentil 75 de imagen ya aplanada)
        bg_est = float(np.percentile(img_f, 75))
        white_pt = float(np.clip(bg_est - white_margin, 190.0, 238.0))

        # Estimar nivel de tinta (percentil 10 de píxeles por debajo del fondo)
        ink_pixels = img_f[img_f < (white_pt - 28.0)]
        black_pt = float(np.percentile(ink_pixels, 10)) * 0.65 if len(ink_pixels) > 50 else 25.0
        black_pt = float(np.clip(black_pt, 5.0, 95.0))

        # Estiramiento lineal suave con gamma en tonos medios/oscuros
        norm = np.clip((img_f - black_pt) / max(white_pt - black_pt, 30.0), 0.0, 1.0)
        # Empujar tonos cercanos al papel (>= 0.84) limpiamente a blanco puro #FFFFFF
        stretched = np.where(norm > 0.84, 1.0, np.power(norm, 1.15))
        toned = np.clip(stretched * 255.0, 0.0, 255.0)
    else:
        # Tarjeta oscura: solo estirar rango dinámico suavemente
        p2, p98 = [float(v) for v in np.percentile(img_f, [2, 98])]
        toned = np.clip((img_f - p2) / max(p98 - p2, 30.0) * 255.0, 0.0, 255.0).astype(np.float32)

    toned = toned.astype(np.float32)

    # Nitidez restringida a bordes reales de texto (evita halos en papel blanco)
    if unsharp_weight > 1.02:
        blurred = cv2.GaussianBlur(toned, (0, 0), 1.1)
        detail = toned - blurred
        gx = cv2.Sobel(toned, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(toned, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        edge_mask = np.clip((grad - 22.0) / 55.0, 0.0, 1.0)
        sharpened = toned + (float(unsharp_weight) - 1.0) * detail * edge_mask
        toned = np.clip(sharpened, 0.0, 255.0)

    # Garantizar fondo blanco puro sin motas grises
    if not is_dark_card:
        toned = np.where(toned > 235.0, 255.0, toned)

    return toned.astype(np.uint8)


def adjust_contrast_brightness(gray: np.ndarray, alpha: float = 1.0, beta: int = 0) -> np.ndarray:
    """
    Ajuste lineal de contraste (alpha) y brillo (beta): g(x) = alpha * f(x) + beta.
    """
    return cv2.convertScaleAbs(gray, alpha=alpha, beta=beta)
