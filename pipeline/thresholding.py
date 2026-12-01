"""
DocuScan U - Módulo de Umbralización Adaptativa y Binarización
Fase 4 del Pipeline: Eliminación de sombras, iluminación desigual, separación texto/fondo y limpieza de motas
"""

import cv2
import numpy as np


def despeckle_binary(binary: np.ndarray, strength: str = "medium") -> np.ndarray:
    """
    Elimina motas aisladas y ruido binario alrededor de las letras mediante análisis de
    componentes conexos, preservando signos de puntuación (.,:;) y tildes/puntos (áéíóúñij)
    cercanos a caracteres reales.
    """
    if binary is None or binary.size == 0:
        return binary

    strength = str(strength).lower()
    if strength == "none":
        return binary.copy()

    # Asegurar texto oscuro (0) sobre fondo blanco (255) -> invertir para CC
    is_white_bg = float(np.mean(binary)) >= 127.0
    inv = (binary < 128).astype(np.uint8) * 255 if is_white_bg else (binary > 128).astype(np.uint8) * 255

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    if num_labels <= 1:
        return binary.copy()

    h_img, w_img = inv.shape[:2]
    areas = stats[1:, cv2.CC_STAT_AREA]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]

    # Altura típica de letra en el documento
    valid_h = heights[(heights >= 8) & (areas >= 16)]
    median_h = float(np.median(valid_h)) if len(valid_h) > 0 else 18.0

    if strength == "low":
        tiny_area = 2
        isolated_max_area = 8
        near_noise_area = 2
    elif strength == "high":
        tiny_area = 5
        isolated_max_area = 22
        near_noise_area = 6
    else:  # medium
        tiny_area = 3
        isolated_max_area = 14
        near_noise_area = 4

    # Máscara de núcleos de texto reales para proteger tildes y puntos cercanos
    core_mask = np.zeros_like(inv)
    for idx in range(1, num_labels):
        if stats[idx, cv2.CC_STAT_AREA] > isolated_max_area:
            x, y, w, h, _ = stats[idx]
            core_mask[y:y+h, x:x+w] = np.maximum(
                core_mask[y:y+h, x:x+w],
                (labels[y:y+h, x:x+w] == idx).astype(np.uint8) * 255
            )

    dil_r = max(10, min(40, int(median_h * 1.15)))
    if dil_r % 2 == 0:
        dil_r += 1
    dilated_core = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_r, dil_r)))

    clean_inv = inv.copy()
    border_pad = 3
    for idx in range(1, num_labels):
        x, y, w, h, area = [int(v) for v in stats[idx]]

        # 1. Ruido microscópico siempre eliminado
        if area <= tiny_area:
            clean_inv[y:y+h, x:x+w][labels[y:y+h, x:x+w] == idx] = 0
            continue

        # 2. Artefactos pegados al borde externo tras homografía
        touches_border = (x <= border_pad or y <= border_pad or (x + w) >= w_img - border_pad or (y + h) >= h_img - border_pad)
        if touches_border and area < 45 and (w < 6 or h < 6):
            clean_inv[y:y+h, x:x+w][labels[y:y+h, x:x+w] == idx] = 0
            continue

        # 3. Motas pequeñas aisladas lejos de cualquier texto real
        if area <= isolated_max_area:
            near_text = np.any(dilated_core[y:y+h, x:x+w] > 0)
            if not near_text or area <= near_noise_area:
                clean_inv[y:y+h, x:x+w][labels[y:y+h, x:x+w] == idx] = 0

    if is_white_bg:
        return np.where(clean_inv > 0, 0, 255).astype(np.uint8)
    return clean_inv


def threshold_adaptive_gaussian(image: np.ndarray, block_size: int = 25, c: int = 11) -> np.ndarray:
    """
    Umbralización adaptativa con ponderación Gaussiana local.
    Excelente para compensar gradientes de sombra suaves generados por teléfonos.
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    block_size = block_size if block_size % 2 == 1 else block_size + 1
    block_size = max(3, int(block_size))
    return cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        int(c)
    )


def threshold_adaptive_mean(image: np.ndarray, block_size: int = 25, c: int = 10) -> np.ndarray:
    """Umbralización adaptativa con media aritmética local."""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    block_size = block_size if block_size % 2 == 1 else block_size + 1
    block_size = max(3, int(block_size))
    return cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        block_size,
        int(c)
    )


def threshold_otsu(image: np.ndarray) -> np.ndarray:
    """Umbralización global óptima mediante método de Otsu."""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def threshold_sauvola(image: np.ndarray, window_size: int = 31, k: float = 0.2, r: float = 128.0) -> np.ndarray:
    """
    Algoritmo de Sauvola y Pietikäinen con piso de varianza para zonas planas:
    T(x,y) = mean(x,y) * (1 + k * (std(x,y) / R - 1))
    Estándar de oro para documentos históricos, formularios y hojas con sombras no uniformes.
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    w = int(window_size)
    w = w if w % 2 == 1 else w + 1
    w = max(5, w)
    img_float = image.astype(np.float32)

    mean = cv2.boxFilter(img_float, cv2.CV_32F, (w, w), borderType=cv2.BORDER_REPLICATE)
    mean_sq = cv2.boxFilter(img_float * img_float, cv2.CV_32F, (w, w), borderType=cv2.BORDER_REPLICATE)
    var = np.maximum(mean_sq - (mean * mean), 0.0)
    std = np.sqrt(var)

    threshold = mean * (1.0 + float(k) * ((std / float(r)) - 1.0))
    # Evitar que zonas de papel completamente blancas con mínima compresión JPEG crucen el umbral
    threshold = np.minimum(threshold, 232.0)
    binary = np.where(img_float >= threshold, 255, 0).astype(np.uint8)
    return binary


def apply_thresholding(image: np.ndarray, method: str = "sauvola", **kwargs) -> np.ndarray:
    """Selector de algoritmo de umbralización con limpieza opcional de motas."""
    method = method.lower()
    despeckle = kwargs.get("despeckle", "medium")
    if method in ("adaptive_gaussian", "gaussian"):
        block_size = kwargs.get("block_size", 29)
        c = kwargs.get("c", 12)
        out = threshold_adaptive_gaussian(image, block_size=block_size, c=c)
    elif method == "sauvola":
        window_size = kwargs.get("window_size", 31)
        k = kwargs.get("k", 0.2)
        out = threshold_sauvola(image, window_size=window_size, k=k)
    elif method == "otsu":
        out = threshold_otsu(image)
    elif method == "adaptive_mean":
        block_size = kwargs.get("block_size", 29)
        c = kwargs.get("c", 11)
        out = threshold_adaptive_mean(image, block_size=block_size, c=c)
    else:
        out = threshold_adaptive_gaussian(image)

    if despeckle and despeckle != "none":
        out = despeckle_binary(out, strength=str(despeckle))
    return out
