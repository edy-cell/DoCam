"""
DocuScan U - Módulo de Evaluación de OCR, CER y WER
Fase 7 del Pipeline: Reconocimiento Óptico Automático de Caracteres e Insumo para Tesis
Soporta:
1. Tesseract OCR oficial (100% en memoria por stdin/stdout).
2. Windows Media OCR nativo en español (es-ES / es-MX vía WinRT en memoria, sin archivos en disco).
3. Motor OCR óptico nativo OpenCV (vectorizado y preservando relación de aspecto) como respaldo universal.
"""

import os
import re
import sys
import json
import base64
import shutil
import subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

CUSTOM_TESSERACT_PATH: str | None = None
_CACHED_TEMPLATES: dict | None = None
_CACHED_TEMPLATE_MATRIX: tuple[list[str], np.ndarray, np.ndarray] | None = None
_WINRT_AVAILABLE: bool | None = None


def set_custom_tesseract_path(path: str):
    """Permite al usuario fijar la ruta hacia tesseract.exe si está instalado."""
    global CUSTOM_TESSERACT_PATH
    if os.path.isfile(path):
        CUSTOM_TESSERACT_PATH = path


def find_tesseract_binary() -> str | None:
    """Busca el ejecutable de Tesseract en el sistema o rutas típicas de Windows."""
    global CUSTOM_TESSERACT_PATH
    if CUSTOM_TESSERACT_PATH and os.path.isfile(CUSTOM_TESSERACT_PATH):
        return CUSTOM_TESSERACT_PATH

    which_tess = shutil.which("tesseract")
    if which_tess and os.path.isfile(which_tess):
        return which_tess

    common_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for p in common_paths:
        if os.path.isfile(p):
            return p
    return None


def levenshtein_distance(seq1, seq2) -> int:
    """
    Calcula la distancia de edición de Levenshtein entre dos secuencias
    (caracteres o palabras) mediante programación dinámica O(N*M).
    """
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n

    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return int(dp[n][m])


def calculate_cer(reference_text: str, hypothesis_text: str) -> float:
    """Calcula el Character Error Rate (CER) = Levenshtein(ref, hyp) / len(ref)."""
    ref_clean = reference_text.strip()
    hyp_clean = hypothesis_text.strip()
    if not ref_clean:
        return 0.0 if not hyp_clean else 1.0

    dist = levenshtein_distance(list(ref_clean), list(hyp_clean))
    return min(1.0, float(dist / max(len(ref_clean), 1)))


def calculate_wer(reference_text: str, hypothesis_text: str) -> float:
    """Calcula el Word Error Rate (WER) = Levenshtein(ref_words, hyp_words) / len(ref_words)."""
    ref_words = reference_text.strip().split()
    hyp_words = hypothesis_text.strip().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    dist = levenshtein_distance(ref_words, hyp_words)
    return min(1.0, float(dist / max(len(ref_words), 1)))


def _resize_pad_square(crop: np.ndarray, size: int = 24) -> np.ndarray:
    """Redimensiona un glifo preservando su relación de aspecto centrado en un lienzo blanco."""
    h, w = crop.shape[:2]
    scale = (size - 4) / max(h, w, 1)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size), 255, dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _get_ocr_templates() -> dict:
    """
    Genera y almacena en caché la base de glifos normalizados preservando relación de aspecto.
    """
    global _CACHED_TEMPLATES
    if _CACHED_TEMPLATES is not None:
        return _CACHED_TEMPLATES

    chars = (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789"
        "áéíóúñÁÉÍÓÚÑ"
        ".,:-/()"
    )

    font = None
    for font_path in [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/times.ttf"
    ]:
        if os.path.isfile(font_path):
            try:
                font = ImageFont.truetype(font_path, 28)
                break
            except Exception:
                continue

    if font is None:
        font = ImageFont.load_default()

    templates = {}
    for c in chars:
        img_c = Image.new("L", (44, 44), 255)
        draw = ImageDraw.Draw(img_c)
        draw.text((6, 6), c, fill=0, font=font)
        arr = np.array(img_c)
        coords = cv2.findNonZero(255 - arr)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            crop = arr[y:y+h, x:x+w]
            padded = _resize_pad_square(crop, 24)
            templates[c] = (padded, float(w) / max(float(h), 1.0))

    _CACHED_TEMPLATES = templates
    return _CACHED_TEMPLATES


def _get_template_matrix() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Precomputa matriz normalizada de glifos y vector de razones de aspecto."""
    global _CACHED_TEMPLATE_MATRIX
    if _CACHED_TEMPLATE_MATRIX is not None:
        return _CACHED_TEMPLATE_MATRIX

    templates = _get_ocr_templates()
    labels = list(templates.keys())
    vecs = []
    aspects = []
    for ch in labels:
        img_sq, asp = templates[ch]
        v = img_sq.astype(np.float32).ravel()
        v = v - np.mean(v)
        norm = float(np.linalg.norm(v))
        if norm > 1e-6:
            v = v / norm
        vecs.append(v)
        aspects.append(asp)

    mat = np.vstack(vecs) if vecs else np.zeros((0, 24 * 24), dtype=np.float32)
    asp_arr = np.array(aspects, dtype=np.float32)
    _CACHED_TEMPLATE_MATRIX = (labels, mat, asp_arr)
    return _CACHED_TEMPLATE_MATRIX


def score_upright_orientation(gray: np.ndarray, max_samples: int = 45) -> float:
    """
    Evalúa qué tan probable es que la imagen esté al derecho (0° frente a 180°)
    midiendo la asimetría tipográfica ascendentes vs descendentes en renglones horizontales.
    """
    if len(gray.shape) == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    if float(np.mean(gray)) > 127.0:
        bin_txt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11)
    else:
        bin_txt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11)

    inv = (bin_txt > 128).astype(np.float32)
    proj = inv.mean(axis=1)
    max_p = float(proj.max()) if proj.size > 0 else 0.0
    if max_p <= 1e-4:
        return 0.0

    thresh = max(0.012, max_p * 0.08)
    in_line = proj > thresh
    asc_total = 0.0
    desc_total = 0.0
    h_img = len(in_line)

    i = 0
    while i < h_img:
        if in_line[i]:
            j = i
            while j < h_img and in_line[j]:
                j += 1
            line_h = j - i
            if 8 <= line_h <= 65:
                band = proj[i:j]
                pk = float(band.max())
                core = np.where(band >= 0.55 * pk)[0]
                if len(core) > 0:
                    c0, c1 = int(core[0]), int(core[-1])
                    asc_total += float(band[:c0].sum())
                    desc_total += float(band[c1 + 1:].sum())
            i = j
        else:
            i += 1

    if (asc_total + desc_total) < 1e-4:
        return 0.0
    return float(asc_total / (asc_total + desc_total))


# ============================================================
# WINDOWS MEDIA OCR NATIVO (WinRT en memoria, sin archivos)
# ============================================================
_WINRT_BATCH_PS = r'''
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

$engine = $null
foreach ($tag in @('es-ES', 'es-MX', 'en-US')) {
    try {
        $lang = [Windows.Globalization.Language]::new($tag)
        if ([Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($lang)) {
            $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
            if ($engine) { break }
        }
    } catch {}
}
if (-not $engine) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$rawIn = [Console]::In.ReadToEnd().Trim()
if (-not $engine -or -not $rawIn) {
    Write-Output "[]"
    exit 0
}

$items = $rawIn -split '\|'
$outList = @()

foreach ($item in $items) {
    $parts = $item -split ':'
    $key = $parts[0]
    $b64 = $parts[1]
    $bytes = [Convert]::FromBase64String($b64)
    $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
    $writer = New-Object Windows.Storage.Streams.DataWriter($stream)
    $writer.WriteBytes($bytes)
    $storeOp = $writer.StoreAsync()
    while ($storeOp.Status -eq 'Started') { Start-Sleep -Milliseconds 3 }
    $stream.Seek(0)
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bmp = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
    $lines = @()
    foreach ($ln in $res.Lines) { $lines += $ln.Text }
    $angVal = if ($null -ne $res.TextAngle) { [double]$res.TextAngle } else { 0.0 }
    $outList += @{
        key = $key
        angle = $angVal
        text = ($lines -join "`n")
    }
    $writer.Dispose()
    $stream.Dispose()
}

Write-Output ($outList | ConvertTo-Json -Depth 4 -Compress)
'''


def _invoke_winrt_ocr_batch(images_dict: dict[str, np.ndarray], timeout_s: float = 12.0) -> list[dict] | None:
    """
    Ejecuta Windows.Media.Ocr sobre un lote de imágenes en memoria (sin crear archivos en disco).
    """
    global _WINRT_AVAILABLE
    if sys.platform != "win32" or _WINRT_AVAILABLE is False:
        return None

    payload_parts = []
    for key, img in images_dict.items():
        if img is None or img.size == 0:
            continue
        ok, enc = cv2.imencode(".png", img)
        if not ok:
            continue
        b64 = base64.b64encode(enc.tobytes()).decode("ascii")
        payload_parts.append(f"{key}:{b64}")

    if not payload_parts:
        return None

    payload = "|".join(payload_parts)
    ps_enc = base64.b64encode(_WINRT_BATCH_PS.encode("utf-16le")).decode("ascii")

    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", ps_enc],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=timeout_s,
            creationflags=creationflags
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        data = json.loads(proc.stdout.strip())
        if isinstance(data, dict):
            data = [data]
        _WINRT_AVAILABLE = True
        return data
    except Exception:
        return None


def _score_readable_spanish_text(text: str) -> float:
    """Puntúa qué tan legible y coherente es un texto extraído (palabras alfabéticas reales)."""
    if not text or not text.strip():
        return 0.0
    tokens = re.findall(r"[A-Za-zÁÉÍÓÚáéíóúñÑ0-9]+", text)
    if not tokens:
        return 0.0
    alpha_words = [t for t in tokens if len(t) >= 2 and re.match(r"^[A-Za-zÁÉÍÓÚáéíóúñÑ]+$", t)]
    long_words = [t for t in alpha_words if len(t) >= 4]
    vowels = set("aeiouáéíóúAEIOUÁÉÍÓÚ")
    pronounceable = sum(1 for t in alpha_words if any(ch in vowels for ch in t))
    return float(len(alpha_words) * 2.0 + len(long_words) * 3.5 + pronounceable * 1.5 + len(text.strip()) * 0.05)


def detect_best_orientation_winrt(candidates: dict[int, np.ndarray]) -> int | None:
    """
    Evalúa en una sola llamada WinRT OCR varias rotaciones candidatas (p.ej. {0, 90, 180, 270})
    y retorna el ángulo donde el texto resulta más legible.
    """
    prepared = {}
    for ang, img in candidates.items():
        h, w = img.shape[:2]
        # Escalar a máx ~1100 px para rapidez y buena lectura de glifos
        max_d = max(h, w)
        if max_d > 1100:
            sc = 1100.0 / max_d
            resized = cv2.resize(img, (max(32, int(w * sc)), max(32, int(h * sc))), interpolation=cv2.INTER_AREA)
        elif max_d < 700:
            sc = 950.0 / max_d
            resized = cv2.resize(img, (max(32, int(w * sc)), max(32, int(h * sc))), interpolation=cv2.INTER_CUBIC)
        else:
            resized = img
        prepared[str(ang)] = resized

    results = _invoke_winrt_ocr_batch(prepared, timeout_s=12.0)
    if not results:
        return None

    best_ang = None
    best_score = -1.0
    for item in results:
        ang = int(item.get("key", 0))
        txt = item.get("text", "")
        sc = _score_readable_spanish_text(txt)
        if sc > best_score:
            best_score = sc
            best_ang = ang

    if best_score < 4.0:
        return None
    return best_ang


def run_windows_ocr(image: np.ndarray) -> tuple[str, float, int, int] | None:
    """Ejecuta Windows Media OCR (es-ES/es-MX) sobre una imagen en memoria."""
    img = image
    h, w = img.shape[:2]
    # Las fuentes pequeñas (<1100 px de alto) ganan mucha precisión al reescalar suavemente
    if max(h, w) < 1200:
        scale = min(2.0, 1400.0 / max(h, w, 1))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    results = _invoke_winrt_ocr_batch({"doc": img}, timeout_s=12.0)
    if not results:
        return None

    text = results[0].get("text", "").strip()
    if not text:
        return "", 0.0, 0, 0

    words_list = text.split()
    words = len(words_list)
    chars = len(text)
    alpha_tokens = [t for t in words_list if re.search(r"[A-Za-zÁÉÍÓÚáéíóúñÑ0-9]{2,}", t)]
    ratio = len(alpha_tokens) / max(words, 1)
    conf = float(min(96.0, max(55.0, 62.0 + ratio * 32.0)))
    return text, conf, words, chars


class OCRResult(tuple):
    """
    Tupla enriquecida compatible hacia atrás:
    Permite desempaquetar (text, is_tesseract) mientras expone
    confidence, word_count, char_count y engine_name.
    """
    def __new__(
        cls,
        text: str,
        is_tesseract: bool = False,
        confidence: float = 0.0,
        word_count: int = 0,
        char_count: int = 0,
        engine_name: str = "OCR Nativo"
    ):
        return super().__new__(cls, (text, is_tesseract))

    def __init__(
        self,
        text: str,
        is_tesseract: bool = False,
        confidence: float = 0.0,
        word_count: int = 0,
        char_count: int = 0,
        engine_name: str = "OCR Nativo"
    ):
        self.text = text
        self.is_tesseract = is_tesseract
        self.confidence = confidence
        self.word_count = word_count
        self.char_count = char_count
        self.engine_name = engine_name

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "is_tesseract": self.is_tesseract,
            "confidence": self.confidence,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "engine_name": self.engine_name
        }


def optical_character_recognition_native(image: np.ndarray) -> tuple[str, float, int, int]:
    """
    Motor OCR de respaldo en Python/OpenCV (preserva relación de aspecto en lienzo 24x24):
    Segmenta caracteres, agrupa por renglones y clasifica con penalización por aspecto.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if np.mean(gray) > 127:
        inv = (gray < 140).astype(np.uint8) * 255
    else:
        inv = (gray > 140).astype(np.uint8) * 255

    cnts, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return "No se detectó texto en la imagen.", 0.0, 0, 0

    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if 7 <= h <= 120 and 2 <= w <= 95 and (w * h) >= 18:
            boxes.append((x, y, w, h))

    if not boxes:
        return "No se encontraron caracteres legibles en la imagen.", 0.0, 0, 0

    boxes_sorted_y = sorted(boxes, key=lambda b: b[1])
    lines = []
    curr_line = []
    curr_y = -1
    avg_h = float(np.median([b[3] for b in boxes])) if boxes else 18.0

    line_threshold = max(8, int(avg_h * 0.65))
    for b in boxes_sorted_y:
        if curr_y == -1 or abs(b[1] - curr_y) < line_threshold:
            curr_line.append(b)
            curr_y = b[1] if curr_y == -1 else int(0.7 * curr_y + 0.3 * b[1])
        else:
            if curr_line:
                lines.append(sorted(curr_line, key=lambda item: item[0]))
            curr_line = [b]
            curr_y = b[1]
    if curr_line:
        lines.append(sorted(curr_line, key=lambda item: item[0]))

    tmpl_labels, tmpl_mat, tmpl_aspects = _get_template_matrix()
    output_lines = []
    all_scores = []

    space_threshold = max(5, int(avg_h * 0.42))

    for line_boxes in lines:
        line_chars = []
        last_right = None
        valid_crops = []
        crop_aspects = []
        insert_positions = []

        for x, y, w, h in line_boxes:
            if last_right is not None and (x - last_right) > space_threshold:
                insert_positions.append((" ", None))
            last_right = x + w

            crop = gray[y:y+h, x:x+w]
            if crop.size == 0:
                continue

            if np.mean(crop) < 127:
                crop = 255 - crop

            sq = _resize_pad_square(crop, 24).astype(np.float32)
            v = sq.ravel()
            v = v - np.mean(v)
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                v = v / n
            else:
                v = np.zeros_like(v)

            insert_positions.append(("char", len(valid_crops)))
            valid_crops.append(v)
            crop_aspects.append(float(w) / max(float(h), 1.0))

        if valid_crops and len(tmpl_labels) > 0:
            G = np.vstack(valid_crops)
            sims = G @ tmpl_mat.T
            asp_vec = np.array(crop_aspects, dtype=np.float32)[:, None]
            asp_penalty = 0.22 * np.abs(np.log((asp_vec + 1e-3) / (tmpl_aspects[None, :] + 1e-3)))
            adj_sims = sims - asp_penalty
            best_idxs = np.argmax(adj_sims, axis=1)
            best_scores = sims[np.arange(len(valid_crops)), best_idxs]
        else:
            best_idxs = []
            best_scores = []

        for kind, idx_ref in insert_positions:
            if kind == " ":
                line_chars.append(" ")
            else:
                sc = float(best_scores[idx_ref])
                if sc > 0.30:
                    line_chars.append(tmpl_labels[int(best_idxs[idx_ref])])
                    all_scores.append(sc)
                else:
                    line_chars.append("·")
                    all_scores.append(max(0.0, sc))

        text_line = "".join(line_chars).strip()
        if len(text_line) > 1:
            output_lines.append(text_line)

    if not output_lines:
        return "Caracteres detectados pero con bajo nivel de coincidencia.", 0.0, 0, 0

    full_text = "\n".join(output_lines)
    avg_conf = float(np.mean(all_scores) * 100.0) if all_scores else 0.0
    words = len(full_text.split())
    chars = len(full_text)

    return full_text, avg_conf, words, chars


def run_ocr(
    image: np.ndarray,
    lang: str = "spa",
    psm: int = 3,
    oem: int = 1,
    dpi: int = 300
) -> OCRResult:
    """
    Ejecuta el reconocimiento óptico de caracteres 100% en memoria:
    1. Tesseract OCR (si está instalado o vinculado).
    2. Windows Media OCR nativo en español (WinRT sin archivos en disco).
    3. Respaldo nativo OpenCV preservando relación de aspecto.
    """
    tess_path = find_tesseract_binary()

    if tess_path:
        try:
            success, enc_img = cv2.imencode(".png", image)
            if success:
                in_bytes = enc_img.tobytes()
                cmd_txt = [
                    tess_path, "stdin", "stdout",
                    "-l", lang,
                    "--oem", str(oem),
                    "--psm", str(psm),
                    "--dpi", str(dpi)
                ]
                res_txt = subprocess.run(
                    cmd_txt,
                    input=in_bytes,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="ignore"
                )

                cmd_tsv = [
                    tess_path, "stdin", "stdout",
                    "-l", lang,
                    "--oem", str(oem),
                    "--psm", str(psm),
                    "--dpi", str(dpi),
                    "tsv"
                ]
                res_tsv = subprocess.run(
                    cmd_tsv,
                    input=in_bytes,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="ignore"
                )

                if res_txt.returncode == 0:
                    text = res_txt.stdout.strip()
                    confidences = []
                    if res_tsv.returncode == 0 and res_tsv.stdout:
                        for row in res_tsv.stdout.splitlines()[1:]:
                            cols = row.split("\t")
                            if len(cols) >= 11:
                                try:
                                    conf_val = float(cols[10])
                                    if conf_val >= 0:
                                        confidences.append(conf_val)
                                except ValueError:
                                    pass

                    avg_conf = float(np.mean(confidences)) if confidences else (85.0 if text else 0.0)
                    words = len(text.split())
                    chars = len(text)
                    if text:
                        return OCRResult(
                            text,
                            is_tesseract=True,
                            confidence=avg_conf,
                            word_count=words,
                            char_count=chars,
                            engine_name="Tesseract OCR"
                        )
        except Exception:
            pass

    # Segundo nivel: Windows Media OCR nativo en español (en memoria)
    win_res = run_windows_ocr(image)
    if win_res is not None:
        w_text, w_conf, w_words, w_chars = win_res
        if w_text:
            return OCRResult(
                w_text,
                is_tesseract=False,
                confidence=w_conf,
                word_count=w_words,
                char_count=w_chars,
                engine_name="Windows OCR (es-ES)"
            )

    # Tercer nivel: OCR Óptico OpenCV puro
    native_text, conf, words, chars = optical_character_recognition_native(image)
    return OCRResult(
        native_text,
        is_tesseract=False,
        confidence=conf,
        word_count=words,
        char_count=chars,
        engine_name="OCR Óptico OpenCV"
    )


def evaluate_thesis_stages(
    original_img: np.ndarray,
    clahe_img: np.ndarray,
    thresh_img: np.ndarray,
    full_img: np.ndarray,
    reference_text: str | None = None
) -> list[dict]:
    """
    Evalúa el impacto de las 4 configuraciones experimentales sobre CER y WER:
    1) Sin procesar (Original)
    2) Solo CLAHE
    3) Solo Umbralización
    4) Flujo Completo
    """
    stages = [
        {"name": "1. Sin procesar (Original)", "img": original_img},
        {"name": "2. Solo CLAHE", "img": clahe_img},
        {"name": "3. Solo Umbralización", "img": thresh_img},
        {"name": "4. Flujo Completo (Pipeline)", "img": full_img},
    ]

    extracted_texts = []
    is_real_tess = False
    engine_used = "OCR Nativo"
    for s in stages:
        res_ocr = run_ocr(s["img"])
        is_real_tess = is_real_tess or res_ocr.is_tesseract
        engine_used = getattr(res_ocr, "engine_name", engine_used)
        extracted_texts.append(res_ocr.text)

    if not reference_text or reference_text.strip() == "":
        reference_text = extracted_texts[3] if extracted_texts[3].strip() else extracted_texts[2]

    results = []
    for idx, s in enumerate(stages):
        txt = extracted_texts[idx]
        cer = calculate_cer(reference_text, txt)
        wer = calculate_wer(reference_text, txt)
        accuracy_pct = max(0.0, (1.0 - cer) * 100.0)

        results.append({
            "stage": s["name"],
            "cer": cer,
            "cer_pct": cer * 100.0,
            "wer": wer,
            "wer_pct": wer * 100.0,
            "accuracy_pct": accuracy_pct,
            "extracted_text": txt,
            "is_real_tesseract": is_real_tess,
            "engine_name": engine_used
        })

    return results
