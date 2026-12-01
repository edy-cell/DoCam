"""
DocuScan U - Módulo de Corrección de Perspectiva y Detección de Bordes
Fase 1 del Pipeline: Detección multicriterio con coherencia direccional de gradiente
"""

import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Ordena 4 puntos en sentido horario garantizando que no colisionen en rotaciones extremas:
    [top-left, top-right, bottom-right, bottom-left]
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    sorted_pts = pts[np.argsort(angles)]

    s = sorted_pts.sum(axis=1)
    tl_idx = int(np.argmin(s))
    ordered = np.roll(sorted_pts, -tl_idx, axis=0)
    return ordered.astype(np.float32)


def _compute_quad_angles(rect: np.ndarray) -> list[float]:
    """Calcula los 4 ángulos interiores en grados de un cuadrilátero ordenado."""
    angles = []
    for i in range(4):
        p_prev = rect[(i - 1) % 4]
        p_curr = rect[i]
        p_next = rect[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-4 or n2 < 1e-4:
            angles.append(0.0)
            continue
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cos_a))))
    return angles


def _is_valid_quad(pts: np.ndarray, total_area: float, min_area_ratio: float = 0.14) -> tuple[bool, np.ndarray, float]:
    """Valida convexidad, área y ángulos razonables de un cuadrilátero candidato."""
    rect = order_points(pts)
    contour = rect.reshape(-1, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(contour):
        return False, rect, 0.0

    area = float(cv2.contourArea(contour))
    if area < min_area_ratio * total_area or area > 0.99 * total_area:
        return False, rect, 0.0

    angles = _compute_quad_angles(rect)
    if any(a < 45.0 or a > 135.0 for a in angles):
        return False, rect, 0.0

    w_top = float(np.linalg.norm(rect[1] - rect[0]))
    w_bot = float(np.linalg.norm(rect[2] - rect[3]))
    h_left = float(np.linalg.norm(rect[3] - rect[0]))
    h_right = float(np.linalg.norm(rect[2] - rect[1]))

    if min(w_top, w_bot, h_left, h_right) < 20.0:
        return False, rect, 0.0

    w_ratio = max(w_top, w_bot) / max(1.0, min(w_top, w_bot))
    h_ratio = max(h_left, h_right) / max(1.0, min(h_left, h_right))
    if w_ratio > 2.5 or h_ratio > 2.5:
        return False, rect, 0.0

    return True, rect, area


def _score_quad(
    rect: np.ndarray,
    area: float,
    gx_list: list[np.ndarray],
    gy_list: list[np.ndarray],
    grad_mag: np.ndarray,
    lab_smooth: np.ndarray,
    img_w: int,
    img_h: int
) -> float:
    """
    Evalúa la calidad de un cuadrilátero candidato usando:
    1. Coherencia direccional de gradiente en cada lado:
       proyecta el gradiente (gx, gy) sobre la normal del lado y verifica que su signo
       sea consistente a lo largo del borde (rechaza líneas falsas sobre texturas/manteles).
    2. Cobertura real del borde sobre el gradiente máximo.
    3. Contraste interior vs exterior en espacio CIE LAB.
    4. Regularidad geométrica y área proporcional.
    """
    total_area = float(img_w * img_h)
    gh, gw = grad_mag.shape[:2]

    side_scores = []
    side_covs = []
    border_snapped_sides = 0

    for i in range(4):
        p1 = rect[i]
        p2 = rect[(i + 1) % 4]
        vec = p2 - p1
        length = float(np.linalg.norm(vec))
        if length < 10.0:
            return -1.0

        # Normal apuntando hacia el interior/exterior (orientación consistente en polígono horario)
        normal = np.array([-vec[1] / length, vec[0] / length], dtype=np.float32)

        near_border = (
            (p1[0] <= 4 and p2[0] <= 4) or
            (p1[0] >= img_w - 5 and p2[0] >= img_w - 5) or
            (p1[1] <= 4 and p2[1] <= 4) or
            (p1[1] >= img_h - 5 and p2[1] >= img_h - 5)
        )
        if near_border:
            border_snapped_sides += 1

        ts = np.linspace(0.08, 0.92, 32)
        best_signed_per_ch = [[] for _ in gx_list]
        mags = []

        for t in ts:
            pt = p1 + t * vec
            best_m = 0.0
            best_off = 0
            for offset in (-3, -1, 0, 1, 3):
                sx = int(round(pt[0] + offset * normal[0]))
                sy = int(round(pt[1] + offset * normal[1]))
                if 0 <= sx < gw and 0 <= sy < gh:
                    m = float(grad_mag[sy, sx])
                    if m > best_m:
                        best_m = m
                        best_off = offset
            mags.append(best_m)

            sx = int(np.clip(round(pt[0] + best_off * normal[0]), 0, gw - 1))
            sy = int(np.clip(round(pt[1] + best_off * normal[1]), 0, gh - 1))
            for ch_idx, (gx, gy) in enumerate(zip(gx_list, gy_list)):
                dot = float(gx[sy, sx]) * normal[0] + float(gy[sy, sx]) * normal[1]
                best_signed_per_ch[ch_idx].append(dot)

        # Coherencia direccional: mejor canal donde la transición claro<->oscuro es consistente
        best_dir_score = 0.0
        for dots in best_signed_per_ch:
            arr_d = np.array(dots, dtype=np.float32)
            abs_mean = float(np.mean(np.abs(arr_d)))
            coh = abs(float(np.mean(arr_d))) / max(abs_mean, 1e-4)
            dir_s = abs_mean * (0.35 + 0.65 * coh)
            if dir_s > best_dir_score:
                best_dir_score = dir_s

        arr_m = np.array(mags, dtype=np.float32)
        side_cov = float(np.mean(arr_m > 0.16))
        side_val = min(1.0, best_dir_score)

        if near_border and side_val < 0.20:
            side_val *= 0.25
            side_cov *= 0.25

        side_scores.append(side_val)
        side_covs.append(side_cov)

    mean_dir = float(np.mean(side_scores))
    min_dir = float(np.min(side_scores))
    mean_cov = float(np.mean(side_covs))
    min_cov = float(np.min(side_covs))

    angles = _compute_quad_angles(rect)
    angle_err = float(np.mean([abs(a - 90.0) for a in angles])) / 45.0
    angle_score = max(0.0, 1.0 - angle_err)

    # Contraste interior vs exterior en LAB
    mask_in = np.zeros((gh, gw), dtype=np.uint8)
    cv2.fillPoly(mask_in, [rect.astype(np.int32)], 255)
    k_band = max(9, int(min(img_w, img_h) * 0.03) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_band, k_band))
    mask_dil = cv2.dilate(mask_in, kernel)
    mask_out = cv2.subtract(mask_dil, mask_in)
    mask_core = cv2.erode(mask_in, kernel)

    contrast_score = 0.0
    in_pixels = lab_smooth[mask_core > 0] if np.any(mask_core > 0) else lab_smooth[mask_in > 0]
    out_pixels = lab_smooth[mask_out > 0]
    if len(in_pixels) > 50 and len(out_pixels) > 50:
        in_med = np.median(in_pixels.astype(np.float32), axis=0)
        out_med = np.median(out_pixels.astype(np.float32), axis=0)
        lab_diff = float(np.linalg.norm(in_med - out_med))
        contrast_score = min(1.0, lab_diff / 45.0)

    area_ratio = area / total_area
    area_score = min(1.0, area_ratio / 0.55) if area_ratio < 0.88 else 1.0 - (area_ratio - 0.88) * 2.5

    # Consistencia del interior justo dentro de cada uno de los 4 lados frente al centro del documento
    # (penaliza cuadriláteros que engloban tanto mesa/fondo como documento)
    center_pt = rect.mean(axis=0)
    consistency_scores = []
    if len(in_pixels) > 50:
        core_med = np.median(in_pixels.astype(np.float32), axis=0)
        for i in range(4):
            p1 = rect[i]
            p2 = rect[(i + 1) % 4]
            side_samples = []
            for t in np.linspace(0.15, 0.85, 12):
                edge_pt = p1 + t * (p2 - p1)
                # 12% hacia el centro del polígono
                in_pt = edge_pt + 0.12 * (center_pt - edge_pt)
                sx = int(np.clip(round(in_pt[0]), 0, gw - 1))
                sy = int(np.clip(round(in_pt[1]), 0, gh - 1))
                side_samples.append(lab_smooth[sy, sx].astype(np.float32))
            side_med = np.median(np.array(side_samples), axis=0)
            diff_core = float(np.linalg.norm(side_med - core_med))
            consistency_scores.append(max(0.0, 1.0 - diff_core / 55.0))
    interior_consistency = float(np.min(consistency_scores)) if consistency_scores else 0.5

    frame_penalty = 0.0
    if border_snapped_sides >= 3 and min_dir < 0.16:
        frame_penalty = 0.70
    elif border_snapped_sides >= 2 and min_dir < 0.10:
        frame_penalty = 0.35

    score = (
        0.28 * mean_dir +
        0.18 * min_dir +
        0.16 * mean_cov +
        0.10 * min_cov +
        0.12 * interior_consistency +
        0.08 * area_score +
        0.04 * contrast_score +
        0.04 * angle_score -
        frame_penalty
    )
    return float(score)


def _fit_quad_to_contour_huber(contour: np.ndarray, approx_pts: np.ndarray, pad: float) -> np.ndarray | None:
    """
    Ajusta 4 rectas robustas (distancia Huber) a los puntos del contorno asignados a cada lado
    de un cuadrilátero aproximado, ignorando protuberancias aisladas (clips, cordones, motas).
    """
    pts = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) < 16:
        return None
    q = order_points(approx_pts + pad)
    sides = [(q[i], q[(i + 1) % 4]) for i in range(4)]

    # Calcular distancia de cada punto del contorno a cada uno de los 4 segmentos
    dists = np.zeros((len(pts), 4), dtype=np.float32)
    for idx, (a, b) in enumerate(sides):
        ab = b - a
        ab_len2 = float(np.dot(ab, ab))
        if ab_len2 < 1e-4:
            return None
        t = np.clip(np.dot(pts - a, ab) / ab_len2, 0.0, 1.0)
        proj = a + np.outer(t, ab)
        dists[:, idx] = np.linalg.norm(pts - proj, axis=1)

    assign = np.argmin(dists, axis=1)
    fitted_lines = []
    for idx in range(4):
        side_pts = pts[assign == idx]
        if len(side_pts) < 4:
            return None
        vx, vy, x0, y0 = cv2.fitLine(side_pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        # Recta normalizada: (-vy)*x + vx*y + (vy*x0 - vx*y0) = 0
        a_l = float(-vy)
        b_l = float(vx)
        c_l = float(vy * x0 - vx * y0)
        fitted_lines.append((a_l, b_l, c_l))

    corners = []
    for i in range(4):
        pt = _intersect_lines(fitted_lines[i], fitted_lines[(i + 1) % 4])
        if pt is None:
            return None
        corners.append(pt - pad)
    return np.array(corners, dtype=np.float32)


def _extract_quads_from_mask(mask: np.ndarray, total_area: float, pad: int = 12) -> list[np.ndarray]:
    """Extrae cuadriláteros candidatos (sobre contorno directo, convexHull y ajuste Huber) de una máscara."""
    quads = []
    padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < 0.12 * total_area or area > 0.99 * total_area:
            continue

        peri_c = cv2.arcLength(c, True)
        if peri_c >= 40:
            for eps in np.linspace(0.015, 0.085, 15):
                ap = cv2.approxPolyDP(c, eps * peri_c, True)
                if len(ap) == 4 and cv2.isContourConvex(ap):
                    raw_q = ap.reshape(4, 2).astype(np.float32) - float(pad)
                    quads.append(raw_q)
                    huber_q = _fit_quad_to_contour_huber(c, raw_q, float(pad))
                    if huber_q is not None:
                        quads.append(huber_q)
                    break

        hull = cv2.convexHull(c)
        peri_h = cv2.arcLength(hull, True)
        if peri_h >= 40:
            for eps in np.linspace(0.015, 0.085, 15):
                ap = cv2.approxPolyDP(hull, eps * peri_h, True)
                if len(ap) == 4 and cv2.isContourConvex(ap):
                    raw_q = ap.reshape(4, 2).astype(np.float32) - float(pad)
                    quads.append(raw_q)
                    huber_q = _fit_quad_to_contour_huber(c, raw_q, float(pad))
                    if huber_q is not None:
                        quads.append(huber_q)
                    break

        for shape_src in (c, hull):
            rect = cv2.minAreaRect(shape_src)
            box = cv2.boxPoints(rect).astype(np.float32) - float(pad)
            quads.append(box)

    return quads


def _intersect_lines(line1: tuple[float, float, float], line2: tuple[float, float, float]) -> np.ndarray | None:
    """Interseca dos rectas en forma normal a*x + b*y + c = 0."""
    a1, b1, c1 = line1
    a2, b2, c2 = line2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return np.array([x, y], dtype=np.float32)


def _hough_quad_candidates(edges: np.ndarray, sw: int, sh: int) -> list[np.ndarray]:
    """
    Detecta rectas dominantes con HoughLinesP, las agrupa en 2 familias ortogonales
    y elige los dos picos de mayor soporte acumulado (evitando líneas atípicas de textura).
    """
    min_len = max(35, int(min(sw, sh) * 0.20))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=45, minLineLength=min_len, maxLineGap=22)
    if lines is None or len(lines) < 4:
        return []

    segments = []
    for l in lines:
        x1, y1, x2, y2 = [float(v) for v in np.asarray(l).ravel()[:4]]
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length < min_len:
            continue
        ang = float(np.arctan2(dy, dx)) % np.pi
        nx, ny = -dy / length, dx / length
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        c = -(nx * mx + ny * my)
        segments.append((ang, length, mx, my, (nx, ny, c)))

    if len(segments) < 4:
        return []

    feats = np.array([[np.cos(2 * s[0]), np.sin(2 * s[0])] for s in segments], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01)
    _, labels, centers = cv2.kmeans(feats, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)

    if float(np.dot(centers[0], centers[1])) > 0.25:
        return []

    fam0 = [segments[i] for i in range(len(segments)) if labels[i][0] == 0]
    fam1 = [segments[i] for i in range(len(segments)) if labels[i][0] == 1]
    if len(fam0) < 2 or len(fam1) < 2:
        return []

    def pick_two_strong_peaks(fam, axis_span):
        vx = sum(s[1] * np.cos(2 * s[0]) for s in fam)
        vy = sum(s[1] * np.sin(2 * s[0]) for s in fam)
        mean_ang = 0.5 * np.arctan2(vy, vx)
        nx, ny = -np.sin(mean_ang), np.cos(mean_ang)

        # Agrupar segmentos en clústeres paralelos por su proyección normal (bin = 14 px)
        projs = [(nx * s[2] + ny * s[3], s) for s in fam]
        clusters: list[tuple[float, float, tuple]] = []  # (proj_mean, total_len, best_seg)
        projs.sort(key=lambda item: item[0])

        tol_cluster = max(12.0, axis_span * 0.03)
        curr_items = [projs[0]]
        for p, s in projs[1:]:
            if p - curr_items[-1][0] <= tol_cluster:
                curr_items.append((p, s))
            else:
                tot_l = sum(it[1][1] for it in curr_items)
                p_avg = sum(it[0] * it[1][1] for it in curr_items) / tot_l
                best_s = max(curr_items, key=lambda it: it[1][1])[1]
                clusters.append((p_avg, tot_l, best_s))
                curr_items = [(p, s)]
        tot_l = sum(it[1][1] for it in curr_items)
        p_avg = sum(it[0] * it[1][1] for it in curr_items) / tot_l
        best_s = max(curr_items, key=lambda it: it[1][1])[1]
        clusters.append((p_avg, tot_l, best_s))

        if len(clusters) < 2:
            return None

        # Elegir hasta los 3 pares de clústeres más fuertes con separación mínima >= 22%
        pairs = []
        min_sep = 0.22 * axis_span
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                sep = abs(clusters[j][0] - clusters[i][0])
                if sep >= min_sep:
                    pair_sc = (clusters[i][1] + clusters[j][1]) * (0.7 + 0.3 * min(1.0, sep / (0.65 * axis_span)))
                    pairs.append((pair_sc, (clusters[i][2][4], clusters[j][2][4])))
        pairs.sort(key=lambda item: item[0], reverse=True)
        return [p[1] for p in pairs[:2]]

    span = float(min(sw, sh))
    pairs0 = pick_two_strong_peaks(fam0, span)
    pairs1 = pick_two_strong_peaks(fam1, span)
    if not pairs0 or not pairs1:
        return []

    out_quads = []
    for pair0 in pairs0:
        for pair1 in pairs1:
            pts = []
            valid = True
            for l0 in pair0:
                for l1 in pair1:
                    pt = _intersect_lines(l0, l1)
                    if pt is None:
                        valid = False
                        break
                    if pt[0] < -0.12 * sw or pt[0] > 1.12 * sw or pt[1] < -0.12 * sh or pt[1] > 1.12 * sh:
                        valid = False
                        break
                    pt[0] = np.clip(pt[0], 0.0, float(sw - 1))
                    pt[1] = np.clip(pt[1], 0.0, float(sh - 1))
                    pts.append(pt)
                if not valid:
                    break
            if valid and len(pts) == 4:
                out_quads.append(np.array(pts, dtype=np.float32))

    return out_quads


def detect_document_contour(image: np.ndarray, max_eval_dim: int = 720) -> np.ndarray:
    """
    Detecta automáticamente los 4 vértices del documento en la fotografía.
    Combina múltiples pistas complementarias sin salida temprana codiciosa:
    1. Suavizado preservador de bordes (Bilateral + Mediana) para suprimir texturas de manteles/mesas.
    2. Gradiente direccional multicanal en CIE LAB (L, a, b) para distinguir bordes reales de texturas.
    3. Segmentación por distancia cromática, saturación HSV y blancura (L - 0.65*S).
    4. Intersección de picos de rectas dominantes (HoughLinesP).
    5. Puntuación por coherencia direccional de bordes, contraste LAB y regularidad geométrica.
    """
    orig_h, orig_w = image.shape[:2]
    scale = max_eval_dim / max(orig_h, orig_w) if max(orig_h, orig_w) > max_eval_dim else 1.0

    if scale < 1.0:
        new_w, new_h = max(64, int(orig_w * scale)), max(64, int(orig_h * scale))
        small = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        small = image.copy()

    sh, sw = small.shape[:2]
    total_area = float(sw * sh)

    if len(small.shape) == 2:
        bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    elif small.shape[2] == 4:
        bgr = cv2.cvtColor(small, cv2.COLOR_BGRA2BGR)
    else:
        bgr = small

    bilat = cv2.bilateralFilter(bgr, 9, 70, 70)
    smooth1 = cv2.medianBlur(bilat, 7)
    smooth2 = cv2.medianBlur(bilat, 13)

    lab1 = cv2.cvtColor(smooth1, cv2.COLOR_BGR2LAB)
    lab2 = cv2.cvtColor(smooth2, cv2.COLOR_BGR2LAB)
    hsv1 = cv2.cvtColor(smooth1, cv2.COLOR_BGR2HSV)

    # Gradientes direccionales normalizados por canal sobre LAB suavizado
    gx_list, gy_list = [], []
    mags = []
    for ch in cv2.split(lab2):
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        p99_ch = max(float(np.percentile(mag, 99.0)), 1e-3)
        gx_list.append(gx / p99_ch)
        gy_list.append(gy / p99_ch)
        mags.append(np.clip(mag / p99_ch, 0.0, 1.0))

    grad_norm = np.maximum(np.maximum(mags[0], mags[1]), mags[2])

    candidates: list[np.ndarray] = []

    # PISTA A: Mapas de bordes multicanal (L, a, b) a 2 escalas
    combined_edges = np.zeros((sh, sw), dtype=np.uint8)
    for lab_src in (lab1, lab2):
        edge_union = np.zeros((sh, sw), dtype=np.uint8)
        for ch in cv2.split(lab_src):
            med = float(np.median(ch))
            lo = int(max(15, 0.50 * med))
            hi = int(min(220, max(60, 1.35 * med)))
            e1 = cv2.Canny(ch, lo, hi)
            e2 = cv2.Canny(ch, 30, 100)
            edge_union = cv2.bitwise_or(edge_union, cv2.bitwise_or(e1, e2))

        combined_edges = cv2.bitwise_or(combined_edges, edge_union)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed_edges = cv2.morphologyEx(edge_union, cv2.MORPH_CLOSE, k_close, iterations=2)
        candidates.extend(_extract_quads_from_mask(closed_edges, total_area))

    # PISTA B: Intersección de picos de rectas dominantes (HoughLinesP)
    strong_grad_edges = (grad_norm > 0.25).astype(np.uint8) * 255
    candidates.extend(_hough_quad_candidates(combined_edges, sw, sh))
    candidates.extend(_hough_quad_candidates(strong_grad_edges, sw, sh))

    # PISTA C: Segmentación cromática / luminancia / baja saturación
    mw = max(6, int(sw * 0.04))
    mh = max(6, int(sh * 0.04))
    border_lab = np.vstack([
        lab2[:mh, :, :].reshape(-1, 3),
        lab2[-mh:, :, :].reshape(-1, 3),
        lab2[:, :mw, :].reshape(-1, 3),
        lab2[:, -mw:, :].reshape(-1, 3),
    ]).astype(np.float32)
    bg_med = np.median(border_lab, axis=0)
    lab_dist = np.linalg.norm(lab2.astype(np.float32) - bg_med, axis=2)
    lab_dist_u8 = cv2.normalize(lab_dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    L_ch = lab2[:, :, 0].astype(np.float32)
    S_ch = hsv1[:, :, 1].astype(np.float32)
    paper_score = np.clip(L_ch - 0.65 * S_ch, 0, 255).astype(np.uint8)
    low_sat = np.clip(255.0 - S_ch, 0, 255).astype(np.uint8)

    k_open_sz = max(7, (min(sw, sh) // 55) | 1)
    k_close_sz = max(13, (min(sw, sh) // 28) | 1)
    se_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open_sz, k_open_sz))
    se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close_sz, k_close_sz))

    for feat_map in (lab_dist_u8, paper_score, lab2[:, :, 0], low_sat):
        _, otsu_m = cv2.threshold(feat_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for m in (otsu_m, cv2.bitwise_not(otsu_m)):
            cleaned = cv2.morphologyEx(m, cv2.MORPH_OPEN, se_open)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, se_close)
            candidates.extend(_extract_quads_from_mask(cleaned, total_area))

    best_rect = None
    best_score = -1e9

    for cand in candidates:
        ok, ordered, area = _is_valid_quad(cand, total_area, min_area_ratio=0.14)
        if not ok:
            continue
        sc = _score_quad(ordered, area, gx_list, gy_list, grad_norm, lab2, sw, sh)
        if sc > best_score:
            best_score = sc
            best_rect = ordered

    # PISTA D: GrabCut rápido si la confianza aún es baja (< 0.26)
    if best_rect is None or best_score < 0.26:
        try:
            gc_scale = 280.0 / max(sh, sw) if max(sh, sw) > 280 else 1.0
            gc_w, gc_h = max(48, int(sw * gc_scale)), max(48, int(sh * gc_scale))
            gc_img = cv2.resize(smooth1, (gc_w, gc_h), interpolation=cv2.INTER_AREA)
            gc_mask = np.full((gc_h, gc_w), cv2.GC_PR_BGD, dtype=np.uint8)
            bm_x, bm_y = max(3, int(gc_w * 0.03)), max(3, int(gc_h * 0.03))
            gc_mask[:bm_y, :] = cv2.GC_BGD
            gc_mask[-bm_y:, :] = cv2.GC_BGD
            gc_mask[:, :bm_x] = cv2.GC_BGD
            gc_mask[:, -bm_x:] = cv2.GC_BGD
            gc_mask[int(gc_h * 0.22):int(gc_h * 0.78), int(gc_w * 0.22):int(gc_w * 0.78)] = cv2.GC_PR_FGD

            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(gc_img, gc_mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)

            fg_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            fg_mask = cv2.resize(fg_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, se_close)
            for cand in _extract_quads_from_mask(fg_mask, total_area):
                ok, ordered, area = _is_valid_quad(cand, total_area, min_area_ratio=0.14)
                if not ok:
                    continue
                sc = _score_quad(ordered, area, gx_list, gy_list, grad_norm, lab2, sw, sh)
                if sc > best_score:
                    best_score = sc
                    best_rect = ordered
        except Exception:
            pass

    if best_rect is None or best_score < 0.08:
        m_x = orig_w * 0.02
        m_y = orig_h * 0.02
        pts = np.array([
            [m_x, m_y],
            [orig_w - m_x, m_y],
            [orig_w - m_x, orig_h - m_y],
            [m_x, orig_h - m_y]
        ], dtype=np.float32)
        return order_points(pts)

    scaled_pts = best_rect.astype(np.float32) / scale
    scaled_pts[:, 0] = np.clip(scaled_pts[:, 0], 0.0, float(orig_w - 1))
    scaled_pts[:, 1] = np.clip(scaled_pts[:, 1], 0.0, float(orig_h - 1))
    return order_points(scaled_pts)


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Aplica corrección de perspectiva (homografía) usando los 4 puntos del cuadrilátero.
    Retorna la imagen corregida con vista ortogonal de la hoja.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.hypot(br[0] - bl[0], br[1] - bl[1])
    width_b = np.hypot(tr[0] - tl[0], tr[1] - tl[1])
    max_w = max(int(width_a), int(width_b))

    height_a = np.hypot(tr[0] - br[0], tr[1] - br[1])
    height_b = np.hypot(tl[0] - bl[0], tl[1] - bl[1])
    max_h = max(int(height_a), int(height_b))

    max_w = max(max_w, 200)
    max_h = max(max_h, 200)

    dst = np.array([
        [0, 0],
        [max_w - 1, 0],
        [max_w - 1, max_h - 1],
        [0, max_h - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        image,
        M,
        (max_w, max_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    return warped
