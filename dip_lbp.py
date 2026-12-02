"""
Модуль ручной реализации алгоритма Local Binary Patterns (LBP)
для детекции состояния глаз (открыт/закрыт).

Это "метод не из коробки" курсовой работы: все операции
(билинейная интерполяция, построение LBP-кодов, uniform-таблица,
гистограмма, resize) реализованы вручную, без cv2/skimage.

Принцип: при закрытом глазе исчезает текстура радужки/ресниц,
доля "плоских" LBP-кодов (00000000 / 11111111) резко растёт,
энтропия гистограммы падает.
"""

import numpy as np


def rgb_to_gray_manual(rgb):
    """Перевод RGB -> оттенки серого по формуле BT.601 (ручная реализация)."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    return (0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)


def _bilinear(img, x, y):
    """Билинейная интерполяция значения пикселя в дробной точке (x, y)."""
    h, w = img.shape
    x = min(max(x, 0.0), w - 1.001)
    y = min(max(y, 0.0), h - 1.001)
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) +
            img[y0, x1] * fx * (1 - fy) +
            img[y1, x0] * (1 - fx) * fy +
            img[y1, x1] * fx * fy)


def lbp_code_at(img, cx, cy, P=8, R=1.0):
    """
    Вычисляет LBP-код пикселя (cx, cy).

    Args:
        img: изображение в градациях серого.
        cx, cy: координаты центрального пикселя.
        P: число точек на окружности.
        R: радиус окружности.
    Returns:
        Целое число 0..2^P-1.
    """
    center = img[int(round(cy)), int(round(cx))]
    bits = 0
    for k in range(P):
        ang = 2.0 * np.pi * k / P
        nx = cx + R * np.sin(ang)
        ny = cy - R * np.cos(ang)
        if _bilinear(img, nx, ny) >= center:
            bits |= (1 << k)
    return bits


def _is_uniform(code, P=8):
    """Проверяет, является ли LBP-код uniform (<=2 переключений бит)."""
    trans = 0
    for k in range(P):
        a = (code >> k) & 1
        b = (code >> ((k + 1) % P)) & 1
        if a != b:
            trans += 1
    return trans <= 2


def build_uniform_map(P=8):
    """
    Строит таблицу отображения всех 2^P кодов в uniform-индексы.
    Не-uniform коды маппятся в последний бин.
    Returns: (table, n_bins). Для P=8: n_bins=59.
    """
    n_bins = P * (P - 1) + 3
    table = np.full(1 << P, n_bins - 1, dtype=np.int32)
    idx = 0
    for code in range(1 << P):
        if _is_uniform(code, P):
            table[code] = idx
            idx += 1
    return table, n_bins


_TABLE, N_BINS = build_uniform_map()


def lbp_image_uniform(img, P=8, R=1.0):
    """Строит uniform-LBP карту изображения (ручной цикл)."""
    h, w = img.shape
    out = np.full((h, w), N_BINS - 1, dtype=np.int32)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            out[y, x] = _TABLE[lbp_code_at(img, x, y, P, R)]
    return out


def lbp_hist_uniform(img):
    """Нормированная гистограмма uniform-LBP кодов изображения."""
    m = lbp_image_uniform(img)
    hist = np.bincount(m.ravel(), minlength=N_BINS).astype(np.float64)
    return hist / max(1, hist.sum())


def resize_bilinear_manual(img, nh, nw):
    """Ручной bilinear resize изображения к размеру (nh, nw)."""
    h, w = img.shape
    out = np.zeros((nh, nw), dtype=np.float32)
    for i in range(nh):
        y = (i + 0.5) * h / nh - 0.5
        for j in range(nw):
            x = (j + 0.5) * w / nw - 0.5
            out[i, j] = _bilinear(img, x, y)
    return np.clip(out, 0, 255).astype(np.uint8)


# Индексы MediaPipe FaceMesh для контуров глаз
LEFT_EYE_IDX = [33, 246, 161, 160, 159, 158, 157, 173,
                133, 155, 154, 153, 145, 144, 163]
RIGHT_EYE_IDX = [362, 398, 384, 385, 386, 387, 388, 466,
                 263, 249, 390, 373, 374, 375]


def _eye_box(landmarks, idxs, h, w, pad=0.25):
    """Вычисляет bounding box вокруг глаза с отступом pad."""
    xs = [landmarks[i].x * w for i in idxs]
    ys = [landmarks[i].y * h for i in idxs]
    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2
    s = max(max(xs) - min(xs), max(ys) - min(ys)) * (1 + pad)
    return (int(cx - s / 2), int(cy - s / 2),
            int(cx + s / 2), int(cy + s / 2))


def _patch_features(gray, box, size=32):
    """
    Извлекает признаки LBP для патча глаза:
    - hist: нормированная uniform-LBP гистограмма (59 бинов);
    - flat: доля "плоских" кодов (бин 0 + последний uniform);
    - entropy: энтропия Шеннона гистограммы.
    """
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(gray.shape[1], x1), min(gray.shape[0], y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    patch = resize_bilinear_manual(gray[y0:y1, x0:x1], size, size)
    hist = lbp_hist_uniform(patch)
    flat = hist[0] + hist[N_BINS - 2]
    ent = -sum(p * np.log2(p) for p in hist if p > 0)
    return dict(hist=hist, flat=float(flat), entropy=float(ent),
                mean=float(patch.mean()), patch=patch, box=box)


def eye_state(feat, T_flat=0.55, T_ent=3.2):
    """
    Классифицирует состояние глаза по признакам LBP.

    Args:
        feat: словарь признаков от _patch_features.
        T_flat: порог доли плоских кодов.
        T_ent: порог энтропии.
    Returns:
        "CLOSED" если flat > T_flat И entropy < T_ent, иначе "OPEN".
    """
    if feat is None:
        return "UNKNOWN"
    return "CLOSED" if (feat["flat"] > T_flat and
                        feat["entropy"] < T_ent) else "OPEN"


def analyze_eyes(gray, landmarks):
    """
    Анализирует оба глаза и возвращает словарь:
    - left/right: признаки патчей;
    - state_left/state_right: OPEN/CLOSED;
    - asym: асимметрия flat между глазами.
    """
    h, w = gray.shape
    fL = _patch_features(gray, _eye_box(landmarks, LEFT_EYE_IDX, h, w))
    fR = _patch_features(gray, _eye_box(landmarks, RIGHT_EYE_IDX, h, w))
    sL, sR = eye_state(fL), eye_state(fR)
    asym = abs(fL["flat"] - fR["flat"]) if (fL and fR) else 0.0
    return dict(left=fL, right=fR, state_left=sL, state_right=sR,
                asym=float(asym))