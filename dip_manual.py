"""
Модуль ручной реализации алгоритмов цветовой сегментации
и маркировки связных компонент.

- RGB -> YCbCr по формулам BT.601;
- пороговая бинаризация по диапазонам Cb/Cr (кожа);
- морфологические операторы (открытие/закрытие) без cv2;
- маркировка связных компонент через union-find;
- ручной downscale кадра;
- порог Оцу (используется как адаптивный порог освещения).

Изменения относительно предыдущей версии:
- otsu_threshold_manual теперь реально используется (адаптивный порог яркости);
- добавлен хелпер is_dark_frame() на базе Оцу;
- без изменений в остальных алгоритмах.
"""

import numpy as np


def rgb_to_ycbcr_manual(rgb):
    """Перевод RGB -> YCbCr по стандарту BT.601 (ручная реализация)."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    y  = 0.299   * r + 0.587   * g + 0.114   * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.dstack([y, cb, cr])


def skin_mask_manual(rgb):
    """Бинарная маска кожи по диапазонам Cb/Cr в YCbCr."""
    ycbcr = rgb_to_ycbcr_manual(rgb)
    cb, cr = ycbcr[..., 1], ycbcr[..., 2]
    return ((cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)).astype(np.uint8)


def otsu_threshold_manual(gray):
    """Порог Оцу для бинаризации (ручная реализация, тема 20 из списка препода)."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    sum_all = np.dot(np.arange(256), hist)
    sum_bg, w_bg, best_t, best_var = 0.0, 0, 0, -1.0
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += t * hist[t]
        var = w_bg * w_fg * (sum_bg / w_bg - (sum_all - sum_bg) / w_fg) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def is_dark_frame(gray, absolute_floor=40):
    """
    Адаптивная проверка «слишком тёмный кадр» на базе Оцу.
    Кадр считается тёмным, если порог Оцу ниже absolute_floor
    (то есть основная масса пикселей — в тёмном диапазоне).
    """
    t = otsu_threshold_manual(gray)
    return t < absolute_floor


def erode_manual(mask, k=3):
    """Ручная эрозия бинарного изображения квадратным ядром k×k."""
    p = np.pad(mask, k // 2, mode='constant', constant_values=0)
    out = np.ones_like(mask)
    for dy in range(k):
        for dx in range(k):
            out &= p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    return out


def dilate_manual(mask, k=3):
    """Ручная дилатация бинарного изображения квадратным ядром k×k."""
    p = np.pad(mask, k // 2, mode='constant', constant_values=0)
    out = np.zeros_like(mask)
    for dy in range(k):
        for dx in range(k):
            out |= p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    return out


def opening_manual(mask, k=3):
    """Морфологическое открытие (эрозия -> дилатация)."""
    return dilate_manual(erode_manual(mask, k), k)


def closing_manual(mask, k=5):
    """Морфологическое закрытие (дилатация -> эрозия)."""
    return erode_manual(dilate_manual(mask, k), k)


def connected_components_manual(mask):
    """
    Маркировка связных компонент бинарного изображения
    двухпроходным алгоритмом с union-find (тема 21 из списка препода).

    Returns:
        (labels, comps) — матрица меток и список компонент
        (label, area, cx, cy, bbox).
    """
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent = [0]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    next_label = 1
    for y in range(h):
        for x in range(w):
            if mask[y, x] == 0:
                continue
            nb = []
            if y > 0:
                if x > 0 and mask[y - 1, x - 1]:
                    nb.append(labels[y - 1, x - 1])
                if mask[y - 1, x]:
                    nb.append(labels[y - 1, x])
                if x < w - 1 and mask[y - 1, x + 1]:
                    nb.append(labels[y - 1, x + 1])
            if x > 0 and mask[y, x - 1]:
                nb.append(labels[y, x - 1])
            nb = [n for n in nb if n > 0]
            if not nb:
                labels[y, x] = next_label
                parent.append(next_label)
                next_label += 1
            else:
                m = min(nb)
                labels[y, x] = m
                for n in nb:
                    union(m, n)

    remap, stats = {}, {}
    for y in range(h):
        for x in range(w):
            l = labels[y, x]
            if l == 0:
                continue
            r = find(l)
            if r not in remap:
                remap[r] = len(remap) + 1
            ll = remap[r]
            labels[y, x] = ll
            s = stats.setdefault(ll, [0, 0, 0, x, x, y, y])
            s[0] += 1
            s[1] += x
            s[2] += y
            s[3] = min(s[3], x)
            s[4] = max(s[4], x)
            s[5] = min(s[5], y)
            s[6] = max(s[6], y)

    comps = [
        (ll, a, sx / a, sy / a, (x0, y0, x1, y1))
        for ll, (a, sx, sy, x0, x1, y0, y1) in stats.items()
    ]
    return labels, comps


def downscale_manual(img, f):
    """Ручное уменьшение изображения в f раз (усреднение блоков f×f)."""
    h, w = img.shape[:2]
    nh, nw = h // f, w // f
    out = np.zeros((nh, nw) + img.shape[2:], dtype=np.float32)
    for i in range(f):
        for j in range(f):
            out += img[i::f, j::f][:nh, :nw].astype(np.float32)
    return (out / (f * f)).astype(np.uint8)


def analyze_face_presence(rgb_small):
    """
    Анализирует присутствие лица через цветовую сегментацию.

    Returns:
        (ratio, center, bbox) — доля кадра, центр кожного пятна,
        bounding box (x0, y0, x1, y1) в координатах rgb_small.
    """
    mask = skin_mask_manual(rgb_small)
    mask = closing_manual(opening_manual(mask, 3), 5)
    _, comps = connected_components_manual(mask)
    if not comps:
        return 0.0, None, None
    _, area, cx, cy, bbox = max(comps, key=lambda c: c[1])
    ratio = area / (rgb_small.shape[0] * rgb_small.shape[1])
    return ratio, (cx, cy), bbox

# """
# Модуль ручной реализации алгоритмов цветовой сегментации
# и маркировки связных компонент.

# - RGB -> YCbCr по формулам BT.601;
# - пороговая бинаризация по диапазонам Cb/Cr (кожа);
# - морфологические операторы (открытие/закрытие) без cv2;
# - маркировка связных компонент через union-find;
# - ручной downscale кадра.

# """

# import numpy as np


# def rgb_to_ycbcr_manual(rgb):
#     """Перевод RGB -> YCbCr по стандарту BT.601 (ручная реализация)."""
#     r = rgb[..., 0].astype(np.float32)
#     g = rgb[..., 1].astype(np.float32)
#     b = rgb[..., 2].astype(np.float32)
#     y  = 0.299   * r + 0.587   * g + 0.114   * b
#     cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
#     cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
#     return np.dstack([y, cb, cr])


# def skin_mask_manual(rgb):
#     """Бинарная маска кожи по диапазонам Cb/Cr в YCbCr."""
#     ycbcr = rgb_to_ycbcr_manual(rgb)
#     cb, cr = ycbcr[..., 1], ycbcr[..., 2]
#     return ((cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)).astype(np.uint8)


# def otsu_threshold_manual(gray):
#     """Порог Оцу для бинаризации (ручная реализация, тема 20 из списка препода)."""
#     hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
#     total = gray.size
#     sum_all = np.dot(np.arange(256), hist)
#     sum_bg, w_bg, best_t, best_var = 0.0, 0, 0, -1.0
#     for t in range(256):
#         w_bg += hist[t]
#         if w_bg == 0:
#             continue
#         w_fg = total - w_bg
#         if w_fg == 0:
#             break
#         sum_bg += t * hist[t]
#         var = w_bg * w_fg * (sum_bg / w_bg - (sum_all - sum_bg) / w_fg) ** 2
#         if var > best_var:
#             best_var, best_t = var, t
#     return best_t


# def erode_manual(mask, k=3):
#     """Ручная эрозия бинарного изображения квадратным ядром k×k."""
#     p = np.pad(mask, k // 2, mode='constant', constant_values=0)
#     out = np.ones_like(mask)
#     for dy in range(k):
#         for dx in range(k):
#             out &= p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
#     return out


# def dilate_manual(mask, k=3):
#     """Ручная дилатация бинарного изображения квадратным ядром k×k."""
#     p = np.pad(mask, k // 2, mode='constant', constant_values=0)
#     out = np.zeros_like(mask)
#     for dy in range(k):
#         for dx in range(k):
#             out |= p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
#     return out


# def opening_manual(mask, k=3):
#     """Морфологическое открытие (эрозия -> дилатация)."""
#     return dilate_manual(erode_manual(mask, k), k)


# def closing_manual(mask, k=5):
#     """Морфологическое закрытие (дилатация -> эрозия)."""
#     return erode_manual(dilate_manual(mask, k), k)


# def connected_components_manual(mask):
#     """
#     Маркировка связных компонент бинарного изображения
#     двухпроходным алгоритмом с union-find (тема 21 из списка препода).

#     Returns:
#         (labels, comps) — матрица меток и список компонент
#         (label, area, cx, cy, bbox).
#     """
#     h, w = mask.shape
#     labels = np.zeros((h, w), dtype=np.int32)
#     parent = [0]

#     def find(x):
#         while parent[x] != x:
#             parent[x] = parent[parent[x]]
#             x = parent[x]
#         return x

#     def union(a, b):
#         ra, rb = find(a), find(b)
#         if ra != rb:
#             parent[max(ra, rb)] = min(ra, rb)

#     next_label = 1
#     for y in range(h):
#         for x in range(w):
#             if mask[y, x] == 0:
#                 continue
#             nb = []
#             if y > 0:
#                 if x > 0 and mask[y - 1, x - 1]:
#                     nb.append(labels[y - 1, x - 1])
#                 if mask[y - 1, x]:
#                     nb.append(labels[y - 1, x])
#                 if x < w - 1 and mask[y - 1, x + 1]:
#                     nb.append(labels[y - 1, x + 1])
#             if x > 0 and mask[y, x - 1]:
#                 nb.append(labels[y, x - 1])
#             nb = [n for n in nb if n > 0]
#             if not nb:
#                 labels[y, x] = next_label
#                 parent.append(next_label)
#                 next_label += 1
#             else:
#                 m = min(nb)
#                 labels[y, x] = m
#                 for n in nb:
#                     union(m, n)

#     remap, stats = {}, {}
#     for y in range(h):
#         for x in range(w):
#             l = labels[y, x]
#             if l == 0:
#                 continue
#             r = find(l)
#             if r not in remap:
#                 remap[r] = len(remap) + 1
#             ll = remap[r]
#             labels[y, x] = ll
#             s = stats.setdefault(ll, [0, 0, 0, x, x, y, y])
#             s[0] += 1
#             s[1] += x
#             s[2] += y
#             s[3] = min(s[3], x)
#             s[4] = max(s[4], x)
#             s[5] = min(s[5], y)
#             s[6] = max(s[6], y)

#     comps = [
#         (ll, a, sx / a, sy / a, (x0, y0, x1, y1))
#         for ll, (a, sx, sy, x0, x1, y0, y1) in stats.items()
#     ]
#     return labels, comps


# def downscale_manual(img, f):
#     """Ручное уменьшение изображения в f раз (усреднение блоков f×f)."""
#     h, w = img.shape[:2]
#     nh, nw = h // f, w // f
#     out = np.zeros((nh, nw) + img.shape[2:], dtype=np.float32)
#     for i in range(f):
#         for j in range(f):
#             out += img[i::f, j::f][:nh, :nw].astype(np.float32)
#     return (out / (f * f)).astype(np.uint8)


# def analyze_face_presence(rgb_small):
#     """
#     Анализирует присутствие лица через цветовую сегментацию.

#     Returns:
#         (ratio, center, bbox) — доля кадра, центр кожного пятна,
#         bounding box (x0, y0, x1, y1) в координатах rgb_small.
#     """
#     mask = skin_mask_manual(rgb_small)
#     mask = closing_manual(opening_manual(mask, 3), 5)
#     _, comps = connected_components_manual(mask)
#     if not comps:
#         return 0.0, None, None
#     _, area, cx, cy, bbox = max(comps, key=lambda c: c[1])
#     ratio = area / (rgb_small.shape[0] * rgb_small.shape[1])
#     return ratio, (cx, cy), bbox