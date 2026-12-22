"""Texture-first image feature extraction using only Pillow + NumPy.

Feature layout (total 635 dims):
  lbp_r1   0:59    uniform LBP histogram, radius 1 (texture, fine)
  lbp_r2  59:118   uniform LBP histogram, radius 2 (texture, coarse)
  hog    118:262   gradient-orientation histogram, 4x4 cells x 9 bins (texture/edges)
  color  262:379   HSV joint H-S histogram + V histogram + RGB moments (color)
  layout 379:635   16x16 mean-subtracted luminance map (spatial structure)
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

TARGET_SIZE = 256

LAYOUT = {
    "lbp_r1": (0, 59),
    "lbp_r2": (59, 118),
    "hog": (118, 262),
    "color": (262, 379),
    "layout": (379, 635),
}
DIM = 635

# Default weights: texture/structure 80%, colour 20%
DEFAULT_WEIGHTS = {
    "lbp_r1": 0.22,
    "lbp_r2": 0.22,
    "hog": 0.16,
    "color": 0.20,
    "layout": 0.20,
}


def _uniform_lbp_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.int32)
    idx = 0
    for pattern in range(256):
        bits = [(pattern >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            table[pattern] = idx
            idx += 1
        else:
            table[pattern] = 58
    return table


_UNIFORM_LBP = _uniform_lbp_table()


def _bilinear_sample(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    h, w = img.shape
    y = np.arange(h, dtype=np.float32)[:, None] + dy
    x = np.arange(w, dtype=np.float32)[None, :] + dx
    y0 = np.clip(np.floor(y).astype(np.int32), 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(np.floor(x).astype(np.int32), 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wy = (y - np.floor(y)).astype(np.float32)
    wx = (x - np.floor(x)).astype(np.float32)
    return (
        img[y0, x0] * (1 - wy) * (1 - wx)
        + img[y1, x0] * wy * (1 - wx)
        + img[y0, x1] * (1 - wy) * wx
        + img[y1, x1] * wy * wx
    )


def lbp_features(gray: np.ndarray, radius: int) -> np.ndarray:
    """Circular uniform LBP histogram (59 bins), L1-normalized."""
    h, w = gray.shape
    angles = 2 * np.pi * np.arange(8) / 8
    codes = np.zeros((h, w), dtype=np.uint8)
    g = gray.astype(np.float32)
    for i, (dy, dx) in enumerate(zip(-radius * np.sin(angles), radius * np.cos(angles))):
        neighbours = _bilinear_sample(g, float(dy), float(dx))
        codes |= ((neighbours > g).astype(np.uint8) << i)
    m = radius + 1
    if 2 * m < h and 2 * m < w:
        codes = codes[m : h - m, m : w - m]
    hist = np.bincount(_UNIFORM_LBP[codes].ravel(), minlength=59).astype(np.float32)
    return hist / (hist.sum() + 1e-8)


def hog_features(gray: np.ndarray, cells: int = 4, bins: int = 9) -> np.ndarray:
    """Gradient-orientation histogram per cell, globally L2-normalized."""
    g = gray.astype(np.float32)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * bins
    h, w = g.shape
    ch, cw = h // cells, w // cells
    parts = []
    for cy in range(cells):
        for cx in range(cells):
            m = mag[cy * ch : (cy + 1) * ch, cx * cw : (cx + 1) * cw]
            a = ang[cy * ch : (cy + 1) * ch, cx * cw : (cx + 1) * cw]
            hist = np.bincount(
                np.clip(a.ravel().astype(np.int32), 0, bins - 1),
                weights=m.ravel(),
                minlength=bins,
            )
            parts.append(hist.astype(np.float32))
    v = np.concatenate(parts)
    return v / (np.linalg.norm(v) + 1e-8)


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.max(rgb, axis=2)
    mn = np.min(rgb, axis=2)
    d = mx - mn
    h = np.zeros_like(mx)
    mask = d > 1e-6
    r_max = mask & (mx == r)
    g_max = mask & (mx == g) & ~r_max
    b_max = mask & ~r_max & ~g_max
    h[r_max] = ((g[r_max] - b[r_max]) / d[r_max]) % 6
    h[g_max] = (b[g_max] - r[g_max]) / d[g_max] + 2
    h[b_max] = (r[b_max] - g[b_max]) / d[b_max] + 4
    h = (h * 60) % 360
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    return np.stack([h, s, mx], axis=2)


def color_features(rgb: np.ndarray, h_bins: int = 18, s_bins: int = 6, v_bins: int = 3) -> np.ndarray:
    """HSV joint H-S histogram + V histogram + RGB mean/std moments."""
    hsv = _rgb_to_hsv(rgb)
    hi = np.clip((hsv[..., 0] / 360 * h_bins).astype(np.int32), 0, h_bins - 1)
    si = np.clip((hsv[..., 1] * s_bins).astype(np.int32), 0, s_bins - 1)
    vi = np.clip((hsv[..., 2] * v_bins).astype(np.int32), 0, v_bins - 1)
    hs = np.bincount((hi * s_bins + si).ravel(), minlength=h_bins * s_bins).astype(np.float32)
    hs /= hs.sum() + 1e-8
    vh = np.bincount(vi.ravel(), minlength=v_bins).astype(np.float32)
    vh /= vh.sum() + 1e-8
    flat = rgb.reshape(-1, 3)
    moments = np.concatenate([flat.mean(axis=0), flat.std(axis=0)]) / 255.0
    return np.concatenate([hs, vh, moments]).astype(np.float32)


def layout_features(gray: np.ndarray, grid: int = 16) -> np.ndarray:
    """Mean-subtracted 16x16 luminance map, L2-normalised (spatial structure)."""
    h, w = gray.shape
    step = h // grid
    small = gray[: step * grid, : step * grid].reshape(grid, step, grid, step).mean(axis=(1, 3))
    small = small.astype(np.float32)
    small -= small.mean()
    v = small.ravel()
    return v / (np.linalg.norm(v) + 1e-8)


def extract_features(path: str, target_size: int = TARGET_SIZE) -> np.ndarray:
    """Read an image safely (including very large TIFF/JPEG via draft/thumbnail) and return its 635-dim vector."""
    with Image.open(path) as im:
        try:
            im.draft("RGB", (target_size * 2, target_size * 2))
        except Exception:
            pass
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        if max(im.size) > target_size:
            im.thumbnail((target_size, target_size), Image.Resampling.BILINEAR)
        im = im.resize((target_size, target_size), Image.Resampling.BILINEAR)
        rgb = np.asarray(im, dtype=np.float32) / 255.0
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.concatenate(
        [
            lbp_features(gray, 1),
            lbp_features(gray, 2),
            hog_features(gray),
            color_features(rgb),
            layout_features(gray),
        ]
    ).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / (denom + 1e-8)) if denom > 0 else 0.0


def similarity(v1: np.ndarray, v2: np.ndarray, weights: dict | None = None) -> float:
    """Weighted cosine similarity across feature layers. Result in [0, 1]."""
    w = weights or DEFAULT_WEIGHTS
    total = 0.0
    for name, (start, end) in LAYOUT.items():
        total += w.get(name, 0.0) * cosine(v1[start:end], v2[start:end])
    return float(total)
