"""OSD, CCTV header, geolocation pin, and glyph-baseline timestamp masker.

Fixes Defect C-10: restricts bright-edge margin masking to character-sized connected components
aligned on horizontal text baselines so sunlit snow ridges and eaves near frame borders are never erased.
"""
from __future__ import annotations

import cv2
import numpy as np


def _mask_aligned_glyphs(
    binary_patch: np.ndarray,
    full_h: int,
    full_w: int,
    min_glyphs: int = 4,
    dilate_k: int = 5,
) -> np.ndarray:
    """Keep only character-like connected components sharing a horizontal text baseline."""
    ph, pw = binary_patch.shape
    out = np.zeros((ph, pw), dtype=bool)
    if int(binary_patch.sum()) < 24:
        return out

    n, labels, stats, centers = cv2.connectedComponentsWithStats(binary_patch.astype(np.uint8))
    max_gh = max(8, int(0.13 * full_h))
    max_gw = max(8, int(0.09 * full_w))
    max_ga = max(32, int(0.008 * full_h * full_w))

    ids: list[int] = []
    for i in range(1, n):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if 3 <= bh <= max_gh and 2 <= bw <= max_gw and 5 <= area <= max_ga:
            fill = float(area) / float(max(bw * bh, 1))
            if 0.10 <= fill <= 0.88:
                ids.append(i)

    if len(ids) < min_glyphs:
        return out

    row_bin = max(4.0, full_h * 0.025)
    rows = np.rint(centers[ids, 1] / row_bin).astype(int)
    counts = np.bincount(rows)
    kept = np.asarray(ids)[counts[rows] >= min_glyphs]
    if len(kept) == 0:
        return out

    glyphs = np.isin(labels, kept)
    return cv2.dilate(glyphs.astype(np.uint8), np.ones((dilate_k, dilate_k), np.uint8)) > 0


def detect_overlay_mask(rgb: np.ndarray) -> tuple[np.ndarray, bool, int]:
    """Return `(overlay_mask, is_cctv, top_bar_height_px)`."""
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    is_cctv = False

    # 1) Top dark municipal CCTV metadata bar (e.g. ЕЦХД camera header with left-aligned white text)
    top = rgb[: max(1, int(h * 0.16))]
    right_third = top[:, max(0, int(w * 0.68)) :]
    dark = (
        (top.mean(axis=(1, 2)) < 42.0)
        & (np.percentile(top, 75, axis=(1, 2)) < 26.0)
        & (np.percentile(right_third, 95, axis=(1, 2)) < 22.0)
    )
    bar_h = 0
    for flag in dark:
        if not flag:
            break
        bar_h += 1
    if bar_h >= max(14, int(h * 0.032)):
        mask[: bar_h + 4, :] = True
        is_cctv = True

    # 2) Bottom dark UI toolbar (e.g. PTZ player screenshot bar as in 6b737688)
    bot_strip = rgb[int(h * 0.88) :]
    bot_dark = (bot_strip.mean(axis=(1, 2)) < 58.0) & (np.std(bot_strip, axis=(1, 2)) < 38.0)
    bbar = 0
    for flag in bot_dark[::-1]:
        if not flag:
            break
        bbar += 1
    if bbar >= max(16, int(h * 0.04)):
        mask[h - bbar - 2 :, :] = True
        is_cctv = True

    # Left dark PTZ control sidebar (as in 6b737688)
    left_strip = rgb[:, : max(1, int(w * 0.09))]
    left_dark = left_strip.mean(axis=(0, 2)) < 25.0
    lbar = 0
    for flag in left_dark:
        if not flag:
            break
        lbar += 1
    if lbar >= max(16, int(w * 0.04)):
        mask[:, : lbar + 2] = True
        is_cctv = True

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # 3) Top-corner mobile geolocation pin icon
    th, sw = int(h * 0.24), int(w * 0.18)
    pin = (H >= 42) & (H <= 98) & (S >= 95) & (V >= 80)
    for y0, y1, x0, x1 in ((0, th, w - sw, w), (0, th, 0, sw)):
        patch = pin[y0:y1, x0:x1]
        if int(patch.sum()) > 60:
            mask[y0:y1, x0:x1] |= cv2.dilate(patch.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    # 4) Bottom yellow/orange date-time stamps (glyph-baseline gated; never masks orange worker PPE)
    bot_y = int(h * 0.76)
    bhsv = hsv[bot_y:, :]
    warm = (bhsv[..., 0] >= 8) & (bhsv[..., 0] <= 42) & (bhsv[..., 1] >= 95) & (bhsv[..., 2] >= 140)
    mask[bot_y:, :] |= _mask_aligned_glyphs(warm, h, w, min_glyphs=5, dilate_k=7)

    # 5) White/light-grey OSD camera IDs & timestamps (glyph-baseline gated; preserves sunlit snow!)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edges = (gray > 205) & (grad > 38)
    for y0, y1, x0, x1 in (
        (int(h * 0.76), h, int(w * 0.25), w),
        (int(h * 0.82), h, 0, int(w * 0.52)),
        (0, int(h * 0.18), int(w * 0.58), w),
    ):
        mask[y0:y1, x0:x1] |= _mask_aligned_glyphs(edges[y0:y1, x0:x1], h, w, min_glyphs=4, dilate_k=7)

    return mask, is_cctv, bar_h
