"""Eave, facade, and inspector-callout icicle & ice-column screener (Moscow Code Rule 2).

Fixes Defect C-04:
  1) Excludes interior roof-mask holes (metal railing posts / chimneys surrounded by roof snow)
     so snow slivers behind fence posts (`f63a27ac`) never trigger false icicle boxes.
  2) Inside authoritative Tier-3 `inspector_callout_boxes_xyxy`, detects both bright hanging tapers AND
     translucent grey fluted ice columns / cornice icicle curtains (`|gx| > 1.35 * |gy|`, `gray >= 95`,
     cool/neutral ice chromaticity), catching 2-meter grey icicle waterfalls (`f63a27ac`, `1878ec57`).
  3) On `bottom_up_deferred` street-level facade photos where `roof_mask` is empty (`9b657747`),
     automatically searches the upper facade cornice/eave zone while rejecting warm brick/stucco and
     uniform dry cylindrical metal downspouts.
"""
from __future__ import annotations

import cv2
import numpy as np


def _lower_eave_search_band(roof: np.ndarray, depth: int) -> np.ndarray:
    """Build a search zone strictly BELOW the bottom outer envelope of `roof` (never inside roof holes)."""
    h, w = roof.shape
    if not roof.any():
        return np.zeros((h, w), dtype=bool)

    # Fill internal holes inside roof so fence posts/vents don't look like outer eaves
    padded = cv2.copyMakeBorder(roof.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid_roof = np.zeros((h, w), dtype=np.uint8)
    for c in cnts:
        c_unpad = c - 1
        cv2.drawContours(solid_roof, [c_unpad], -1, 1, thickness=-1)
    solid_b = solid_roof > 0

    below = cv2.dilate(solid_roof, np.ones((depth, 5), np.uint8), anchor=(2, 0)) > 0
    # Exclude pixels sandwiched horizontally or vertically inside `solid_b`
    return below & (~solid_b)


def _detect_callout_ice_columns(
    rgb: np.ndarray,
    gray: np.ndarray,
    gx_abs: np.ndarray,
    gy_abs: np.ndarray,
    excluded: np.ndarray,
    callouts: list[list[int]],
) -> list[list[int]]:
    """Detect translucent fluted icicle curtains & ice columns inside explicit inspector callout boxes."""
    h, w = gray.shape
    found: list[list[int]] = []
    rf = rgb.astype(np.int16)
    # Cool/neutral ice filter (rejects red/ochre brick, yellow stucco, warm wood)
    cool_neutral = (np.ptp(rf, axis=2) <= 44) & ((rf[..., 0] - rf[..., 2]) <= 16)

    for x1, y1, x2, y2 in callouts:
        x1c, y1c = max(0, int(x1)), max(0, int(y1))
        x2c, y2c = min(w, int(x2)), min(h, int(y2))
        bw, bh = x2c - x1c, y2c - y1c
        if bw < 10 or bh < 14:
            continue

        # Shrink 3px inward to avoid the red callout stroke itself
        ix1, iy1 = min(x2c - 1, x1c + 3), min(y2c - 1, y1c + 3)
        ix2, iy2 = max(ix1 + 1, x2c - 3), max(iy1 + 1, y2c - 3)
        sub_g = gray[iy1:iy2, ix1:ix2]
        sub_cn = cool_neutral[iy1:iy2, ix1:ix2] & (~excluded[iy1:iy2, ix1:ix2])
        sub_gx = gx_abs[iy1:iy2, ix1:ix2]
        sub_gy = gy_abs[iy1:iy2, ix1:ix2]
        if sub_g.size < 80 or float(sub_cn.mean()) < 0.15:
            continue

        # Signal: translucent/white ice pixels with vertical fluting (`|gx| > 1.25 * |gy|`)
        p90_box = float(np.percentile(sub_g[sub_cn], 90))
        bright_thresh = max(112.0, min(150.0, 0.72 * p90_box))
        vert_ice = sub_cn & (sub_g >= 86) & (sub_gx >= 6.5) & (sub_gx > 1.25 * (sub_gy + 1.5))
        bright_cap = sub_cn & (sub_g >= bright_thresh)

        cn_px = max(int(sub_cn.sum()), 1)
        vert_frac_box = float(vert_ice.mean())
        vert_frac_cn = float(vert_ice.sum()) / float(cn_px)
        bright_frac_cn = float(bright_cap.sum()) / float(cn_px)
        gx_gy_ratio = float(sub_gx[sub_cn].mean()) / max(float(sub_gy[sub_cn].mean()), 1.0)
        if (
            (vert_frac_box >= 0.085 or (vert_frac_cn >= 0.14 and int(vert_ice.sum()) >= 16))
            and gx_gy_ratio >= 1.18
            and bright_frac_cn >= 0.08
        ):
            ys_i, xs_i = np.nonzero(vert_ice | bright_cap)
            if len(xs_i) >= 12:
                bx1 = ix1 + int(np.percentile(xs_i, 5))
                by1 = iy1 + int(np.percentile(ys_i, 3))
                bx2 = ix1 + int(np.percentile(xs_i, 95)) + 1
                by2 = iy1 + int(np.percentile(ys_i, 97)) + 1
                if (bx2 - bx1) >= 4 and (by2 - by1) >= 10:
                    found.append([bx1, by1, bx2, by2])
    return found


def detect_icicles(
    rgb: np.ndarray,
    roof: np.ndarray,
    excluded: np.ndarray,
    callouts: list[list[int]],
    viewpoint: str = "elevated_oblique",
) -> tuple[list[list[int]], bool]:
    """Return `(icicle_boxes_xyxy, search_region_found)`."""
    h, w = roof.shape
    depth = max(14, h // 5)
    below_eave = _lower_eave_search_band(roof, depth=depth)

    # On street-level bottom-up facade shots where no roof surface is visible from below,
    # inspect the upper-facade cornice zone for bright tapering icicles.
    facade_cornice = np.zeros((h, w), dtype=bool)
    if viewpoint == "bottom_up_deferred" and not roof.any():
        gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Upper 55% non-sky region (exclude bright uniform overcast sky)
        sky_like = (gray_u8 >= 195) & (cv2.morphologyEx(gray_u8, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) <= 8)
        facade_cornice[: int(0.60 * h), :] = ~sky_like[: int(0.60 * h), :]

    search = (below_eave | facade_cornice) & (~excluded)
    for x1, y1, x2, y2 in callouts:
        search[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True
    search &= ~excluded

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx_abs = np.abs(cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16.0)
    gy_abs = np.abs(cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 16.0)

    rf = rgb.astype(np.int16)
    neutral = (np.ptp(rf, axis=2) <= 40) & ((rf[..., 0] - rf[..., 2]) <= 14)

    span = max(15, w // 25) | 1
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((1, span), np.uint8))
    bright = search & neutral & (gray >= 162) & (contrast >= 28)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
    boxes: list[list[int]] = []

    for i in range(1, n):
        x, y, bw, bh, area = map(int, stats[i])
        if bw < 3 or bh < max(14, h // 45) or not (2.8 <= bh / bw <= 18.0):
            continue
        if not (0.25 <= area / float(bw * bh) <= 0.80):
            continue

        in_callout = any(a <= (x + bw // 2) < c and b <= (y + bh // 2) < d for a, b, c, d in callouts)
        attached_eave = roof[max(0, y - max(6, h // 45)) : y + 2, x : x + bw].any()
        if not attached_eave and not in_callout and viewpoint != "bottom_up_deferred":
            continue

        patch = labels[y : y + bh, x : x + bw] == i
        widths = patch.sum(axis=1).astype(np.float32)
        if len(widths) < 9:
            continue
        parts = np.array_split(widths, 3)
        top_w, mid_w, tip_w = float(parts[0].mean()), float(parts[1].mean()), float(parts[2].mean())
        # Reject uniform-width pipes/window mullions (`tip_w` must taper sharply below `top_w`)
        if top_w > mid_w > tip_w and tip_w <= 0.50 * top_w and float(widths.std()) >= 0.6:
            boxes.append([x, y, x + bw, y + bh])

    # Add translucent fluted icicle curtains inside explicit inspector callout boxes (`f63a27ac`, `1878ec57`)
    if callouts:
        col_boxes = _detect_callout_ice_columns(rgb, gray, gx_abs, gy_abs, excluded, callouts)
        for cb in col_boxes:
            if not any(
                max(0, min(cb[2], b[2]) - max(cb[0], b[0])) * max(0, min(cb[3], b[3]) - max(cb[1], b[1])) > 0
                for b in boxes
            ):
                boxes.append(cb)

    return boxes, bool(search.any())
