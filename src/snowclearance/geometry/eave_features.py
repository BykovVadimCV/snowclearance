"""Multi-component, eave-zone, sub-mask photometric, and 768-D token feature extractor.

Fixes Defects C-01, C-02, C-08, and C-09:
  1) Evaluates ALL credible roof components instead of discarding everything except the lowest Y-centroid.
     Flags `ambiguous_multi_roof` when two large independent roofs (>=5% frame area) conflict.
  2) Rescues contiguous high-albedo upper-slope snowbanks behind workers (`on_roof` featureless snow).
  3) Computes panel-bridged snow fill (so standing-seam ribs don't fragment a 40% snowpack below 12%)
     AND perspective-scaled outer/lower eave-rim snow fill (Moscow Code Rule 1: no heavy snow near roof edge).
  4) Measures sub-mask two-flux snow optics (`matte_dome_in_snow`, `dark_or_edge_break`, `snow_grad_med`)
     to separate genuine >=5cm matte snow domes from <5cm frosty cleared roofs (`794`, `795`, `797`, `b68864c7`).
  5) Pools zero-FLOP 768-D DINOv2 patch tokens (`[tok_snow, tok_snow - tok_clean]`) from the 4th OpenVINO output.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..config import Config
from .seam_descriptors import compute_oriented_seam_triad


def pool_roi_patch_tokens(
    patch_tokens: np.ndarray | None,
    snow_mask: np.ndarray,
    clean_mask: np.ndarray,
) -> np.ndarray | None:
    """Pool L2-normalized `[tok_snow, tok_snow - tok_clean]` (768-D) from `(384, Gh, Gw)` tokens."""
    if patch_tokens is None or patch_tokens.ndim != 3:
        return None
    C, gh, gw = patch_tokens.shape
    s_grid = cv2.resize(snow_mask.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_AREA) > 0
    c_grid = cv2.resize(clean_mask.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_AREA) > 0

    flat = patch_tokens.reshape(C, -1).astype(np.float32)
    s_idx = s_grid.ravel()
    c_idx = c_grid.ravel()

    if s_idx.any():
        tok_snow = flat[:, s_idx].mean(axis=1)
        tok_snow /= max(float(np.linalg.norm(tok_snow)), 1e-8)
    else:
        tok_snow = np.zeros(C, dtype=np.float32)

    if c_idx.any():
        tok_clean = flat[:, c_idx].mean(axis=1)
        tok_clean /= max(float(np.linalg.norm(tok_clean)), 1e-8)
    else:
        tok_clean = np.zeros(C, dtype=np.float32)

    diff = tok_snow - tok_clean
    dn = float(np.linalg.norm(diff))
    if dn > 1e-8:
        diff = diff / dn
    return np.concatenate([tok_snow, diff], axis=0)


def _compute_cleanliness_and_eave_metrics(
    comp_mask: np.ndarray,
    comp_snow: np.ndarray,
    matte_dome_mask: np.ndarray,
    gray: np.ndarray,
    roof_scale: float,
    roof_px: int,
    n_s: int,
    s_lbls: np.ndarray,
    s_stats: np.ndarray,
) -> dict:
    h, w = comp_mask.shape
    min_sig_px = max(24, int(round(0.003 * roof_px)))
    blobs = [
        (sid, int(s_stats[sid, cv2.CC_STAT_AREA]))
        for sid in range(1, n_s)
        if int(s_stats[sid, cv2.CC_STAT_AREA]) >= min_sig_px
    ]
    blobs.sort(key=lambda x: x[1], reverse=True)

    # Outer rim & lower eave band of the roof component (Moscow Code Rule 1: eave/edge snow accumulation)
    # Use BORDER_REPLICATE so cropped photo edges are NOT falsely treated as physical roof eaves on close-ups!
    rim_r = max(4, min(28, int(round(0.09 * roof_scale))))
    rim_k = 2 * rim_r + 1
    roof_eroded = (
        cv2.erode(
            comp_mask.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim_k, rim_k)),
            iterations=1,
            borderType=cv2.BORDER_REPLICATE,
        )
        > 0
    )
    roof_rim = comp_mask & (~roof_eroded)
    if not roof_rim.any():
        roof_rim = comp_mask

    # Lower eave strip (bottom 22% of roof vertical span), skipped if the roof is cropped at the bottom image border
    ys_r, _ = np.nonzero(comp_mask)
    if len(ys_r) > 0:
        y_min, y_max = int(ys_r.min()), int(ys_r.max())
        clipped_bottom = y_max >= (h - 3)
        if clipped_bottom:
            eave_zone = roof_rim
        else:
            lower_cut = y_min + int(0.78 * max(1, y_max - y_min))
            lower_band = np.zeros_like(comp_mask, dtype=bool)
            lower_band[lower_cut : y_max + 1, :] = True
            eave_zone = roof_rim | (comp_mask & lower_band)
    else:
        eave_zone = roof_rim

    edge_snow_fill = float((comp_snow & roof_rim).sum()) / float(max(int(roof_rim.sum()), 1))
    eave_matte_fill = float((matte_dome_mask & eave_zone).sum()) / float(max(int(eave_zone.sum()), 1))

    if not blobs:
        return {
            "small_frags": 0,
            "p_hull": 1.0,
            "solidity": 0.0,
            "ragged": 1.0,
            "lum_std": 0.0,
            "clean_gap_in_hull": 1.0,
            "eave_edge_contact": 0.0,
            "edge_snow_fill": round(edge_snow_fill, 3),
            "eave_matte_fill": round(eave_matte_fill, 3),
            "mask_cleanliness_score": 0.0,
        }

    top_area = blobs[0][1]
    small_frags = sum(1 for _, a in blobs if a < 0.15 * top_area)
    frag_factor = 1.0 / (1.0 + 0.12 * small_frags)

    snow_u8 = comp_snow.astype(np.uint8)
    all_pts = cv2.findNonZero(snow_u8)
    clean_gap_in_hull = 0.0
    if all_pts is not None and len(all_pts) >= 3:
        full_hull = cv2.convexHull(all_pts)
        hull_fill = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(hull_fill, [full_hull], 1)
        hull_on_roof = (hull_fill > 0) & comp_mask
        if hull_on_roof.any():
            clean_gap_in_hull = float((hull_on_roof & (~comp_snow)).sum()) / float(hull_on_roof.sum())

    cid, c_area = blobs[0]
    cm = (s_lbls == cid).astype(np.uint8)
    cnts, _ = cv2.findContours(cm, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return {
            "small_frags": int(small_frags),
            "p_hull": 1.0,
            "solidity": 0.0,
            "ragged": 1.0,
            "lum_std": 0.0,
            "clean_gap_in_hull": round(clean_gap_in_hull, 3),
            "eave_edge_contact": 0.0,
            "edge_snow_fill": round(edge_snow_fill, 3),
            "eave_matte_fill": round(eave_matte_fill, 3),
            "mask_cleanliness_score": 0.0,
        }

    outer = max(cnts, key=cv2.contourArea)
    perim = max(float(cv2.arcLength(outer, True)), 1.0)
    hull = cv2.convexHull(outer)
    hull_a = max(float(cv2.contourArea(hull)), 1.0)
    hull_p = max(float(cv2.arcLength(hull, True)), 1.0)

    p_hull = perim / hull_p
    solid = min(1.0, float(c_area) / hull_a)

    r_sm = max(2, min(15, int(round(0.04 * math.sqrt(float(c_area))))))
    ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sm + 1, 2 * r_sm + 1))
    sm = cv2.morphologyEx(cv2.morphologyEx(cm, cv2.MORPH_OPEN, ell), cv2.MORPH_CLOSE, ell)
    ragged = float(np.logical_xor(cm > 0, sm > 0).sum()) / float(max(c_area, 1))

    inner = cv2.erode(cm, np.ones((5, 5), np.uint8), iterations=1) > 0
    sel = inner if int(inner.sum()) >= 30 else (cm > 0)
    lum_std = float(gray[sel].std())

    blob_outline = (cm > 0) & (~(cv2.erode(cm, np.ones((3, 3), np.uint8), iterations=1) > 0))
    eave_edge_contact = (
        float((blob_outline & roof_rim).sum()) / float(blob_outline.sum()) if blob_outline.any() else 0.0
    )

    smooth_term = (solid / max(p_hull, 1.0)) * (1.0 - min(ragged, 0.80))
    unif_term = float(np.clip(1.0 - max(0.0, lum_std - 28.0) / 55.0, 0.45, 1.0))
    edge_factor = float(np.clip(0.84 + 0.28 * min(1.0, eave_edge_contact / 0.40), 0.84, 1.12))
    sc = smooth_term * frag_factor * unif_term * (1.0 - clean_gap_in_hull) * edge_factor

    return {
        "small_frags": int(small_frags),
        "p_hull": round(p_hull, 3),
        "solidity": round(solid, 3),
        "ragged": round(ragged, 3),
        "lum_std": round(lum_std, 1),
        "clean_gap_in_hull": round(clean_gap_in_hull, 3),
        "eave_edge_contact": round(eave_edge_contact, 3),
        "edge_snow_fill": round(edge_snow_fill, 3),
        "eave_matte_fill": round(eave_matte_fill, 3),
        "mask_cleanliness_score": round(sc, 3),
    }


def _analyze_roof_component(
    comp_mask: np.ndarray,
    snow_mask_all: np.ndarray,
    rgb: np.ndarray,
    gray: np.ndarray,
    rel_lum: np.ndarray,
    gmag: np.ndarray,
    green_excess: np.ndarray,
    sat: np.ndarray,
    p_snow: np.ndarray,
    min_roof_scale_px: float,
) -> dict:
    roof_px = int(comp_mask.sum())
    roof_scale = max(16.0, math.sqrt(float(roof_px)))
    comp_snow = comp_mask & snow_mask_all
    snow_px = int(comp_snow.sum())

    if snow_px == 0:
        return {
            "roof_px": roof_px,
            "roof_scale_px": round(roof_scale, 1),
            "per_roof_fill": 0.0,
            "bridged_panel_fill": 0.0,
            "largest_blob_fill": 0.0,
            "blob_dominance": 0.0,
            "fragmentation_count": 0,
            "small_frags": 0,
            "p_hull": 1.0,
            "solidity": 0.0,
            "ragged": 0.0,
            "lum_std": 0.0,
            "clean_gap_in_hull": 1.0,
            "eave_edge_contact": 0.0,
            "edge_snow_fill": 0.0,
            "eave_matte_fill": 0.0,
            "mask_cleanliness_score": 0.0,
            "granulometry_02": 0.0,
            "granulometry_05": 0.0,
            "granulometry_10": 0.0,
            "core_thickness": 0.0,
            "matte_dome_in_snow": 0.0,
            "matte_dome_on_roof": 0.0,
            "dark_or_edge_break": 1.0,
            "snow_grad_med": 0.0,
            "snow_rel_lum_p25": 0.0,
            "seam_r_global": 0.0,
            "seam_algn_blk": 0.0,
            "seam_fft_dir": 0.0,
            "seam_radon_hp": 0.0,
            "seam_observable": bool(roof_scale >= min_roof_scale_px),
            "lsd_seam_count": 0,
            "lsd_seam_norm_len": 0.0,
            "blob_median_green_excess": 0.0,
            "blob_median_sat": 0.0,
            "mean_snow_prob": 0.0,
            "qualifying_snow_mask": np.zeros_like(comp_mask, dtype=bool),
        }

    snow_u8 = comp_snow.astype(np.uint8)
    n_s, s_lbls, s_stats, _ = cv2.connectedComponentsWithStats(snow_u8, connectivity=8)
    largest_id, largest_px = 0, 0
    sig_frags = 0
    for sid in range(1, n_s):
        area = int(s_stats[sid, cv2.CC_STAT_AREA])
        if area >= max(16, int(0.002 * roof_px)):
            sig_frags += 1
        if area > largest_px:
            largest_px = area
            largest_id = sid

    # Panel-bridged fill: closes narrow 2-6px standing-seam rib dividers so heavy panel-sliced snow isn't dropped
    bridge_r = max(2, min(8, int(round(0.018 * roof_scale))))
    bridged_u8 = cv2.morphologyEx(
        snow_u8,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bridge_r + 1, 2 * bridge_r + 1)),
    )
    bridged_snow = (bridged_u8 > 0) & comp_mask
    n_b, b_lbls, b_stats, _ = cv2.connectedComponentsWithStats(bridged_snow.astype(np.uint8), connectivity=8)
    largest_bridged_px = max((int(b_stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_b)), default=largest_px)
    largest_bridged_id = max(range(1, n_b), key=lambda i: int(b_stats[i, cv2.CC_STAT_AREA]), default=0)

    per_roof_fill = float(snow_px) / float(roof_px)
    bridged_panel_fill = float(largest_bridged_px) / float(roof_px)
    largest_blob_fill = float(largest_px) / float(roof_px)
    blob_dominance = float(largest_px) / float(max(snow_px, 1))

    # 3-point scale-normalized morphological granulometry curve (0.02, 0.05, 0.10 * roof_scale)
    grans: list[float] = []
    for frac in (0.02, 0.05, 0.10):
        rad = max(1, min(28, int(math.floor(frac * roof_scale))))
        op = cv2.morphologyEx(
            snow_u8,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)),
        )
        grans.append(float((op > 0).sum()) / float(max(snow_px, 1)))

    padded_s = cv2.copyMakeBorder(snow_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded_s, cv2.DIST_L2, 5)[1:-1, 1:-1]
    core_thickness = float(np.clip(np.percentile(dist[comp_snow], 90) / roof_scale, 0.0, 1.0))

    # Sub-Mask Two-Flux Snow Optics (Perovich 2007):
    #   True >=5cm snow forms a high-albedo, low-gradient matte dome (`rel_lum >= 0.76`, `gmag <= 7.5`),
    #   whereas <5cm frost over standing seams exhibits dark metal breakthrough and sharp seam/scrape gradients.
    matte_dome_mask = comp_snow & (rel_lum >= 0.76) & (gmag <= 7.5)
    matte_dome_in_snow = float(matte_dome_mask.sum()) / float(max(snow_px, 1))
    matte_dome_on_roof = float(matte_dome_mask.sum()) / float(roof_px)
    dark_or_edge_break = float(((rel_lum[comp_snow] < 0.72) | (gmag[comp_snow] > 10.5)).mean())
    snow_grad_med = float(np.median(gmag[comp_snow]))
    snow_rel_lum_p25 = float(np.percentile(rel_lum[comp_snow], 25))

    clean_m = _compute_cleanliness_and_eave_metrics(
        comp_mask, comp_snow, matte_dome_mask, gray, roof_scale, roof_px, n_s, s_lbls, s_stats
    )

    eval_seam_mask = comp_snow if snow_px >= 256 else comp_mask
    seam = compute_oriented_seam_triad(
        rgb=rgb,
        snow_mask=eval_seam_mask,
        roof_scale_px=roof_scale,
        min_roof_scale_px=min_roof_scale_px,
    )

    largest_mask = (s_lbls == largest_id) if largest_id > 0 else comp_snow
    qual_mask = ((b_lbls == largest_bridged_id) & comp_snow) if largest_bridged_id > 0 else largest_mask
    interior = cv2.erode(largest_mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    eval_px = interior if int(interior.sum()) >= 40 else comp_snow
    blob_median_green_excess = float(np.median(green_excess[eval_px]))
    blob_median_sat = float(np.median(sat[eval_px]))
    mean_snow_prob = float(p_snow[comp_snow].mean())

    return {
        "roof_px": roof_px,
        "roof_scale_px": round(roof_scale, 1),
        "per_roof_fill": per_roof_fill,
        "bridged_panel_fill": bridged_panel_fill,
        "largest_blob_fill": largest_blob_fill,
        "blob_dominance": round(blob_dominance, 4),
        "fragmentation_count": int(sig_frags),
        "small_frags": clean_m["small_frags"],
        "p_hull": clean_m["p_hull"],
        "solidity": clean_m["solidity"],
        "ragged": clean_m["ragged"],
        "lum_std": clean_m["lum_std"],
        "clean_gap_in_hull": clean_m["clean_gap_in_hull"],
        "eave_edge_contact": clean_m["eave_edge_contact"],
        "edge_snow_fill": clean_m["edge_snow_fill"],
        "eave_matte_fill": clean_m["eave_matte_fill"],
        "mask_cleanliness_score": clean_m["mask_cleanliness_score"],
        "granulometry_02": round(grans[0], 4),
        "granulometry_05": round(grans[1], 4),
        "granulometry_10": round(grans[2], 4),
        "core_thickness": round(core_thickness, 4),
        "matte_dome_in_snow": round(matte_dome_in_snow, 4),
        "matte_dome_on_roof": round(matte_dome_on_roof, 4),
        "dark_or_edge_break": round(dark_or_edge_break, 4),
        "snow_grad_med": round(snow_grad_med, 2),
        "snow_rel_lum_p25": round(snow_rel_lum_p25, 4),
        "seam_r_global": seam["seam_r_global"],
        "seam_algn_blk": seam["seam_algn_blk"],
        "seam_fft_dir": seam["seam_fft_dir"],
        "seam_radon_hp": seam["seam_radon_hp"],
        "seam_observable": seam["seam_observable"],
        "lsd_seam_count": seam["lsd_seam_count"],
        "lsd_seam_norm_len": seam["lsd_seam_norm_len"],
        "blob_median_green_excess": round(blob_median_green_excess, 2),
        "blob_median_sat": round(blob_median_sat, 2),
        "mean_snow_prob": round(mean_snow_prob, 4),
        "qualifying_snow_mask": qual_mask,
    }


def _rescue_contiguous_on_roof_snowbank(
    rgb: np.ndarray,
    gray: np.ndarray,
    rel_lum: np.ndarray,
    gmag: np.ndarray,
    roof_raw: np.ndarray,
    snow_raw: np.ndarray,
    valid: np.ndarray,
    vp: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Rescue featureless bright matte snowbanks directly attached above an `on_roof` slope (e.g. behind workers)."""
    if vp != "on_roof" or not roof_raw.any():
        return roof_raw, snow_raw
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Featureless high-albedo white snowpack often receives elevated `p_bg` when touching light-grey facades
    matte_white = valid & (~roof_raw) & (rel_lum >= 0.78) & (gmag <= 5.5) & (hsv[..., 1] <= 38)
    h, w = roof_raw.shape
    # Never expand into the top 25% sky band
    matte_white[: int(0.25 * h), :] = False
    if int(matte_white.sum()) < int(0.015 * h * w):
        return roof_raw, snow_raw

    # Keep only connected matte-white components directly touching the upper boundary of `roof_raw`
    touch_zone = cv2.dilate(roof_raw.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    n, lbls, stats, _ = cv2.connectedComponentsWithStats(matte_white.astype(np.uint8))
    rescued = np.zeros_like(roof_raw, dtype=bool)
    for cid in range(1, n):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < int(0.015 * h * w) or area > int(0.45 * h * w):
            continue
        comp = lbls == cid
        if int((comp & touch_zone).sum()) >= 40:
            rescued |= comp

    if not rescued.any():
        return roof_raw, snow_raw
    return (roof_raw | rescued), (snow_raw | rescued)


def compute_target_roof_spatial_prior(
    comp_mask: np.ndarray,
    callout_boxes: list[list[int]] | None,
    has_central_competitor: bool,
) -> tuple[float, list[int]]:
    """Compute central-and-lower target roof spatial prior and building facade envelope `[bx0, by0, bx1, by1]`.

    Softly favors central and lower-middle roofs while carefully downweighting shallow bottom-border camera ledges
    and extreme lower-corner roofs ONLY when a substantial central competitor exists (`has_central_competitor=True`).
    """
    h, w = comp_mask.shape[:2]
    ys, xs = np.nonzero(comp_mask)
    if len(ys) == 0:
        return 1.0, [0, 0, w, h]

    x0, y0 = int(xs.min()), int(ys.min())
    x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
    cx_norm = float(xs.mean()) / float(max(w, 1))
    cy_norm = float(ys.mean()) / float(max(h, 1))
    x0_norm = float(x0) / float(max(w, 1))
    x1_norm = float(x1) / float(max(w, 1))
    y0_norm = float(y0) / float(max(h, 1))

    pad_x = max(16, int(0.06 * max(1, x1 - x0)))
    pad_y = max(12, int(0.04 * h))
    facade_drop = max(36, int(0.42 * h))
    building_box = [
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(w, x1 + pad_x),
        min(h, y1 + facade_drop),
    ]

    w_x = max(0.55, min(1.05, 1.05 - 0.50 * (((cx_norm - 0.5) / 0.5) ** 2)))
    w_y = 0.72 + 0.46 * math.exp(-(((cy_norm - 0.62) / 0.28) ** 2))

    is_shallow_bottom_ledge = (y0_norm >= 0.74) and (y1 >= h - 4)
    is_extreme_lower_corner = (y0_norm >= 0.66) and ((x0_norm >= 0.55) or (x1_norm <= 0.45))
    ledge_mult = 0.28 if (has_central_competitor and (is_shallow_bottom_ledge or is_extreme_lower_corner)) else 1.0

    w_callout = 1.0
    if callout_boxes:
        for ax1, ay1, ax2, ay2 in callout_boxes:
            acx = 0.5 * float(ax1 + ax2)
            acy = 0.5 * float(ay1 + ay2)
            if building_box[0] <= acx <= building_box[2] and building_box[1] <= acy <= building_box[3]:
                w_callout = 1.40
                break

    return float(w_x * w_y * ledge_mult * w_callout), building_box


def _compute_soft_roof_eave_metrics(
    kept_roof_mask: np.ndarray,
    snow_smooth: np.ndarray,
    p_bg: np.ndarray,
    p_clean: np.ndarray,
    rel_lum: np.ndarray,
    sat: np.ndarray,
    rf: np.ndarray,
    depth_hw: np.ndarray | None,
    excl: np.ndarray,
) -> dict:
    """Evaluate ЖНМ-2005/04 soft-roof (`мягкая кровля`) outer eave clearance without chopping off grey metal aprons."""
    h, w = kept_roof_mask.shape
    if not kept_roof_mask.any():
        return {
            "soft_eave_clean_frac": 0.0,
            "soft_lower_eave_clean_frac": 0.0,
            "soft_lateral_eave_max_clean_frac": 0.0,
            "soft_eave_max_clean_frac": 0.0,
            "soft_eave_snow_frac": 0.0,
            "soft_bilateral_eave_apron_cleared": False,
            "soft_outer_apron_bot_frac": 0.0,
            "soft_outer_apron_lr_max_frac": 0.0,
            "soft_flat_parapet_interior": False,
            "soft_night_warm_snow_eave": False,
        }

    q0 = np.clip(1.0 - p_bg, 0.0, 1.0)
    r_scale = max(24.0, math.sqrt(float(kept_roof_mask.sum())))
    ap_r = max(8, min(40, int(round(0.10 * r_scale))))
    ap_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ap_r + 1, 2 * ap_r + 1))
    apron_ext = (cv2.dilate(kept_roof_mask.astype(np.uint8), ap_k) > 0) & (~excl) & (q0 >= 0.15)
    n2, l2, _, _ = cv2.connectedComponentsWithStats(apron_ext.astype(np.uint8))
    cid2 = int(np.median(l2[kept_roof_mask])) if n2 > 1 else 0
    full_roof = (l2 == cid2) if cid2 > 0 else kept_roof_mask

    c_clean = p_clean / np.maximum(q0, 1e-4)
    er_w = max(8, min(32, int(round(0.085 * math.sqrt(float(max(int(full_roof.sum()), 1)))))))
    er_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_w + 1, 2 * er_w + 1))
    er = cv2.erode(full_roof.astype(np.uint8), er_k, borderType=cv2.BORDER_REPLICATE) > 0
    eave_ring = full_roof & (~er)

    # Exclude image-border crop margins so an interior snowfield clipped by the camera frame is not treated as an eave
    mg = max(8, int(0.02 * min(h, w)))
    eave_ring[:mg, :] = False
    eave_ring[h - mg :, :] = False
    eave_ring[:, :mg] = False
    eave_ring[:, w - mg :] = False
    if not eave_ring.any():
        eave_ring = full_roof

    eav_clean = float((c_clean[eave_ring] >= 0.48).mean())
    eav_snow = float((snow_smooth & eave_ring).sum()) / float(max(int(eave_ring.sum()), 1))

    cols = np.flatnonzero(full_roof.any(axis=0))
    low_band = np.zeros_like(full_roof, dtype=bool)
    for x in cols:
        if x < mg or x >= w - mg:
            continue
        ys_x = np.flatnonzero(full_roof[:, x])
        yb = int(ys_x[-1])
        if yb < h - mg and (yb - int(ys_x[0])) >= int(1.5 * er_w):
            low_band[max(int(ys_x[0]), yb - er_w) : yb + 1, x] = True
    low_band &= full_roof
    low_clean = float((c_clean[low_band] >= 0.48).mean()) if int(low_band.sum()) >= 80 else eav_clean

    # Lateral (left & right) inner eave bands inside `full_roof` (excluding frame-clipped edges)
    left_band = np.zeros_like(full_roof, dtype=bool)
    right_band = np.zeros_like(full_roof, dtype=bool)
    for y in np.flatnonzero(full_roof.any(axis=1)):
        if y < mg or y >= h - mg:
            continue
        xs_y = np.flatnonzero(full_roof[y])
        xl, xr = int(xs_y[0]), int(xs_y[-1])
        if (xr - xl) >= int(1.5 * er_w):
            if xl >= mg:
                left_band[y, xl : min(xr + 1, xl + er_w + 1)] = True
            if xr < w - mg:
                right_band[y, max(xl, xr - er_w) : xr + 1] = True
    left_band &= full_roof
    right_band &= full_roof
    left_clean = float((c_clean[left_band] >= 0.48).mean()) if int(left_band.sum()) >= 80 else 0.0
    right_clean = float((c_clean[right_band] >= 0.48).mean()) if int(right_band.sum()) >= 80 else 0.0
    lateral_max_clean = max(left_clean, right_clean)

    # Outer cleared metal/parapet eave apron check directly outside `kept_roof_mask` (with depth continuity).
    # Segmentation masks on flat soft roofs often hug only the bright interior snowfield and stop 10-25px short
    # of the dark/cool-grey cleared metal eave apron. Check bilateral outer flanks, frame-clipped L-corner aprons
    # (one lateral edge clipped by the camera frame + visible side & bottom aprons), and close-up single-eave views.
    bilateral_cleared = False
    outer_single_eave_cleared = False
    outer_l_corner_cleared = False
    outer_bot_frac = 0.0
    outer_left_frac = 0.0
    outer_right_frac = 0.0
    roof_frame_frac = float(kept_roof_mask.mean())
    comp_snow = kept_roof_mask & snow_smooth
    if roof_frame_frac >= 0.06 and comp_snow.any():
        r_sc = max(24.0, math.sqrt(float(kept_roof_mask.sum())))
        bw = max(8, min(26, int(round(0.065 * r_sc))))
        metal_px = (
            (rel_lum >= 0.22)
            & (rel_lum <= 0.74)
            & (sat <= 46.0)
            & ((rf[..., 0] - rf[..., 2]) <= 18)
            & ((rf[..., 2] - rf[..., 0]) <= 26)
        )

        # 1) Lateral left & right outer aprons (outside `kept_roof_mask`, matching boundary depth)
        l_ok = r_ok = l_n = r_n = row_n = 0
        for y in np.flatnonzero(kept_roof_mask.any(axis=1)):
            if y < mg or y >= h - mg or excl[y].all():
                continue
            xs = np.flatnonzero(kept_roof_mask[y])
            if len(xs) < 12:
                continue
            row_n += 1
            xl, xr = int(xs[0]), int(xs[-1])
            if xl - bw - 2 >= mg:
                l_n += 1
                sl = metal_px[y, xl - bw - 2 : xl - 2]
                if depth_hw is not None:
                    sl = sl & (np.abs(depth_hw[y, xl - bw - 2 : xl - 2] - float(depth_hw[y, xl])) <= 0.09)
                if float(sl.mean()) >= 0.30:
                    l_ok += 1
            if xr + bw + 2 < w - mg:
                r_n += 1
                sr = metal_px[y, xr + 2 : xr + 2 + bw]
                if depth_hw is not None:
                    sr = sr & (np.abs(depth_hw[y, xr + 2 : xr + 2 + bw] - float(depth_hw[y, xr])) <= 0.09)
                if float(sr.mean()) >= 0.30:
                    r_ok += 1
        if l_n >= 24:
            outer_left_frac = l_ok / float(l_n)
        if r_n >= 24:
            outer_right_frac = r_ok / float(r_n)
        if l_n >= 24 and r_n >= 24 and outer_left_frac >= 0.45 and outer_right_frac >= 0.45:
            bilateral_cleared = True

        # 2) Lower (front) outer apron below `kept_roof_mask` for close-up single-eave & L-corner views
        b_ok = b_n = 0
        for x in np.flatnonzero(kept_roof_mask.any(axis=0)):
            if x < mg or x >= w - mg:
                continue
            ys = np.flatnonzero(kept_roof_mask[:, x])
            yb = int(ys[-1])
            if yb + bw + 2 >= h - mg:
                continue
            b_n += 1
            sb = metal_px[yb + 2 : yb + 2 + bw, x]
            if depth_hw is not None:
                sb = sb & (np.abs(depth_hw[yb + 2 : yb + 2 + bw, x] - float(depth_hw[yb, x])) <= 0.09)
            if float(sb.mean()) >= 0.30:
                b_ok += 1
        if b_n >= 24:
            outer_bot_frac = b_ok / float(b_n)

        if (
            roof_frame_frac >= 0.20
            and max(eav_clean, low_clean) >= 0.22
            and outer_bot_frac >= 0.68
            and max(outer_left_frac, outer_right_frac) >= 0.42
        ):
            outer_single_eave_cleared = True

        # 3) Frame-clipped L-corner flat roof (one lateral edge exits frame for >=50% of roof height;
        # both visible unclipped side apron and bottom front apron are cleared cool-grey metal)
        left_clipped = (l_n < 24) or (row_n >= 24 and (l_n / float(row_n)) < 0.50)
        right_clipped = (r_n < 24) or (row_n >= 24 and (r_n / float(row_n)) < 0.50)
        one_side_clipped = left_clipped ^ right_clipped
        unclipped_side_frac = outer_right_frac if left_clipped else outer_left_frac
        if (
            roof_frame_frac >= 0.12
            and one_side_clipped
            and b_n >= 24
            and outer_bot_frac >= 0.85
            and unclipped_side_frac >= 0.50
        ):
            outer_l_corner_cleared = True

    # 4) Raw illumination & open-sky horizon checks (using unnormalized `rf`, NOT percentile-scaled `rel_lum`)
    raw_gray_f = 0.299 * rf[..., 0].astype(np.float32) + 0.587 * rf[..., 1].astype(np.float32) + 0.114 * rf[..., 2].astype(np.float32)
    raw_gray_u8 = np.clip(raw_gray_f, 0.0, 255.0).astype(np.uint8)
    top_h = max(1, int(0.30 * h))
    grad5_top = cv2.morphologyEx(raw_gray_u8[:top_h, :], cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    sky_top30_frac = float(((raw_gray_u8[:top_h, :] >= 155) & (grad5_top <= 14)).mean())

    ys_k = np.flatnonzero(kept_roof_mask.any(axis=1))
    bottom_touch = bool(len(ys_k) > 0 and int(ys_k[-1]) >= h - mg - 2)
    roof_top_y_frac = float(int(ys_k[0])) / float(max(h, 1)) if len(ys_k) > 0 else 0.0
    soft_flat_parapet_interior = bool(
        roof_frame_frac >= 0.25 and bottom_touch and roof_top_y_frac >= 0.35 and sky_top30_frac >= 0.70
    )

    raw_img_lum_med = float(np.median(raw_gray_f)) / 255.0
    raw_roof_rb_mean = float(np.mean((rf[..., 0] - rf[..., 2])[kept_roof_mask]))
    soft_night_warm_snow_eave = bool(
        raw_img_lum_med <= 0.48
        and raw_roof_rb_mean >= 12.0
        and sky_top30_frac <= 0.15
        and max(outer_left_frac, outer_right_frac) <= 0.30
    )

    return {
        "soft_eave_clean_frac": round(eav_clean, 4),
        "soft_lower_eave_clean_frac": round(low_clean, 4),
        "soft_lateral_eave_max_clean_frac": round(lateral_max_clean, 4),
        "soft_eave_max_clean_frac": round(max(eav_clean, low_clean), 4),
        "soft_eave_snow_frac": round(eav_snow, 4),
        "soft_bilateral_eave_apron_cleared": bool(
            bilateral_cleared or outer_single_eave_cleared or outer_l_corner_cleared
        ),
        "soft_outer_apron_bot_frac": round(outer_bot_frac, 4),
        "soft_outer_apron_lr_max_frac": round(max(outer_left_frac, outer_right_frac), 4),
        "soft_flat_parapet_interior": soft_flat_parapet_interior,
        "soft_night_warm_snow_eave": soft_night_warm_snow_eave,
    }


def extract_roof_and_eave_features(
    rgb: np.ndarray,
    probs: np.ndarray,
    ov_mask: np.ndarray,
    roi_mask: np.ndarray | None,
    ink_rim_mask: np.ndarray | None,
    vp: str,
    patch_tokens: np.ndarray | None,
    has_callouts: bool,
    cfg: Config,
    frost_prob: np.ndarray | None = None,
    eave_prob: np.ndarray | None = None,
    callout_boxes: list[list[int]] | None = None,
    depth_map: np.ndarray | None = None,
    roof_type: str = "hard",
) -> dict:
    h, w = rgb.shape[:2]
    frame_px = float(h * w)
    depth_hw = (
        cv2.resize(depth_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        if depth_map is not None
        else None
    )
    p_bg, p_clean, p_snow = probs[0], probs[1], probs[2]
    pred = np.argmax(probs, axis=0)

    has_roi = (roi_mask is not None) and bool(roi_mask.any()) and (not bool(roi_mask.all()))
    excl = ov_mask | (ink_rim_mask if ink_rim_mask is not None else np.zeros((h, w), dtype=bool))
    valid = (roi_mask & (~excl)) if has_roi else (~excl)
    if not valid.any():
        valid = np.ones((h, w), dtype=bool)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1]
    scene_p95 = float(np.percentile(gray[~excl] if (~excl).any() else gray, 95))
    rel_lum = gray / max(scene_p95, 1.0)
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 16.0
    gmag = np.hypot(gx, gy)

    rf = rgb.astype(np.int16)
    green_excess = rf[..., 1] - np.maximum(rf[..., 0], rf[..., 2])

    roof_raw = valid & ((pred == 1) | (pred == 2)) & (p_bg <= cfg.max_roof_bg_prob)
    valid_px = max(int(valid.sum()), 1)
    if not has_roi and float(roof_raw.sum()) / valid_px < 0.018:
        roof_raw = valid & ((p_clean + p_snow) >= 0.45) & (p_bg <= 0.45)
        if float(roof_raw.sum()) / valid_px < 0.015 and (vp == "on_roof" or has_callouts):
            # Close-up on_roof / overcast callout fallback: relax bg cutoff while blocking smooth bright sky
            sky_like = np.zeros((h, w), dtype=bool)
            sky_h = int(0.22 * h)
            sky_like[:sky_h, :] = (rel_lum[:sky_h, :] >= 0.84) & (gmag[:sky_h, :] <= 4.5)
            roof_raw = valid & (~sky_like) & ((p_clean + p_snow) >= 0.22) & (p_bg <= 0.78)
    elif has_roi and float(roof_raw.sum()) / valid_px < 0.22:
        # Customer explicitly outlined a distant/hazy roof: relax FPN cutoff inside the outline
        roof_raw = valid & (((p_clean + p_snow) >= 0.18) | (p_bg <= 0.85))

    if frost_prob is not None:
        p_bare_est = np.clip(p_clean - frost_prob, 0.0, 1.0)
        snow_raw = (
            roof_raw
            & (p_bg <= cfg.max_viol_bg_prob)
            & (
                ((pred == 2) & (p_snow >= cfg.pixel_snow_thresh))
                | (
                    (p_snow >= cfg.corn_heavy_pixel_thresh)
                    & (p_snow >= p_bare_est)
                    & ((p_snow + frost_prob) >= 0.55)
                )
            )
        )
    else:
        snow_raw = roof_raw & (pred == 2) & (p_snow >= cfg.pixel_snow_thresh) & (p_bg <= cfg.max_viol_bg_prob)
    if not has_roi:
        roof_raw, snow_raw = _rescue_contiguous_on_roof_snowbank(
            rgb, gray, rel_lum, gmag, roof_raw, snow_raw, valid, vp
        )

    snow_smooth = (
        cv2.morphologyEx(
            snow_raw.astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        > 0
    ) & roof_raw

    # Multi-component roof evaluation with central-lower target roof spatial & depth-plane prior
    kept_roof_mask = roof_raw
    candidate_count = int(roof_raw.any())
    ambiguous_multi_roof = False
    depth_isolated_bg_roofs = 0

    if not has_roi and candidate_count:
        # Gently bridge 5px dark ridge/walkway splits belonging to the same roof before component labeling
        roof_grouped = cv2.morphologyEx(
            roof_raw.astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        n, labels, stats, centers = cv2.connectedComponentsWithStats(roof_grouped)
        areas = stats[:, cv2.CC_STAT_AREA]
        largest_id = 1 + int(np.argmax(areas[1:])) if n > 1 else 0
        min_comp_px = frame_px * max(cfg.min_roof_comp_frame_frac, cfg.min_roof_frac)

        raw_cands: list[dict] = []
        for cid in range(1, n):
            comp = (labels == cid) & roof_raw
            c_px = int(comp.sum())
            if c_px == 0:
                continue
            ys_c, xs_c = np.nonzero(comp)
            cx_norm = float(xs_c.mean()) / float(max(w, 1))
            cy_norm = float(ys_c.mean()) / float(max(h, 1))
            y0_norm = float(ys_c.min()) / float(max(h, 1))
            _, preview_box = compute_target_roof_spatial_prior(comp, callout_boxes, has_central_competitor=False)
            hits_callout = bool(
                callout_boxes
                and any(
                    preview_box[0] <= 0.5 * (ax1 + ax2) <= preview_box[2]
                    and preview_box[1] <= 0.5 * (ay1 + ay2) <= preview_box[3]
                    for ax1, ay1, ax2, ay2 in callout_boxes
                )
            )
            is_central_callout = hits_callout and c_px >= 0.012 * frame_px

            if cid != largest_id and not is_central_callout and c_px < min_comp_px:
                continue
            if cid != largest_id and not is_central_callout and float(p_bg[comp].mean()) > 0.16:
                continue
            # Filter street/sidewalk/chimney-cap snow at bottom 18% of oblique views when a larger roof exists
            if (
                vp != "on_roof"
                and cid != largest_id
                and not is_central_callout
                and centers[cid, 1] > 0.80 * h
                and c_px < 0.08 * frame_px
                and float((pred[comp] == 1).mean()) < 0.08
            ):
                continue

            raw_cands.append({
                "cid": cid,
                "comp": comp,
                "c_px": c_px,
                "cx_norm": cx_norm,
                "cy_norm": cy_norm,
                "y0_norm": y0_norm,
            })

        central_ids = {
            c["cid"]
            for c in raw_cands
            if (
                c["c_px"] >= 0.032 * frame_px
                and 0.24 <= c["cy_norm"] <= 0.76
                and 0.20 <= c["cx_norm"] <= 0.80
                and c["y0_norm"] < 0.72
            )
        }

        comp_records: list[dict] = []
        for c in raw_cands:
            cid = c["cid"]
            comp = c["comp"]
            c_px = c["c_px"]
            rec = _analyze_roof_component(
                comp, snow_smooth, rgb, gray, rel_lum, gmag, green_excess, sat, p_snow, cfg.seam_min_roof_scale_px
            )
            rec["cid"] = cid
            rec["cy_norm"] = c["cy_norm"]
            rec["comp_mask"] = comp
            has_central_competitor = any(oid != cid for oid in central_ids)
            spatial_mult, b_box = compute_target_roof_spatial_prior(
                comp, callout_boxes=callout_boxes, has_central_competitor=has_central_competitor
            )
            roof_conf = 1.0 - float(p_bg[comp].mean())
            comp_depth_med = float(np.median(depth_hw[comp])) if depth_hw is not None else None
            rec["depth_med"] = comp_depth_med
            if comp_depth_med is not None and vp != "on_roof":
                # Higher normalized inverse depth = closer foreground target building
                depth_mult = float(np.clip(0.75 + 0.50 * comp_depth_med, 0.75, 1.25))
            else:
                depth_mult = 1.0
            rec["target_rank"] = float(c_px) * roof_conf * spatial_mult * depth_mult
            rec["building_box"] = b_box
            comp_records.append(rec)

        candidate_count = len(comp_records)
        if comp_records:
            comp_records.sort(key=lambda r: r["target_rank"], reverse=True)
            primary = comp_records[0]
            # Exclude distant background roofs separated in inverse-depth plane from multi-roof conflict
            if depth_hw is not None and vp != "on_roof" and primary.get("depth_med") is not None:
                p_depth = float(primary["depth_med"])
                depth_isolated_bg_roofs = sum(
                    1
                    for r in comp_records[1:]
                    if r.get("depth_med") is not None and float(r["depth_med"]) < p_depth - 0.18
                )
                major = [
                    r
                    for r in comp_records
                    if r["roof_px"] >= 0.055 * frame_px
                    and (
                        r["cid"] == primary["cid"]
                        or r.get("depth_med") is None
                        or float(r["depth_med"]) >= p_depth - 0.18
                    )
                ]
            else:
                major = [r for r in comp_records if r["roof_px"] >= 0.055 * frame_px]

            # Check multi-roof conflict among major independent buildings in the same depth plane
            if len(major) >= 2 and primary["roof_px"] < 2.4 * major[1]["roof_px"]:
                has_heavy_snow = any(
                    r["per_roof_fill"] >= 0.25 and r["matte_dome_in_snow"] >= 0.30 for r in major
                )
                has_clear_major = any(
                    r["per_roof_fill"] < 0.12 or r["matte_dome_in_snow"] < 0.20 for r in major
                )
                ambiguous_multi_roof = has_heavy_snow and has_clear_major

            kept_roof_mask = primary["comp_mask"]
            # Reunite sibling fragments of the SAME building roof split by bare tree branches or dormers
            if vp != "on_roof" and n > 2 and int(kept_roof_mask.sum()) < int(0.045 * frame_px):
                pys, pxs = np.nonzero(kept_roof_mask)
                px0, py0, px1, py1 = int(pxs.min()), int(pys.min()), int(pxs.max()) + 1, int(pys.max()) + 1
                p_cy = float(pys.mean())
                p_d = primary.get("depth_med")
                min_sib_px = max(32, int(0.0015 * frame_px))
                max_h_gap_tight = max(36, int(0.11 * w))
                max_h_gap_base = max(36, int(0.14 * w))
                max_h_gap = max(48, int(0.24 * w)) if (depth_hw is not None and p_d is not None) else max_h_gap_base
                max_v_diff = max(int(0.09 * h), int(0.85 * max(1, py1 - py0)))
                sib_items: list[dict] = []
                for scid in range(1, n):
                    if scid == primary["cid"]:
                        continue
                    scomp = (labels == scid) & roof_raw
                    s_px = int(scomp.sum())
                    s_bg = float(p_bg[scomp].mean()) if s_px > 0 else 1.0
                    if s_px < min_sib_px or s_bg > 0.46:
                        continue
                    sys, sxs = np.nonzero(scomp)
                    sx0, sy0, sx1, sy1 = int(sxs.min()), int(sys.min()), int(sxs.max()) + 1, int(sys.max()) + 1
                    if sy0 >= int(0.80 * h) and py0 < int(0.65 * h):
                        continue
                    sib_items.append({
                        "mask": scomp,
                        "bg": s_bg,
                        "box": (sx0, sy0, sx1, sy1),
                        "cy": float(sys.mean()),
                        "depth": float(np.median(depth_hw[scomp])) if depth_hw is not None else None,
                    })
                merged = kept_roof_mask.copy()
                added_sibling = False
                used = [False] * len(sib_items)
                # Iteratively attach closest aligned bay first (handles multi-dormer facades receding in depth)
                for _ in range(len(sib_items)):
                    progressed = False
                    order = sorted(
                        (i for i in range(len(sib_items)) if not used[i]),
                        key=lambda i: max(0, max(px0, sib_items[i]["box"][0]) - min(px1, sib_items[i]["box"][2])),
                    )
                    for i in order:
                        sx0, sy0, sx1, sy1 = sib_items[i]["box"]
                        h_gap = max(0, max(px0, sx0) - min(px1, sx1))
                        v_ov = min(py1, sy1) - max(py0, sy0)
                        if h_gap > max_h_gap or v_ov < -int(0.03 * h) or abs(sib_items[i]["cy"] - p_cy) > max_v_diff:
                            continue
                        if depth_hw is not None and p_d is not None and sib_items[i]["depth"] is not None:
                            min_h = max(1, min(py1 - py0, sy1 - sy0))
                            same_roofline = (
                                h_gap <= max_h_gap_tight
                                and v_ov >= int(0.45 * min_h)
                                and sib_items[i]["bg"] <= 0.20
                            )
                            if same_roofline:
                                depth_tol = 0.34
                            elif h_gap > max_h_gap_base:
                                depth_tol = 0.08
                            else:
                                depth_tol = 0.10
                            if abs(sib_items[i]["depth"] - float(p_d)) > depth_tol:
                                continue
                        merged |= sib_items[i]["mask"]
                        px0, py0 = min(px0, sx0), min(py0, sy0)
                        px1, py1 = max(px1, sx1), max(py1, sy1)
                        used[i] = True
                        added_sibling = True
                        progressed = True
                    if not progressed:
                        break
                if added_sibling:
                    kept_roof_mask = merged
                    best = _analyze_roof_component(
                        kept_roof_mask, snow_smooth, rgb, gray, rel_lum, gmag, green_excess, sat, p_snow, cfg.seam_min_roof_scale_px
                    )
                else:
                    best = primary
            else:
                best = primary
        else:
            best = _analyze_roof_component(
                kept_roof_mask, snow_smooth, rgb, gray, rel_lum, gmag, green_excess, sat, p_snow, cfg.seam_min_roof_scale_px
            )
    else:
        best = _analyze_roof_component(
            kept_roof_mask, snow_smooth, rgb, gray, rel_lum, gmag, green_excess, sat, p_snow, cfg.seam_min_roof_scale_px
        )

    if kept_roof_mask.any():
        _, target_building_box_xyxy = compute_target_roof_spatial_prior(
            kept_roof_mask, callout_boxes=callout_boxes, has_central_competitor=False
        )
    else:
        target_building_box_xyxy = None

    soft_eave_info = (
        _compute_soft_roof_eave_metrics(
            kept_roof_mask=kept_roof_mask,
            snow_smooth=snow_smooth,
            p_bg=p_bg,
            p_clean=p_clean,
            rel_lum=rel_lum,
            sat=sat,
            rf=rf,
            depth_hw=depth_hw,
            excl=excl,
        )
        if (roof_type == "soft" and not has_roi and kept_roof_mask.any())
        else {
            "soft_eave_clean_frac": 0.0,
            "soft_lower_eave_clean_frac": 0.0,
            "soft_lateral_eave_max_clean_frac": 0.0,
            "soft_eave_max_clean_frac": 0.0,
            "soft_eave_snow_frac": 0.0,
            "soft_bilateral_eave_apron_cleared": False,
            "soft_outer_apron_bot_frac": 0.0,
            "soft_outer_apron_lr_max_frac": 0.0,
            "soft_flat_parapet_interior": False,
            "soft_night_warm_snow_eave": False,
        }
    )

    roof_frac = float(kept_roof_mask.sum()) / max(int((~excl).sum()), 1)
    bg_out = (~excl) & (~roof_raw)
    bg_purity = float(p_bg[bg_out].mean()) if bg_out.any() else 1.0
    bank = best["qualifying_snow_mask"]

    cond = p_snow / np.maximum(p_clean + p_snow, 1e-5)
    global_snow_frac = float((kept_roof_mask & snow_smooth).sum()) / max(int(kept_roof_mask.sum()), 1)
    if kept_roof_mask.any():
        vals = cond[kept_roof_mask]
        raw_score = float(
            np.clip(
                0.45 * global_snow_frac + 0.25 * float(vals.mean()) + 0.30 * float(np.percentile(vals, 85)),
                0.0,
                1.0,
            )
        )
        ys_k, xs_k = np.nonzero(kept_roof_mask)
        cy_norm = float(ys_k.mean()) / float(h)
        bbox_aspect = float(xs_k.max() - xs_k.min() + 1) / float(max(int(ys_k.max() - ys_k.min() + 1), 1))
    else:
        raw_score = 0.0
        cy_norm = 0.5
        bbox_aspect = 1.0

    # Zero-FLOP 768-D DINOv2 patch token pooling on target roof
    comp_snow_m = kept_roof_mask & snow_smooth
    comp_clean_m = kept_roof_mask & (~snow_smooth)
    roi_token_vec = pool_roi_patch_tokens(
        patch_tokens=patch_tokens,
        snow_mask=comp_snow_m if comp_snow_m.any() else kept_roof_mask,
        clean_mask=comp_clean_m,
    )

    tabular_features = {
        "log_roof_frac": math.log(max(roof_frac, 1e-4)),
        "bbox_aspect": bbox_aspect,
        "cy_norm": cy_norm,
        "vp_on_roof": 1.0 if vp == "on_roof" else 0.0,
        "vp_cctv": 1.0 if vp == "cctv_overlook" else 0.0,
        "vp_elevated": 1.0 if vp == "elevated_oblique" else 0.0,
        "per_roof_fill": best["per_roof_fill"],
        "largest_blob_fill": best["largest_blob_fill"],
        "blob_dominance": best["blob_dominance"],
        "fragmentation_count": float(best["fragmentation_count"]),
        "granulometry_02": best["granulometry_02"],
        "granulometry_05": best["granulometry_05"],
        "granulometry_10": best["granulometry_10"],
        "core_thickness": best["core_thickness"],
        "solidity": best["solidity"],
        "clean_gap_in_hull": best["clean_gap_in_hull"],
        "seam_r_global": best["seam_r_global"],
        "seam_algn_blk": best["seam_algn_blk"],
        "seam_fft_dir": best["seam_fft_dir"],
        "seam_radon_hp": best["seam_radon_hp"],
        "blob_median_green_excess": best["blob_median_green_excess"],
        "blob_median_sat": best["blob_median_sat"],
        "mean_snow_prob": best["mean_snow_prob"],
    }

    # Optional 4-class CORN outputs (`frost_prob` = legal <5cm frost, `eave_prob` = neural eave band)
    if frost_prob is not None and kept_roof_mask.any():
        thin_frost_mask = kept_roof_mask & (~snow_smooth) & (frost_prob >= 0.35) & (frost_prob >= p_snow)
        thin_frost_frac = float(thin_frost_mask.sum()) / float(max(int(kept_roof_mask.sum()), 1))
    else:
        thin_frost_mask = None
        thin_frost_frac = 0.0

    if eave_prob is not None and kept_roof_mask.any():
        neural_eave = kept_roof_mask & (eave_prob >= 0.35)
        neural_eave_snow_fill = (
            float((neural_eave & snow_smooth).sum()) / float(int(neural_eave.sum()))
            if neural_eave.any()
            else 0.0
        )
    else:
        neural_eave_snow_fill = 0.0

    target_roof_depth_med: float | None = None
    eave_depth_drop: float | None = None
    if depth_hw is not None and kept_roof_mask.any():
        target_roof_depth_med = round(float(np.median(depth_hw[kept_roof_mask])), 4)
        dy0 = max(8, int(round(0.018 * h)))
        dy1 = max(dy0 + 16, int(round(0.075 * h)))
        col_has = kept_roof_mask.any(axis=0)
        if col_has.any():
            y_bot = h - 1 - np.argmax(kept_roof_mask[::-1, :], axis=0)
            yy = np.arange(h, dtype=np.int32)[:, None]
            below_band = (
                col_has[None, :]
                & (yy >= (y_bot[None, :] + dy0))
                & (yy <= (y_bot[None, :] + dy1))
                & (~kept_roof_mask)
                & (~excl)
            )
            if int(below_band.sum()) >= 24:
                eave_depth_drop = round(target_roof_depth_med - float(np.median(depth_hw[below_band])), 4)

    return {
        "has_roi": has_roi,
        "has_callouts": has_callouts,
        "ambiguous_multi_roof": ambiguous_multi_roof,
        "depth_isolated_bg_roofs": depth_isolated_bg_roofs,
        "target_roof_depth_med": target_roof_depth_med,
        "eave_depth_drop": eave_depth_drop,
        **soft_eave_info,
        "roof_frac": roof_frac,
        "roof_area_pct": round(roof_frac * 100.0, 2),
        "roof_scale_px": best["roof_scale_px"],
        "n_roof_components": candidate_count,
        "global_snow_frac": global_snow_frac,
        "snow_frac": best["per_roof_fill"],
        "thin_frost_frac": thin_frost_frac,
        "thin_frost_mask": thin_frost_mask,
        "neural_eave_snow_fill": round(neural_eave_snow_fill, 4),
        "bridged_panel_fill": best["bridged_panel_fill"],
        "largest_blob_fill": best["largest_blob_fill"],
        "blob_dominance": best["blob_dominance"],
        "small_frags": best["small_frags"],
        "p_hull": best["p_hull"],
        "solidity": best["solidity"],
        "ragged": best["ragged"],
        "lum_std": best["lum_std"],
        "clean_gap_in_hull": best["clean_gap_in_hull"],
        "eave_edge_contact": best["eave_edge_contact"],
        "edge_snow_fill": best["edge_snow_fill"],
        "eave_matte_fill": best["eave_matte_fill"],
        "mask_cleanliness_score": best["mask_cleanliness_score"],
        "granulometry_02": best["granulometry_02"],
        "granulometry_05": best["granulometry_05"],
        "granulometry_10": best["granulometry_10"],
        "core_thickness": best["core_thickness"],
        "matte_dome_in_snow": best["matte_dome_in_snow"],
        "matte_dome_on_roof": best["matte_dome_on_roof"],
        "dark_or_edge_break": best["dark_or_edge_break"],
        "snow_grad_med": best["snow_grad_med"],
        "snow_rel_lum_p25": best["snow_rel_lum_p25"],
        "seam_r_global": best["seam_r_global"],
        "seam_algn_blk": best["seam_algn_blk"],
        "seam_fft_dir": best["seam_fft_dir"],
        "seam_radon_hp": best["seam_radon_hp"],
        "seam_observable": best["seam_observable"],
        "lsd_seam_count": best["lsd_seam_count"],
        "lsd_seam_norm_len": best["lsd_seam_norm_len"],
        "blob_median_green_excess": best["blob_median_green_excess"],
        "raw_score": raw_score,
        "bg_purity": bg_purity,
        "roof_mask": kept_roof_mask,
        "target_building_box_xyxy": target_building_box_xyxy,
        "largest_blob_frame_frac": float(bank.sum()) / frame_px,
        "viol_mask": bank if bank.any() else comp_snow_m,
        "roi_token_vec": roi_token_vec,
        "tabular_features": tabular_features,
    }
