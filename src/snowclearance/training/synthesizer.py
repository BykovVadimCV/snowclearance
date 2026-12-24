"""Physically-grounded Phase 2 dataset synthesizer & Roof-on-Winter-Street Copy-Paste engine.

Commercial-safe (pure NumPy/OpenCV; zero non-commercial depth/segmentation weights or unfiltered COCO).

Addresses the three exact failure modes observed in the Stage 1 Colab run:
  1) Street/sidewalk winter snow bleed (`00007` / `9edb2675`): `paste_roof_onto_winter_background()`
     composites segmented roof polygons onto commercial-safe winter streets/courtyards (`Boreas CC BY 4.0`,
     `Wikimedia CC0/CC BY`, `COCO license in {4,7,8}`) with all non-roof winter snow strictly labeled `class 0`.
  2) `<5 cm` legal frost false positives (`794`, `795`, `797`, `b68864c7`): `synthesize_thin_frost_class2()`
     uses Perovich two-flux translucency (`alpha = beta*D / (1 + beta*D)`) plus preserved standing-seam rib
     lines and panel-wise shovel-scrape streaks, supervising pixels as `class 2 (thin_frost_ribs_visible)` so
     frost stops colliding with `bare_roof (1)` or `heavy_snow (3)`.
  3) Eave snowbank & heavy snow dome recall (`4fc275a1`, `webp_workers`): `synthesize_heavy_snow_class3()`
     generates smooth low-gradient high-albedo snow blankets and eave-hugging drifts (`class 3`), while
     `derive_eave_edge_band()` builds the outer/lower eave rim target for `2.5x` boundary loss weighting.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage as ndi

from ..preprocessing.overlays import detect_overlay_mask
from .config import IGNORE_INDEX


def apply_winter_cctv_haze(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Hostmatch-style winter overcast haze, slight optical downscale blur, and JPEG contrast compression."""
    h, w = rgb.shape[:2]
    f = rgb.astype(np.float32) / 255.0
    if rng.random() < 0.55:
        s = float(rng.uniform(0.52, 0.86))
        small = cv2.resize(f, (max(64, round(w * s)), max(64, round(h * s))), interpolation=cv2.INTER_AREA)
        f = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    gray = f.mean(axis=2, keepdims=True)
    f = gray + float(rng.uniform(0.45, 0.85)) * (f - gray)
    haze = float(rng.uniform(0.05, 0.24))
    veil = np.array(
        [rng.uniform(0.72, 0.84), rng.uniform(0.74, 0.86), rng.uniform(0.78, 0.90)],
        dtype=np.float32,
    )
    f = f * (1.0 - haze) + veil * haze
    contrast = float(rng.uniform(0.76, 0.96))
    f = np.clip((f - 0.5) * contrast + 0.5, 0.0, 1.0)
    return np.rint(f * 255.0).astype(np.uint8)


def _multiscale_noise(h: int, w: int, rng: np.random.Generator, scales: tuple[int, ...] = (12, 28, 64)) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    weights = [0.25, 0.35, 0.40][: len(scales)]
    for sc, wt in zip(scales, weights):
        gh, gw = max(4, h // sc), max(4, w // sc)
        grid = rng.random((gh, gw), dtype=np.float32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += wt * up
    lo, hi = float(acc.min()), float(acc.max())
    return (acc - lo) / max(hi - lo, 1e-5)


def derive_eave_edge_band(roof_mask: np.ndarray, rim_frac: float = 0.09) -> np.ndarray:
    """Compute binary eave/verge outer rim mask (uint8 0/1) for boundary-weighted loss & auxiliary eave head."""
    h, w = roof_mask.shape[:2]
    rm = roof_mask > 0
    if not rm.any():
        return np.zeros((h, w), dtype=np.uint8)
    roof_scale = max(16.0, math.sqrt(float(rm.sum())))
    r = max(3, min(26, int(round(rim_frac * roof_scale))))
    k = 2 * r + 1
    eroded = cv2.erode(rm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    rim = rm & (~eroded)
    ys, _ = np.nonzero(rm)
    y_min, y_max = int(ys.min()), int(ys.max())
    lower_cut = y_min + int(0.80 * max(1, y_max - y_min))
    lower = np.zeros((h, w), dtype=bool)
    lower[lower_cut : y_max + 1, :] = True
    band = rim | (rm & lower)
    return band.astype(np.uint8)


def synthesize_thin_frost_class2(
    rgb: np.ndarray,
    mask_4c: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize legal <5cm translucent frost / scraped residue with visible standing seams (`class 2`).

    Uses two-flux opacity alpha = beta*D / (1 + beta*D) modulated by underlying high-pass rib/seam
    gradients so dark standing-seam locks and brushed metal streaks remain visually intact.
    """
    bare = mask_4c == 1
    if int(bare.sum()) < 250:
        return rgb, mask_4c

    h, w = rgb.shape[:2]
    f_rgb = rgb.astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Extract high-pass standing-seam & structural relief so frost thins over raised seam locks
    low_g = cv2.GaussianBlur(gray, (0, 0), sigmaX=5.0)
    seam_hp = np.clip((low_g - gray) / 28.0, 0.0, 1.0)  # dark ribs/seams -> higher attenuation of frost

    # Build directional panel-wise scrape streaks + patchy frost thickness field (0..32 mm)
    noise = _multiscale_noise(h, w, rng, scales=(10, 24, 56))
    angle = float(rng.uniform(-55.0, 55.0))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    coord = xx * math.cos(math.radians(angle)) + yy * math.sin(math.radians(angle))
    pitch = float(rng.uniform(14.0, 42.0))
    panel_mod = 0.65 + 0.35 * np.sin(2.0 * math.pi * coord / pitch + float(rng.uniform(0, 6.28)))

    depth_mm = np.clip((noise * 0.70 + panel_mod * 0.30 - float(rng.uniform(0.22, 0.42))) * 45.0, 0.0, 32.0)
    # Two-flux optical translucency (Perovich 2007): partial opacity so metal & ribs show through
    beta = float(rng.uniform(0.045, 0.095))
    alpha = (beta * depth_mm) / (1.0 + beta * depth_mm)
    alpha = np.clip(alpha * (1.0 - 0.68 * seam_hp), 0.0, 0.72)

    # Match host white point (overcast cool white, never neon clipped)
    host_wp = float(np.percentile(gray, 96))
    frost_tone = np.array(
        [
            min(242.0, host_wp * float(rng.uniform(0.88, 0.96))),
            min(244.0, host_wp * float(rng.uniform(0.90, 0.97))),
            min(248.0, host_wp * float(rng.uniform(0.92, 0.99))),
        ],
        dtype=np.float32,
    )

    frost_px = bare & (alpha >= 0.14)
    if int(frost_px.sum()) < 100:
        return rgb, mask_4c

    a3 = (alpha * bare.astype(np.float32))[..., None]
    out_rgb = np.clip(f_rgb * (1.0 - a3) + frost_tone[None, None, :] * a3, 0.0, 255.0).astype(np.uint8)
    out_mask = mask_4c.copy()
    out_mask[frost_px] = 2  # class 2 = thin_frost_ribs_visible (legal <5cm!)
    return out_rgb, out_mask


def synthesize_heavy_snow_class3(
    rgb: np.ndarray,
    mask_4c: np.ndarray,
    rng: np.random.Generator,
    mode: str = "random",
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize opaque >=5cm matte snow dome or eave-hugging snowbank (`class 3`) on a bare roof.

    Modes:
      - `full_blanket`: broad opaque snowpack burying standing seams across 55-95% of roof
      - `eave_drift`: concentrated snowbank along the outer/lower eave rim (directly teaches Rule 1!)
    """
    bare = (mask_4c == 1) | (mask_4c == 2)
    if int(bare.sum()) < 250:
        return rgb, mask_4c

    h, w = rgb.shape[:2]
    if mode == "random":
        mode = "eave_drift" if rng.random() < 0.45 else "full_blanket"

    noise = _multiscale_noise(h, w, rng, scales=(18, 44, 96))
    if mode == "eave_drift":
        eave_band = derive_eave_edge_band(bare, rim_frac=float(rng.uniform(0.11, 0.20))) > 0
        seed_region = eave_band & (noise >= float(rng.uniform(0.28, 0.48)))
    else:
        seed_region = bare & (noise >= float(rng.uniform(0.15, 0.45)))

    if int(seed_region.sum()) < 120:
        return rgb, mask_4c

    # Smooth rounded snowbank boundary (quarter-ellipse falloff)
    snow_u8 = cv2.morphologyEx(
        seed_region.astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    )
    snow_u8 = cv2.morphologyEx(
        snow_u8,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    snow_m = (snow_u8 > 0) & bare
    if int(snow_m.sum()) < 120:
        return rgb, mask_4c

    dist = cv2.distanceTransform(snow_m.astype(np.uint8), cv2.DIST_L2, 5)
    soft_edge = np.clip(dist / float(rng.uniform(3.0, 7.5)), 0.0, 1.0)
    # Matte snow dome shading: broad low-frequency overcast swell (low gradient, high albedo)
    swell = _multiscale_noise(h, w, rng, scales=(48, 96))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    host_wp = max(175.0, float(np.percentile(gray, 97)))
    shade = (0.89 + 0.08 * swell)[..., None]
    snow_color = np.array(
        [host_wp * 0.94, host_wp * 0.96, min(252.0, host_wp * 0.99)],
        dtype=np.float32,
    )[None, None, :] * shade

    a3 = (soft_edge * float(rng.uniform(0.90, 0.98)))[..., None]
    out_rgb = np.clip(rgb.astype(np.float32) * (1.0 - a3) + snow_color * a3, 0.0, 255.0).astype(np.uint8)
    out_mask = mask_4c.copy()
    out_mask[snow_m & (soft_edge >= 0.35)] = 3  # class 3 = heavy_snow_violation
    # Thin 2-3px transition border marked ignore so boundaries stay crisp
    out_mask[snow_m & (soft_edge > 0.0) & (soft_edge < 0.35)] = IGNORE_INDEX
    return out_rgb, out_mask


def paste_roof_onto_winter_background(
    roof_rgb: np.ndarray,
    roof_mask_4c: np.ndarray,
    winter_bg_rgb: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Roof-on-Winter-Street Copy-Paste: pastes a segmented roof onto a snowy street/park background.

    All pixels of `winter_bg_rgb` (snowy sidewalks, winter roads, white trees, snowy courtyards)
    are strictly labeled `class 0 (non_roof_background)`, eliminating mixed-scene ground-snow bleed
    at zero runtime latency.
    """
    roof_fg = (roof_mask_4c == 1) | (roof_mask_4c == 2) | (roof_mask_4c == 3)
    if int(roof_fg.sum()) < 400:
        return roof_rgb, roof_mask_4c

    bh, bw = winter_bg_rgb.shape[:2]
    ys, xs = np.nonzero(roof_fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_rgb = roof_rgb[y0:y1, x0:x1]
    crop_m = roof_mask_4c[y0:y1, x0:x1]
    crop_fg = roof_fg[y0:y1, x0:x1].astype(np.uint8)

    ch, cw = crop_rgb.shape[:2]
    # Scale roof to occupy a realistic 18%..62% width in the upper/mid portion of the winter street frame
    target_w = int(round(bw * float(rng.uniform(0.24, 0.68))))
    scale = min(float(target_w) / max(cw, 1), (0.58 * bh) / max(ch, 1))
    nw, nh = max(32, int(round(cw * scale))), max(24, int(round(ch * scale)))

    r_rgb = cv2.resize(crop_rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    r_m = cv2.resize(crop_m, (nw, nh), interpolation=cv2.INTER_NEAREST)
    r_fg = cv2.resize(crop_fg, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0

    # Place roof in upper/mid frame so snowy sidewalks/roads sit naturally beneath it
    max_x = max(0, bw - nw)
    max_y = max(0, int(0.55 * bh) - nh // 2)
    px = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
    py = int(rng.integers(0, max(1, min(bh - nh, max_y) + 1))) if bh > nh else 0

    # Match color temperature & luminance gently to the winter host background
    bg_roi = winter_bg_rgb[py : py + nh, px : px + nw]
    r_f = r_rgb.astype(np.float32)
    bg_f = bg_roi.astype(np.float32)
    if r_fg.any():
        gain = np.clip(bg_f.mean(axis=(0, 1)) / np.maximum(r_f[r_fg].mean(axis=0), 25.0), 0.78, 1.25)
        r_f = np.clip(r_f * (0.65 + 0.35 * gain[None, None, :]), 0.0, 255.0)

    # Soft 2px alpha feather along the pasted roof boundary
    alpha = cv2.GaussianBlur(r_fg.astype(np.float32), (5, 5), 1.0)[..., None]
    out_rgb = winter_bg_rgb.copy()
    blended = np.clip(r_f * alpha + bg_f * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
    out_rgb[py : py + nh, px : px + nw] = blended

    # Background is strictly class 0 everywhere outside the pasted roof!
    out_mask = np.zeros((bh, bw), dtype=np.uint8)
    sub_mask = out_mask[py : py + nh, px : px + nw]
    sub_mask[r_fg] = r_m[r_fg]
    # Mask out any OSD timestamps on the winter background image as IGNORE_INDEX
    bg_ov, _, _ = detect_overlay_mask(winter_bg_rgb)
    out_mask[bg_ov & (out_mask == 0)] = IGNORE_INDEX
    return out_rgb, out_mask


def remap_legacy_v2_mask_to_4class(
    old_mask: np.ndarray,
    rgb_np: np.ndarray,
    regime: str = "",
) -> np.ndarray:
    """Upgrade legacy `client_synth_v2` binary masks (0=clean, 1=snow, 255=outside) to 4-class ordinal targets."""
    h, w = old_mask.shape[:2]
    ov_mask, _, _ = detect_overlay_mask(rgb_np)
    roof_known = (old_mask == 0) | (old_mask == 1)
    k_close = max(21, min(51, int(round(min(h, w) * 0.065)) | 1))
    ell_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    closed = cv2.morphologyEx(roof_known.astype(np.uint8), cv2.MORPH_CLOSE, ell_k) > 0
    filled_roof = ndi.binary_fill_holes(closed)
    border_band = (cv2.dilate(filled_roof.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & (~roof_known)

    new_mask = np.zeros((h, w), dtype=np.uint8)
    new_mask[old_mask == 0] = 1  # bare_roof
    # Thin frost / cleared_ribs_visible regimes map frosty pixels to class 2; heavy/eave regimes map to class 3
    is_frost_regime = any(tok in regime for tok in ("frost", "thin", "light", "cleared_ribs"))
    snow_cls = 2 if is_frost_regime else 3
    new_mask[old_mask == 1] = snow_cls
    if "cleared_ribs" in regime and (old_mask == 0).any():
        gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
        valid = ~ov_mask
        p95 = float(np.percentile(gray[valid] if valid.any() else gray, 95))
        rel_lum = gray / max(p95, 1.0)
        sat = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2HSV)[..., 1]
        frost_ribs = (old_mask == 0) & (rel_lum >= 0.68) & (sat <= 52)
        new_mask[frost_ribs] = 2
    new_mask[(old_mask == IGNORE_INDEX) & (filled_roof | border_band)] = IGNORE_INDEX
    new_mask[ov_mask] = IGNORE_INDEX
    return new_mask


def synthesize_wet_glare_and_worker_occlusion(
    rgb: np.ndarray,
    mask_4c: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Synthesize wet galvanized sky-glare bare metal OR worker-occluded snowbanks (`on_roof`).

    Directly targets the `00037_webp` failure mode:
      - 50% wet galvanized sky-glare: bright specular overcast reflection sheen + dark wet grooves on
        shoveled steel while keeping pixel labels strictly `1 (bare_roof)` and `tier_4=0`.
      - 50% worker-occluded snowbank + shoveled wet metal: opaque `3 (heavy_snow)` bank on upper half,
        wet specular glare `1 (bare_roof)` on lower half, and 1-2 dark + orange PPE worker silhouettes
        straddling the clearing edge labeled `0 (non_roof_background)` and `tier_4=3`.
    """
    bare = mask_4c == 1
    if int(bare.sum()) < 300:
        return rgb, mask_4c, -1

    h, w = rgb.shape[:2]
    f_rgb = rgb.astype(np.float32)

    def _apply_wet_glare(base_rgb: np.ndarray, region: np.ndarray) -> np.ndarray:
        sheen = _multiscale_noise(h, w, rng, scales=(16, 40, 88))
        yy_g, xx_g = np.mgrid[0:h, 0:w].astype(np.float32)
        ang = float(rng.uniform(-45.0, 45.0))
        coord = xx_g * math.cos(math.radians(ang)) + yy_g * math.sin(math.radians(ang))
        streak = 0.5 + 0.5 * np.sin(2.0 * math.pi * coord / float(rng.uniform(12.0, 32.0)) + float(rng.uniform(0, 6.28)))
        spec = np.clip((sheen * 0.68 + streak * 0.32 - 0.36) / 0.45, 0.0, 1.0)
        glare_luma = float(rng.uniform(188.0, 228.0))
        glare_tone = np.array([glare_luma - 3.0, glare_luma, min(244.0, glare_luma + 5.0)], dtype=np.float32)
        wet_darken = (0.72 + 0.22 * (1.0 - streak))[..., None]
        darkened = base_rgb * wet_darken
        a3 = (spec * float(rng.uniform(0.38, 0.68)) * region.astype(np.float32))[..., None]
        res = np.where(region[..., None], darkened * (1.0 - a3) + glare_tone[None, None, :] * a3, base_rgb)
        return res

    if rng.random() < 0.50:
        out_rgb = np.clip(_apply_wet_glare(f_rgb, bare), 0.0, 255.0).astype(np.uint8)
        return out_rgb, mask_4c.copy(), 0

    ys, xs = np.nonzero(bare)
    ry0, ry1 = int(ys.min()), int(ys.max())
    rx0, rx1 = int(xs.min()), int(xs.max())
    roof_h = max(1, ry1 - ry0)
    roof_w = max(1, rx1 - rx0)
    if roof_h < 24 or roof_w < 24:
        return rgb, mask_4c, -1

    y_mid = float(ry0) + float(rng.uniform(0.38, 0.62)) * float(roof_h)
    slope = float(rng.uniform(-0.18, 0.18))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    split_y = y_mid + slope * (xx - 0.5 * float(rx0 + rx1))

    upper_snow = bare & (yy < split_y - 3.0)
    lower_wet = bare & (yy > split_y + 3.0)
    if int(upper_snow.sum()) < 80 or int(lower_wet.sum()) < 80:
        return rgb, mask_4c, -1

    # Render matte snowbank on upper half and wet sky-glare on lower shoveled half
    swell = _multiscale_noise(h, w, rng, scales=(36, 78))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    host_wp = max(180.0, float(np.percentile(gray, 97)))
    snow_tone = np.array([host_wp * 0.94, host_wp * 0.96, min(252.0, host_wp * 0.99)], dtype=np.float32)
    snow_layer = snow_tone[None, None, :] * (0.90 + 0.08 * swell)[..., None]

    dist_up = cv2.distanceTransform(upper_snow.astype(np.uint8), cv2.DIST_L2, 5)
    soft_up = np.clip(dist_up / 3.5, 0.0, 1.0)[..., None] * float(rng.uniform(0.92, 0.98))
    work_rgb = _apply_wet_glare(f_rgb, lower_wet)
    work_rgb = np.where(upper_snow[..., None], work_rgb * (1.0 - soft_up) + snow_layer * soft_up, work_rgb)
    out_rgb = np.clip(work_rgb, 0.0, 255.0).astype(np.uint8)

    out_mask = mask_4c.copy()
    out_mask[bare & (~upper_snow) & (~lower_wet)] = IGNORE_INDEX
    out_mask[upper_snow & (soft_up[..., 0] >= 0.35)] = 3
    out_mask[upper_snow & (soft_up[..., 0] < 0.35)] = IGNORE_INDEX
    out_mask[lower_wet] = 1

    # Draw 1-2 worker silhouettes with orange/yellow PPE & shovel occluding the clearing boundary
    worker_u8 = np.zeros((h, w), dtype=np.uint8)
    n_workers = int(rng.integers(1, 3))
    fig_h = max(28, min(int(0.55 * roof_h), int(0.45 * h)))
    fig_w = max(12, int(0.36 * fig_h))
    for k in range(n_workers):
        cx = int(rng.uniform(rx0 + 0.22 * roof_w, rx0 + 0.78 * roof_w))
        cy = int(y_mid + slope * (cx - 0.5 * (rx0 + rx1)) - 0.10 * fig_h)
        torso_top = max(0, cy - fig_h // 2)
        torso_bot = min(h, cy + fig_h // 2)
        # Dark coat/legs silhouette
        cv2.rectangle(out_rgb, (max(0, cx - fig_w // 2), torso_top + fig_h // 6), (min(w, cx + fig_w // 2), torso_bot), (30, 34, 42), -1)
        cv2.rectangle(worker_u8, (max(0, cx - fig_w // 2), torso_top + fig_h // 6), (min(w, cx + fig_w // 2), torso_bot), 1, -1)
        # Head/hood
        head_r = max(4, fig_w // 3)
        cv2.circle(out_rgb, (cx, max(head_r, torso_top + head_r)), head_r, (230, 96, 20) if k == 0 else (28, 30, 36), -1)
        cv2.circle(worker_u8, (cx, max(head_r, torso_top + head_r)), head_r, 1, -1)
        # High-visibility orange or yellow PPE vest strips
        vest_col = (238, 108, 22) if rng.random() < 0.70 else (240, 195, 32)
        vy0 = torso_top + fig_h // 4
        vy1 = min(h, vy0 + max(8, fig_h // 3))
        cv2.rectangle(out_rgb, (max(0, cx - fig_w // 2), vy0), (min(w, cx + fig_w // 2), vy1), vest_col, -1)
        cv2.rectangle(worker_u8, (max(0, cx - fig_w // 2), vy0), (min(w, cx + fig_w // 2), vy1), 1, -1)
        # Shovel handle + orange blade
        sx_end = min(w - 1, max(0, cx + (1 if k % 2 == 0 else -1) * max(10, fig_w)))
        sy_end = min(h - 1, cy + fig_h // 3)
        cv2.line(out_rgb, (cx, cy), (sx_end, sy_end), (210, 90, 35), max(2, fig_w // 7))
        cv2.line(worker_u8, (cx, cy), (sx_end, sy_end), 1, max(2, fig_w // 7))
        sh_r = max(5, fig_w // 3)
        cv2.rectangle(out_rgb, (max(0, sx_end - sh_r), max(0, sy_end - sh_r // 2)), (min(w, sx_end + sh_r), min(h, sy_end + sh_r)), (232, 82, 22), -1)
        cv2.rectangle(worker_u8, (max(0, sx_end - sh_r), max(0, sy_end - sh_r // 2)), (min(w, sx_end + sh_r), min(h, sy_end + sh_r)), 1, -1)

    out_mask[worker_u8 > 0] = 0
    return out_rgb, out_mask, 3

