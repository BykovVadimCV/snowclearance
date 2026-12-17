"""Multi-scale native-crop oriented periodic standing-seam descriptors.

Fixes Defect C-07:
  - Expands crop size to 256x256 on near-field roofs (`roof_scale_px >= 220`), samples up to 3
    interior points, scales Gaussian detrending dynamically (`sigma_trend = clip(0.065 * scale, 5.5, 22.0)`),
    and widens autocorrelation lags to `tau in [5, 96]` px so near-field 35-90 px standing seams are
    detected cleanly while preserving the sub-4px Nyquist anti-aliasing safety brake on far CCTV roofs.
  - Fuses LSD parallel rib line coverage (`detect_parallel_seam_ribs`) to handle perspective-converging seams.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .rectify import detect_parallel_seam_ribs


def _extract_native_patch_at(
    rgb: np.ndarray,
    mask: np.ndarray,
    cy: int,
    cx: int,
    crop_size: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    h, w = mask.shape
    half = crop_size // 2
    y0 = max(0, min(h - crop_size, int(cy) - half)) if h >= crop_size else 0
    x0 = max(0, min(w - crop_size, int(cx) - half)) if w >= crop_size else 0
    y1 = min(h, y0 + crop_size)
    x1 = min(w, x0 + crop_size)

    sub_rgb = rgb[y0:y1, x0:x1]
    sub_m = mask[y0:y1, x0:x1]
    sub_gray = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    ch, cw = sub_gray.shape
    if ch < crop_size or cw < crop_size:
        pad_b = crop_size - ch
        pad_r = crop_size - cw
        sub_gray = cv2.copyMakeBorder(sub_gray, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
        sub_m = cv2.copyMakeBorder(sub_m.astype(np.uint8), 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0) > 0

    return sub_gray, sub_m, float(sub_m.mean())


def _sample_interior_centers(mask: np.ndarray, max_pts: int = 3) -> list[tuple[int, int]]:
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    centers: list[tuple[int, int]] = []
    work = dist.copy()
    min_sep = max(32, int(0.35 * math.sqrt(float(max(int(mask.sum()), 1)))))

    for _ in range(max_pts):
        idx = int(np.argmax(work))
        peak = float(work.ravel()[idx])
        if peak < 6.0:
            break
        cy, cx = np.unravel_index(idx, work.shape)
        centers.append((int(cy), int(cx)))
        cv2.circle(work, (int(cx), int(cy)), min_sep, 0.0, thickness=-1)
    return centers


def _score_single_patch(
    gray: np.ndarray,
    m_crop: np.ndarray,
    valid_frac: float,
    roof_scale_px: float,
    crop_size: int,
) -> dict | None:
    inner_m = cv2.erode(m_crop.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    eval_m = inner_m if int(inner_m.sum()) >= 256 else m_crop
    if int(eval_m.sum()) < 192:
        return None

    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 16.0
    jxx = cv2.GaussianBlur(gx * gx, (5, 5), 1.2)
    jyy = cv2.GaussianBlur(gy * gy, (5, 5), 1.2)
    jxy = cv2.GaussianBlur(gx * gy, (5, 5), 1.2)

    gxx = float(jxx[eval_m].mean())
    gyy = float(jyy[eval_m].mean())
    gxy = float(jxy[eval_m].mean())
    trace = gxx + gyy
    noise_floor = 8.0
    if trace < noise_floor:
        return None

    r_global = float(math.hypot(gxx - gyy, 2.0 * gxy) / (trace + 1e-6))
    theta_grad = 0.5 * math.atan2(2.0 * gxy, gxx - gyy)

    blk = 16
    n_valid_blk = 0
    n_aligned_blk = 0
    cos2_ref = math.cos(2.0 * theta_grad)
    sin2_ref = math.sin(2.0 * theta_grad)
    cos2_tol = math.cos(2.0 * math.radians(24.0))

    for y0 in range(0, crop_size, blk):
        for x0 in range(0, crop_size, blk):
            bm = eval_m[y0 : y0 + blk, x0 : x0 + blk]
            if float(bm.mean()) < 0.45:
                continue
            n_valid_blk += 1
            bxx = float(jxx[y0 : y0 + blk, x0 : x0 + blk][bm].mean())
            byy = float(jyy[y0 : y0 + blk, x0 : x0 + blk][bm].mean())
            bxy = float(jxy[y0 : y0 + blk, x0 : x0 + blk][bm].mean())
            btr = bxx + byy
            if btr < noise_floor:
                continue
            coh_b = math.hypot(bxx - byy, 2.0 * bxy) / (btr + 1e-6)
            if coh_b < 0.40:
                continue
            th_b = 0.5 * math.atan2(2.0 * bxy, bxx - byy)
            dot2 = math.cos(2.0 * th_b) * cos2_ref + math.sin(2.0 * th_b) * sin2_ref
            if dot2 >= cos2_tol:
                n_aligned_blk += 1

    algn_blk = float(n_aligned_blk) / float(max(n_valid_blk, 1))

    # JPEG-Notched 2D FFT Azimuthal Energy across [1/96, 1/4] cyc/px
    mean_val = float(gray[eval_m].mean())
    centered = np.where(eval_m, gray - mean_val, 0.0).astype(np.float32)
    win_1d = np.hanning(crop_size).astype(np.float32)
    spec = np.fft.fftshift(np.fft.fft2(centered * np.outer(win_1d, win_1d)))
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)

    freqs = np.fft.fftshift(np.fft.fftfreq(crop_size)).astype(np.float32)
    fx, fy = np.meshgrid(freqs, freqs)
    fr = np.hypot(fx, fy)
    min_freq = 1.0 / min(96.0, float(crop_size) * 0.6)
    band = (fr >= min_freq) & (fr <= 0.25)

    notch = np.zeros_like(band, dtype=bool)
    for k in (1, 2, 3):
        fk = k / 8.0
        notch |= (np.abs(np.abs(fx) - fk) <= 0.016) & (np.abs(fy) <= 0.022)
        notch |= (np.abs(np.abs(fy) - fk) <= 0.016) & (np.abs(fx) <= 0.022)
    band &= ~notch

    total_band_e = float(power[band].sum())
    if total_band_e > 1e-3:
        ang_f = np.arctan2(fy, fx)
        diff2 = np.cos(2.0 * (ang_f - theta_grad))
        cone = band & (diff2 >= math.cos(2.0 * math.radians(22.0)))
        fft_dir = float(power[cone].sum()) / total_band_e
    else:
        fft_dir = 0.0

    # Wide-Band Strip-Wise 1D Radon Periodicity (supports 5..96 px seam pitches!)
    rot_deg = math.degrees(theta_grad)
    M = cv2.getRotationMatrix2D((crop_size / 2.0, crop_size / 2.0), rot_deg, 1.0)
    rot_gray = cv2.warpAffine(gray, M, (crop_size, crop_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    rot_m = cv2.warpAffine(eval_m.astype(np.uint8), M, (crop_size, crop_size), flags=cv2.INTER_NEAREST, borderValue=0) > 0

    sigma_trend = float(np.clip(0.065 * roof_scale_px, 5.5, 22.0))
    strip_scores: list[float] = []
    margin = max(8, crop_size // 16)
    usable_h = crop_size - 2 * margin
    strip_h = max(16, usable_h // 3)

    for s_idx in range(3):
        sy0 = margin + s_idx * strip_h
        sy1 = min(crop_size - margin, sy0 + strip_h)
        sm = rot_m[sy0:sy1, margin : crop_size - margin]
        sg = rot_gray[sy0:sy1, margin : crop_size - margin]
        col_cnt = sm.sum(axis=0)
        valid_cols = col_cnt >= max(4, int(0.30 * (sy1 - sy0)))
        if int(valid_cols.sum()) < 40:
            strip_scores.append(0.0)
            continue

        prof = np.zeros(sg.shape[1], dtype=np.float32)
        prof[valid_cols] = (sg[:, valid_cols] * sm[:, valid_cols]).sum(axis=0) / np.maximum(col_cnt[valid_cols], 1)
        idx_all = np.arange(len(prof))
        if not valid_cols.all():
            prof[~valid_cols] = np.interp(idx_all[~valid_cols], idx_all[valid_cols], prof[valid_cols])

        p_aa = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), sigmaX=1.1, borderType=cv2.BORDER_REFLECT_101).ravel()
        p_tr = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), sigmaX=sigma_trend, borderType=cv2.BORDER_REFLECT_101).ravel()
        hp = p_aa - p_tr
        hp = hp - float(hp.mean())
        if float(np.var(hp)) < 2.5:
            strip_scores.append(0.0)
            continue

        # Anti-aliasing Nyquist guard: reject if dominant high-frequency energy is sub-4px noise
        raw_hp = (prof - p_tr) - float((prof - p_tr).mean())
        r_fft = np.abs(np.fft.rfft(raw_hp * np.hanning(len(raw_hp)))) ** 2
        r_freqs = np.fft.rfftfreq(len(raw_hp))
        sub_nyq_e = float(r_fft[r_freqs > 0.25].sum())
        seam_band_e = float(r_fft[(r_freqs >= min_freq) & (r_freqs <= 0.25)].sum())
        if sub_nyq_e > 1.5 * (seam_band_e + 1e-6):
            strip_scores.append(0.0)
            continue

        max_lag = min(96, int(len(hp) * 0.55))
        best_ac = 0.0
        for tau in range(5, max_lag + 1):
            a = hp[:-tau]
            b = hp[tau:]
            na = float(np.dot(a, a))
            nb = float(np.dot(b, b))
            denom = math.sqrt(max(na * nb, 1e-12))
            if denom > 1e-5:
                ac = float(np.dot(a, b)) / denom
                if ac > best_ac:
                    best_ac = ac
        strip_scores.append(max(0.0, min(1.0, best_ac)))

    radon_hp = float(np.median(strip_scores)) if strip_scores else 0.0
    return {
        "seam_r_global": min(1.0, max(0.0, r_global)),
        "seam_algn_blk": min(1.0, max(0.0, algn_blk)),
        "seam_fft_dir": min(1.0, max(0.0, fft_dir)),
        "seam_radon_hp": min(1.0, max(0.0, radon_hp)),
        "seam_principal_deg": rot_deg,
        "seam_crop_valid_frac": valid_frac,
    }


def compute_oriented_seam_triad(
    rgb: np.ndarray,
    snow_mask: np.ndarray,
    roof_scale_px: float,
    min_roof_scale_px: float = 110.0,
) -> dict:
    empty = {
        "seam_r_global": 0.0,
        "seam_algn_blk": 0.0,
        "seam_fft_dir": 0.0,
        "seam_radon_hp": 0.0,
        "seam_principal_deg": 0.0,
        "seam_observable": bool(roof_scale_px >= min_roof_scale_px),
        "seam_crop_valid_frac": 0.0,
        "lsd_seam_count": 0,
        "lsd_seam_norm_len": 0.0,
    }
    if not snow_mask.any() or int(snow_mask.sum()) < 220:
        return empty

    crop_size = 256 if roof_scale_px >= 220.0 else 128
    centers = _sample_interior_centers(snow_mask, max_pts=3)
    if not centers:
        return empty

    lsd_info = detect_parallel_seam_ribs(rgb, snow_mask, roof_scale_px)

    patch_results: list[dict] = []
    for cy, cx in centers:
        g, m_c, vf = _extract_native_patch_at(rgb, snow_mask, cy, cx, crop_size=crop_size)
        pr = _score_single_patch(g, m_c, vf, roof_scale_px, crop_size=crop_size)
        if pr is not None:
            patch_results.append(pr)

    if not patch_results:
        return {**empty, **lsd_info}

    best = max(
        patch_results,
        key=lambda d: d["seam_radon_hp"] * 0.55 + d["seam_r_global"] * 0.25 + d["seam_algn_blk"] * 0.20,
    )
    return {
        "seam_r_global": round(best["seam_r_global"], 4),
        "seam_algn_blk": round(best["seam_algn_blk"], 4),
        "seam_fft_dir": round(best["seam_fft_dir"], 4),
        "seam_radon_hp": round(best["seam_radon_hp"], 4),
        "seam_principal_deg": round(best["seam_principal_deg"], 1),
        "seam_observable": bool(roof_scale_px >= min_roof_scale_px),
        "seam_crop_valid_frac": round(best["seam_crop_valid_frac"], 4),
        "lsd_seam_count": lsd_info["lsd_seam_count"],
        "lsd_seam_norm_len": lsd_info["lsd_seam_norm_len"],
    }
