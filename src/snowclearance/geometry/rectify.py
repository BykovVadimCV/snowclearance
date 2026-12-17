"""Perspective slope rectification, Jacobian pixel-area weights, and standing-seam vanishing points.

Ported and adapted from BykovVadimCV/RoofCheck/roofcheck/rectify.py (commercial-safe OpenCV/NumPy).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Rectified:
    image: np.ndarray
    valid: np.ndarray
    M: np.ndarray
    area_photo: np.ndarray


def rectify_quad(
    img: np.ndarray,
    quad: np.ndarray,
    ignore: np.ndarray | None = None,
    px_per_unit: float | None = None,
) -> Rectified:
    q = np.asarray(quad, np.float32)
    w = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    W_r = max(16, int(round(px_per_unit * w)) if px_per_unit else int(round(w)))
    H_r = max(16, int(round(h)))
    dst = np.float32([[0, H_r - 1], [W_r - 1, H_r - 1], [W_r - 1, 0], [0, 0]])
    M = cv2.getPerspectiveTransform(q, dst)
    out = cv2.warpPerspective(img, M, (W_r, H_r), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    src_ok = np.full(img.shape[:2], 255, np.uint8)
    if ignore is not None:
        src_ok[ignore > 0] = 0
    valid = cv2.warpPerspective(src_ok, M, (W_r, H_r), flags=cv2.INTER_NEAREST, borderValue=0)
    return Rectified(out, valid, M, pixel_area(img.shape, q, M))


def pixel_area(shape: tuple[int, ...], quad: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Relative surface area of each photo pixel inside `quad` via |det J| of `photo -> rectified`."""
    H, W = shape[:2]
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
    w = np.maximum(np.abs(g * xs + h * ys + i), 1e-6) * np.where((g * xs + h * ys + i) >= 0, 1.0, -1.0)
    u = a * xs + b * ys + c
    v = d * xs + e * ys + f
    dudx = (a * w - u * g) / (w * w)
    dudy = (b * w - u * h) / (w * w)
    dvdx = (d * w - v * g) / (w * w)
    dvdy = (e * w - v * h) / (w * w)
    J = np.abs(dudx * dvdy - dudy * dvdx)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(quad).astype(np.int32)], 1)
    J *= m
    s = float(J.sum())
    return (J / s).astype(np.float32) if s > 0 else J.astype(np.float32)


def detect_lsd_segments(gray_u8: np.ndarray) -> np.ndarray:
    lsd = cv2.createLineSegmentDetector()
    res = lsd.detect(gray_u8)
    s = res[0] if res is not None else None
    return np.zeros((0, 4), dtype=np.float32) if s is None else s.reshape(-1, 4).astype(np.float32)


def segment_angles_deg(seg: np.ndarray) -> np.ndarray:
    """Direction in [0, 180) degrees counter-clockwise from image x-axis (y up)."""
    x1, y1, x2, y2 = seg.T
    return np.degrees(np.arctan2(-(y2 - y1), x2 - x1)) % 180.0


def detect_parallel_seam_ribs(
    rgb: np.ndarray,
    region_mask: np.ndarray,
    roof_scale_px: float,
) -> dict:
    """Detect parallel/converging standing-seam rib lines inside `region_mask` using LSD.

    Standing seams form a dominant non-horizontal family of straight lines slicing across the slope.
    """
    if not region_mask.any() or roof_scale_px < 75.0:
        return {"lsd_seam_count": 0, "lsd_seam_norm_len": 0.0, "lsd_peak_deg": 0.0}

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    x, y, bw, bh = cv2.boundingRect(region_mask.astype(np.uint8))
    pad = 6
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + bw + pad), min(H, y + bh + pad)
    sub_g = gray[y0:y1, x0:x1]
    sub_m = cv2.erode(region_mask[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(sub_m.sum()) < 150:
        sub_m = region_mask[y0:y1, x0:x1]

    seg = detect_lsd_segments(sub_g)
    if len(seg) == 0:
        return {"lsd_seam_count": 0, "lsd_seam_norm_len": 0.0, "lsd_peak_deg": 0.0}

    mid = np.rint(0.5 * (seg[:, :2] + seg[:, 2:])).astype(int)
    sh, sw = sub_g.shape
    mid[:, 0] = np.clip(mid[:, 0], 0, sw - 1)
    mid[:, 1] = np.clip(mid[:, 1], 0, sh - 1)

    L = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    min_len = max(16.0, min(42.0, 0.11 * roof_scale_px))
    ok = sub_m[mid[:, 1], mid[:, 0]] & (L >= min_len)

    ang = segment_angles_deg(seg)
    # Exclude near-horizontal eaves/snow-retention rails (within 13 deg of horizontal)
    non_horiz = (ang >= 13.0) & (ang <= 167.0)
    sel = ok & non_horiz
    if int(sel.sum()) < 4:
        return {"lsd_seam_count": int(sel.sum()), "lsd_seam_norm_len": 0.0, "lsd_peak_deg": 0.0}

    hist, edges = np.histogram(ang[sel], bins=36, range=(0.0, 180.0), weights=L[sel])
    peak_idx = int(np.argmax(hist))
    peak_deg = float(edges[peak_idx] + 2.5)

    # Circular distance on [0, 180) allowing +-16 deg perspective fan toward vanishing point
    diff = np.abs(ang - peak_deg)
    circ_diff = np.minimum(diff, 180.0 - diff)
    fam = sel & (circ_diff <= 16.0)
    n_ribs = int(fam.sum())
    norm_len = float(L[fam].sum()) / max(roof_scale_px, 1.0)
    return {
        "lsd_seam_count": n_ribs,
        "lsd_seam_norm_len": round(norm_len, 3),
        "lsd_peak_deg": round(peak_deg, 1),
    }
