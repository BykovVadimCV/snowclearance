"""Track 07 trainer for FusedRoofVerifier (`interior.npz`, `edge.npz`, `fusion.npy`).

Trains the three drop-in artifacts consumed by `snowclearance.inference.roof_verifier.FusedRoofVerifier`:
  - `roof_verifier_interior.npz`: 396-D linear roof-vs-background verifier (`384` DINOv2 patch token +
    `12` depth/planarity/RGB/roof features) with explicit sky, courtyard, and foreground-balcony negatives.
  - `roof_verifier_edge.npz`: 396-D boundary/hard-negative verifier focused on roof-rim bands and `v8.2`
    false-positive bleed (sky, foreground balconies, courtyard snow piles, frame-edge slivers).
  - `roof_verifier_fusion.npy`: 4-element constrained fusion vector `[w_v82, w_int, w_edge, bias]` fit on
    building-disjoint validation logits so fusion weights never overfit in-sample head predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..inference.roof_verifier import (
    DEPTH_FEAT_INDICES,
    FusedRoofVerifier,
    _logit,
    _sigmoid,
    extract_depth_rgb_features,
)


def build_hard_negative_zones(
    rgb_392: np.ndarray,
    depth_392: np.ndarray,
    roof_gt_392: np.ndarray,
    p_v82_392: np.ndarray,
    bucket: str = "elevated_oblique",
) -> dict[str, np.ndarray]:
    """Identify explicit sky, foreground-balcony, frame-edge, and v8.2-bleed hard-negative masks."""
    h, w = roof_gt_392.shape[:2]
    non_roof = roof_gt_392 == 0
    gray = cv2.cvtColor(rgb_392, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gmag = np.hypot(
        cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16.0,
        cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 16.0,
    )

    sky_band = np.zeros((h, w), dtype=bool)
    if bucket != "on_roof":
        sky_band[: max(1, int(round(0.24 * h))), :] = True
    sky_neg = non_roof & sky_band & (gmag <= 12.0)

    # Foreground balconies / railings / near-camera structures sit in lower/side frame with high inverse depth
    fg_band = np.zeros((h, w), dtype=bool)
    fg_band[int(round(0.55 * h)) :, :] = True
    fg_band[:, : int(round(0.10 * w))] = True
    fg_band[:, int(round(0.90 * w)) :] = True
    balcony_fg_neg = non_roof & fg_band & (depth_392 >= 0.68)

    # Narrow 4% outer frame-edge slivers (catches edge-sliver lucky hits)
    edge_sliver = np.zeros((h, w), dtype=bool)
    bh, bw = max(4, int(round(0.04 * h))), max(4, int(round(0.04 * w)))
    edge_sliver[:bh, :] = True
    edge_sliver[-bh:, :] = True
    edge_sliver[:, :bw] = True
    edge_sliver[:, -bw:] = True
    sliver_neg = non_roof & edge_sliver

    # Any non-roof pixel where v8.2 falsely votes roof (sky bleed, courtyard snow, parking lots)
    v82_bleed_neg = non_roof & (p_v82_392 >= 0.30)

    return {
        "sky": sky_neg,
        "balcony_fg": balcony_fg_neg,
        "sliver": sliver_neg,
        "v82_bleed": v82_bleed_neg,
    }


def _gather_396_features(
    tok: np.ndarray,
    dense: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
) -> np.ndarray:
    """Gather `(N, 396)` feature vectors matching `FusedRoofVerifier._eval_depth_head` exactly."""
    if len(ys) == 0:
        return np.empty((0, 396), dtype=np.float32)
    # Bilinearly sample 28x28 tokens at (ys, xs) on the 392x392 grid (matches cv2.resize(..., (392, 392)))
    ty = np.clip((ys.astype(np.float32) + 0.5) * (28.0 / 392.0) - 0.5, 0.0, 27.0)
    tx = np.clip((xs.astype(np.float32) + 0.5) * (28.0 / 392.0) - 0.5, 0.0, 27.0)
    y0 = np.floor(ty).astype(np.int32)
    x0 = np.floor(tx).astype(np.int32)
    y1 = np.minimum(y0 + 1, 27)
    x1 = np.minimum(x0 + 1, 27)
    wy = (ty - y0)[:, None]
    wx = (tx - x0)[:, None]
    t_samp = (
        (1.0 - wy) * (1.0 - wx) * tok[y0, x0]
        + (1.0 - wy) * wx * tok[y0, x1]
        + wy * (1.0 - wx) * tok[y1, x0]
        + wy * wx * tok[y1, x1]
    )
    f_samp = dense[ys, xs][:, list(DEPTH_FEAT_INDICES)]
    return np.concatenate([t_samp, f_samp], axis=1).astype(np.float32)


def _sample_mask_coords(mask: np.ndarray, max_n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(mask)
    n = len(ys)
    if n == 0 or max_n <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    if n <= max_n:
        return ys.astype(np.int32), xs.astype(np.int32)
    idx = rng.choice(n, size=max_n, replace=False)
    return ys[idx].astype(np.int32), xs[idx].astype(np.int32)


def sample_verifier_training_pixels(
    rgb_392: np.ndarray,
    depth_map: np.ndarray,
    seg_probs_4c: np.ndarray,
    patch_tokens: np.ndarray,
    roof_gt_392: np.ndarray,
    rng: np.random.Generator,
    bucket: str = "elevated_oblique",
    n_interior_pos: int = 96,
    n_interior_neg: int = 96,
    n_edge_pos: int = 96,
    n_edge_neg: int = 128,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Sample `(X_396, y_bin, sample_weight)` batches for `interior` and `edge` linear verifiers.

    Args:
        roof_gt_392: `(392, 392)` uint8 ground truth (`0=non-roof`, `1=roof`, `255=ignore`).
    """
    tok, dense = extract_depth_rgb_features(rgb_392, depth_map, seg_probs_4c, patch_tokens)
    depth_392 = dense[:, :, 0]
    p_v82 = np.clip(dense[:, :, 12], 0.0, 1.0)

    pos_all = roof_gt_392 == 1
    neg_all = roof_gt_392 == 0
    zones = build_hard_negative_zones(rgb_392, depth_392, roof_gt_392, p_v82, bucket=bucket)
    hard_neg_union = zones["sky"] | zones["balcony_fg"] | zones["sliver"] | zones["v82_bleed"]

    # Interior head: broad roof support vs balanced general + sky/balcony/v8.2-bleed hard negatives
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    pos_int = (cv2.erode(pos_all.astype(np.uint8), k_erode) > 0) if pos_all.any() else pos_all
    if int(pos_int.sum()) < 32:
        pos_int = pos_all

    y_ip, x_ip = _sample_mask_coords(pos_int, n_interior_pos, rng)
    y_ih, x_ih = _sample_mask_coords(hard_neg_union, n_interior_neg // 2, rng)
    y_ig, x_ig = _sample_mask_coords(neg_all & (~hard_neg_union), n_interior_neg - len(y_ih), rng)

    X_int = np.concatenate(
        [
            _gather_396_features(tok, dense, y_ip, x_ip),
            _gather_396_features(tok, dense, y_ih, x_ih),
            _gather_396_features(tok, dense, y_ig, x_ig),
        ],
        axis=0,
    )
    y_int = np.concatenate(
        [
            np.ones(len(y_ip), dtype=np.int32),
            np.zeros(len(y_ih) + len(y_ig), dtype=np.int32),
        ],
        axis=0,
    )
    w_int = np.concatenate(
        [
            np.ones(len(y_ip), dtype=np.float32),
            np.full(len(y_ih), 2.0, dtype=np.float32),
            np.ones(len(y_ig), dtype=np.float32),
        ],
        axis=0,
    )

    # Edge head: roof boundary band (±24 px) + all v8.2 false-positive bleed & sky/balcony/sliver negatives
    k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))
    roof_dil = cv2.dilate(pos_all.astype(np.uint8), k_band) > 0 if pos_all.any() else pos_all
    roof_ero = cv2.erode(pos_all.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0 if pos_all.any() else pos_all
    pos_edge = pos_all & (~roof_ero)
    if int(pos_edge.sum()) < 32:
        pos_edge = pos_all
    neg_near_edge = neg_all & roof_dil

    y_ep, x_ep = _sample_mask_coords(pos_edge, n_edge_pos, rng)
    y_eb, x_eb = _sample_mask_coords(zones["v82_bleed"], n_edge_neg // 3, rng)
    y_es, x_es = _sample_mask_coords(zones["sky"] | zones["balcony_fg"] | zones["sliver"], n_edge_neg // 3, rng)
    y_er, x_er = _sample_mask_coords(neg_near_edge, max(0, n_edge_neg - len(y_eb) - len(y_es)), rng)

    X_edge = np.concatenate(
        [
            _gather_396_features(tok, dense, y_ep, x_ep),
            _gather_396_features(tok, dense, y_eb, x_eb),
            _gather_396_features(tok, dense, y_es, x_es),
            _gather_396_features(tok, dense, y_er, x_er),
        ],
        axis=0,
    )
    y_edge = np.concatenate(
        [
            np.ones(len(y_ep), dtype=np.int32),
            np.zeros(len(y_eb) + len(y_es) + len(y_er), dtype=np.int32),
        ],
        axis=0,
    )
    w_edge = np.concatenate(
        [
            np.ones(len(y_ep), dtype=np.float32),
            np.full(len(y_eb), 2.5, dtype=np.float32),
            np.full(len(y_es), 2.2, dtype=np.float32),
            np.full(len(y_er), 1.5, dtype=np.float32),
        ],
        axis=0,
    )

    return {
        "interior": (X_int, y_int, w_int),
        "edge": (X_edge, y_edge, w_edge),
    }


def _fit_l2_logreg_numpy(
    X: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    c_reg: float,
    balanced: bool = False,
    max_iter: int = 40,
) -> tuple[np.ndarray, float]:
    """Pure-NumPy damped Newton/IRLS L2 logistic regression fallback when scikit-learn is unavailable."""
    n, d = X.shape
    w_eff = sw.astype(np.float64).copy()
    if balanced:
        pos_w = float(w_eff[y == 1].sum())
        neg_w = float(w_eff[y == 0].sum())
        if pos_w > 0 and neg_w > 0:
            w_eff[y == 1] *= 0.5 * (pos_w + neg_w) / pos_w
            w_eff[y == 0] *= 0.5 * (pos_w + neg_w) / neg_w
    lam = 1.0 / max(float(c_reg), 1e-6)
    Xa = np.concatenate([X, np.ones((n, 1), dtype=np.float64)], axis=1)
    theta = np.zeros(d + 1, dtype=np.float64)
    reg_diag = np.full(d + 1, lam, dtype=np.float64)
    reg_diag[-1] = 1e-6  # do not penalize intercept
    for _ in range(max_iter):
        p = _sigmoid(Xa @ theta).astype(np.float64)
        g = Xa.T @ (w_eff * (p - y)) + reg_diag * theta
        r = w_eff * np.maximum(p * (1.0 - p), 1e-6)
        H = (Xa.T * r) @ Xa + np.diag(reg_diag)
        step = np.linalg.solve(H, g)
        theta -= step
        if float(np.linalg.norm(step)) < 1e-5:
            break
    return theta[:-1], float(theta[-1])


def fit_linear_depth_head(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    c_reg: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Fit standardized L2 logistic regression and fold the scaler analytically into raw `(w_396, bias)`."""
    Xf = np.asarray(X, dtype=np.float64)
    yf = np.asarray(y, dtype=np.int32)
    mu = Xf.mean(axis=0)
    sd = np.maximum(Xf.std(axis=0), 1e-6)
    Xs = (Xf - mu) / sd
    sw = np.ones(len(yf), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    try:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=c_reg, solver="lbfgs", max_iter=500, class_weight="balanced")
        clf.fit(Xs, yf, sample_weight=sw)
        w_scaled = clf.coef_[0].astype(np.float64)
        b_scaled = float(clf.intercept_[0])
    except ImportError:
        w_scaled, b_scaled = _fit_l2_logreg_numpy(Xs, yf, sw, c_reg=c_reg, balanced=True)

    w_raw = (w_scaled / sd).astype(np.float32)
    b_raw = float(b_scaled - np.dot(w_scaled, mu / sd))
    return w_raw, b_raw


def fit_constrained_fusion_weights(
    z_v82: np.ndarray,
    z_int: np.ndarray,
    z_edge: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    c_reg: float = 0.50,
    min_weight: float = 0.05,
    min_v82_weight: float = 0.35,
) -> np.ndarray:
    """Fit non-negative fusion weights `[w_v82, w_int, w_edge, bias]` on held-out validation logits."""
    Z = np.stack(
        [
            np.asarray(z_v82, dtype=np.float64),
            np.asarray(z_int, dtype=np.float64),
            np.asarray(z_edge, dtype=np.float64),
        ],
        axis=1,
    )
    yf = np.asarray(y, dtype=np.int32)
    sw = np.ones(len(yf), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    try:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=c_reg, solver="lbfgs", max_iter=500)
        clf.fit(Z, yf, sample_weight=sw)
        w = clf.coef_[0].astype(np.float64)
        b = float(clf.intercept_[0])
    except ImportError:
        w, b = _fit_l2_logreg_numpy(Z, yf, sw, c_reg=c_reg, balanced=False)

    w_floors = np.array([min_v82_weight, min_weight, min_weight], dtype=np.float64)
    if np.any(w < w_floors):
        w = np.maximum(w, w_floors)
        # Re-calibrate scalar bias via Newton-Raphson with fixed positive weights
        lin = Z @ w
        for _ in range(25):
            p = _sigmoid(lin + b).astype(np.float64)
            grad = float(np.sum(sw * (p - yf)))
            hess = float(np.sum(sw * p * (1.0 - p))) + 1e-6
            step = grad / hess
            b -= step
            if abs(step) < 1e-6:
                break

    return np.array([w[0], w[1], w[2], b], dtype=np.float32)


def save_fused_roof_verifier_bundle(
    out_dir: Path,
    w_int: np.ndarray,
    b_int: float,
    w_edge: np.ndarray,
    b_edge: float,
    fusion_w: np.ndarray,
    metadata: dict | None = None,
) -> dict[str, str]:
    """Save `roof_verifier_{interior,edge}.npz` + `roof_verifier_fusion.npy` and verify round-trip loading."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    int_path = out_dir / "roof_verifier_interior.npz"
    edge_path = out_dir / "roof_verifier_edge.npz"
    fus_path = out_dir / "roof_verifier_fusion.npy"

    np.savez(int_path, depth0=np.asarray(w_int, dtype=np.float32), depth1=np.float32(b_int))
    np.savez(edge_path, depth0=np.asarray(w_edge, dtype=np.float32), depth1=np.float32(b_edge))
    np.save(fus_path, np.asarray(fusion_w, dtype=np.float32).reshape(4))

    # Smoke-test round-trip load through production FusedRoofVerifier
    verifier = FusedRoofVerifier(int_path, edge_path, fus_path, depth_runner=None)
    assert verifier.fusion_w.shape == (4,)
    assert verifier.interior["depth"][0].shape == (396,)
    assert verifier.edge["depth"][0].shape == (396,)

    meta_path = out_dir / "roof_verifier_manifest.json"
    meta_payload = {
        "interior_npz": int_path.name,
        "edge_npz": edge_path.name,
        "fusion_npy": fus_path.name,
        "fusion_weights": [round(float(v), 5) for v in verifier.fusion_w],
        "feature_dim": 396,
        "depth_feat_indices": list(DEPTH_FEAT_INDICES),
        **(metadata or {}),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return {
        "interior_npz": str(int_path),
        "edge_npz": str(edge_path),
        "fusion_npy": str(fus_path),
        "manifest": str(meta_path),
    }


def eval_verifier_logits_on_pixels(
    tok: np.ndarray,
    dense: np.ndarray,
    w: np.ndarray,
    b: float,
    ys: np.ndarray,
    xs: np.ndarray,
) -> np.ndarray:
    """Evaluate raw logit `X @ w + b` on sampled `(ys, xs)` coordinates."""
    X = _gather_396_features(tok, dense, ys, xs)
    if len(X) == 0:
        return np.empty(0, dtype=np.float32)
    return (X @ w.astype(np.float32) + np.float32(b)).astype(np.float32)


__all__ = [
    "build_hard_negative_zones",
    "eval_verifier_logits_on_pixels",
    "fit_constrained_fusion_weights",
    "fit_linear_depth_head",
    "sample_verifier_training_pixels",
    "save_fused_roof_verifier_bundle",
]
