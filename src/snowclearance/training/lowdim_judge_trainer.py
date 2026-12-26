"""Milestone 3 Low-Dimensional Domain-Aligned Judge Trainer (Real-Neg PCA-8 + CORAL + LEACE + Symmetric Beta).

Replaces high-variance 768-D raw token fitting on scarce real-Moscow positives with an 8-D
domain-erased subspace:
  1. Real-Negative-Only PCA-8 (`U in R^{D x K}`) fit strictly on real cleared roofs.
  2. CORAL covariance alignment of synthetic (`client_synth_v2`) training rows onto real-Moscow
     covariance inside the 8-D PCA space (training-only; real inference inputs stay untouched).
  3. Exact LEACE linear concept erasure (`P_leace in R^{K x K}`, Belrose et al., 2023) projecting
     out the synthetic-vs-real linear domain direction so `Cov(P_leace z, d) == 0`.
  4. L2 Logistic + Ridge meta-scorers fit in the 8-D erased space, then folded analytically back
     into the 768-D `Phase1StackedJudge` (`roofcheck_phase2_stacked_judge_v2`) schema with zero
     runtime overhead.
  5. Symmetric Beta Calibration (`a == b`, 1-parameter temperature + intercept) fit on real-Moscow
     out-of-fold predictions with balanced class weights.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _fit_weighted_l2_logreg(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    c_reg: float = 0.25,
    max_iter: int = 40,
) -> tuple[np.ndarray, float]:
    """Pure-NumPy weighted L2 logistic regression via damped Newton-IRLS (matches sklearn L2)."""
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    sw = np.asarray(sample_weight, dtype=np.float64)
    n, d = X64.shape
    lam = 1.0 / max(float(c_reg), 1e-6)
    Xa = np.concatenate([X64, np.ones((n, 1), dtype=np.float64)], axis=1)
    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.diag([lam] * d + [1e-6])

    for _ in range(max_iter):
        z = np.clip(Xa @ theta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(sw * p * (1.0 - p), 1e-12)
        grad = Xa.T @ (sw * (p - y64)) + reg @ theta
        H = (Xa * w[:, None]).T @ Xa + reg
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        theta -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return theta[:-1], float(theta[-1])


def _fit_weighted_ridge(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    alpha: float = 10.0,
) -> tuple[np.ndarray, float]:
    """Closed-form weighted L2 Ridge regression (predicting signed target in {-1, +1})."""
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    sw = np.asarray(sample_weight, dtype=np.float64)
    n, d = X64.shape
    Xa = np.concatenate([X64, np.ones((n, 1), dtype=np.float64)], axis=1)
    reg = np.diag([float(alpha)] * d + [1e-6])
    A = (Xa * sw[:, None]).T @ Xa + reg
    b = Xa.T @ (sw * y64)
    try:
        theta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        theta = np.linalg.lstsq(A, b, rcond=None)[0]
    return theta[:-1], float(theta[-1])


def fit_real_neg_pca(X_tok_real_neg: np.ndarray, n_components: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Fit centered PCA basis strictly on real cleared-roof tokens (`mu_real`, `U_pca in R^{D x K}`)."""
    X = np.asarray(X_tok_real_neg, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("X_tok_real_neg must be a 2-D array with at least 2 rows.")
    k = min(int(n_components), X.shape[0] - 1, X.shape[1])
    mu = X.mean(axis=0)
    Xc = X - mu
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    U = vt[:k].T.copy()  # (D, K)
    return mu, U


def fit_coral_transform(
    Z_synth: np.ndarray,
    Z_real: np.ndarray,
    reg: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit CORAL covariance alignment `Z_s -> (Z_s - mu_s) @ A + mu_r` in low-dim PCA space."""
    Zs = np.asarray(Z_synth, dtype=np.float64)
    Zr = np.asarray(Z_real, dtype=np.float64)
    k = Zr.shape[1]
    mu_r = Zr.mean(axis=0)
    if Zs.shape[0] < 3:
        return mu_r.copy(), mu_r.copy(), np.eye(k, dtype=np.float64)
    mu_s = Zs.mean(axis=0)
    Cs = np.cov(Zs - mu_s, rowvar=False) + float(reg) * np.eye(k)
    Cr = np.cov(Zr - mu_r, rowvar=False) + float(reg) * np.eye(k)
    Cs = 0.5 * (Cs + Cs.T)
    Cr = 0.5 * (Cr + Cr.T)
    es, Vs = np.linalg.eigh(Cs)
    er, Vr = np.linalg.eigh(Cr)
    Cs_inv_sqrt = Vs @ np.diag(1.0 / np.sqrt(np.maximum(es, 1e-8))) @ Vs.T
    Cr_sqrt = Vr @ np.diag(np.sqrt(np.maximum(er, 1e-8))) @ Vr.T
    A = Cs_inv_sqrt @ Cr_sqrt  # row-vector right-multiply: (z - mu_s) @ A + mu_r
    return mu_s, mu_r, A


def fit_leace_eraser(Z: np.ndarray, is_synth: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """Exact closed-form LEACE projection matrix `P in R^{K x K}` erasing binary domain `is_synth`.

    Satisfies `Cov(Z @ P.T, is_synth) == 0` for any feature matrix `Z` with both domains present.
    """
    Z64 = np.asarray(Z, dtype=np.float64)
    d = np.asarray(is_synth, dtype=np.float64).reshape(-1)
    k = Z64.shape[1]
    if d.std() < 1e-8 or Z64.shape[0] < 4:
        return np.eye(k, dtype=np.float64)
    Zc = Z64 - Z64.mean(axis=0, keepdims=True)
    dc = d - d.mean()
    cov_zz = (Zc.T @ Zc) / max(len(d) - 1, 1) + float(reg) * np.eye(k)
    cov_zd = (Zc.T @ dc) / max(len(d) - 1, 1)  # (K,)
    inv_cov_zd = np.linalg.solve(cov_zz, cov_zd)
    denom = float(cov_zd @ inv_cov_zd)
    if denom < 1e-12:
        return np.eye(k, dtype=np.float64)
    P = np.eye(k, dtype=np.float64) - np.outer(cov_zd, inv_cov_zd) / denom
    return P


def fit_symmetric_beta_calibration(
    raw_probs: np.ndarray,
    y_binary: np.ndarray,
    c_reg: float = 1.0,
    eps: float = 1e-4,
) -> dict:
    """Fit 1-slope symmetric Beta Calibration (`a == b`, monotonic logit temperature + intercept)."""
    s = np.clip(np.asarray(raw_probs, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_binary, dtype=np.int32)
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    sw = np.where(y == 1, len(y) / (2.0 * n_pos), len(y) / (2.0 * n_neg))
    logit_s = np.log(s / (1.0 - s))[:, None]
    w, b = _fit_weighted_l2_logreg(logit_s, y, sw, c_reg=c_reg)
    a = max(0.05, float(w[0]))
    c = float(b)

    def _pred(v: float) -> float:
        vc = min(max(v, eps), 1.0 - eps)
        z = a * math.log(vc) - a * math.log(1.0 - vc) + c
        return float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))))

    return {
        "type": "beta_calibration_kull2017",
        "symmetric": True,
        "eps": eps,
        "C": c_reg,
        "a_log_s": round(a, 6),
        "b_neg_log_1_minus_s": round(a, 6),
        "c_intercept": round(c, 6),
        "n_fit": int(len(y)),
        "p_at_005_020_050": [round(_pred(v), 4) for v in (0.05, 0.20, 0.50)],
    }


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Handle ties with average rank
    uniq, idx, counts = np.unique(s[order], return_index=True, return_counts=True)
    for i0, cnt in zip(idx, counts):
        if cnt > 1:
            avg_r = float(np.mean(np.arange(i0 + 1, i0 + cnt + 1)))
            ranks[order[i0 : i0 + cnt]] = avg_r
    sum_pos = float(ranks[y == 1].sum())
    return float((sum_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _make_group_folds(groups: Sequence[str], y: np.ndarray, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Assign each row to a fold in `[0, n_splits)` keeping building groups disjoint and classes balanced."""
    rng = np.random.default_rng(seed)
    uniq_groups = sorted(set(str(g) for g in groups))
    g_to_idx: dict[str, list[int]] = {g: [] for g in uniq_groups}
    for i, g in enumerate(groups):
        g_to_idx[str(g)].append(i)
    pos_groups = [g for g in uniq_groups if any(y[i] == 1 for i in g_to_idx[g])]
    neg_groups = [g for g in uniq_groups if g not in set(pos_groups)]
    rng.shuffle(pos_groups)
    rng.shuffle(neg_groups)

    fold_id = np.zeros(len(y), dtype=np.int32)
    for k, g in enumerate(pos_groups):
        for i in g_to_idx[g]:
            fold_id[i] = k % n_splits
    for k, g in enumerate(neg_groups):
        for i in g_to_idx[g]:
            fold_id[i] = k % n_splits
    return fold_id


def _balanced_domain_weights(y: np.ndarray, is_synth: np.ndarray, synth_weight: float = 0.35) -> np.ndarray:
    """Balanced class weights with synthetic domain capped at `synth_weight` relative to real."""
    y_i = np.asarray(y, dtype=np.int32)
    syn = np.asarray(is_synth, dtype=bool)
    sw = np.ones(len(y_i), dtype=np.float64)
    for is_s, dom_mult in ((False, 1.0), (True, float(synth_weight))):
        m = syn if is_s else (~syn)
        if not m.any():
            continue
        n_pos = int((m & (y_i == 1)).sum())
        n_neg = int((m & (y_i == 0)).sum())
        tot = max(n_pos + n_neg, 1)
        if n_pos > 0:
            sw[m & (y_i == 1)] = dom_mult * (tot / (2.0 * n_pos))
        if n_neg > 0:
            sw[m & (y_i == 0)] = dom_mult * (tot / (2.0 * n_neg))
    return sw


def _fit_token_head_fold(
    X_tok_tr: np.ndarray,
    y_tr: np.ndarray,
    syn_tr: np.ndarray,
    n_pca: int,
    c_emb: float,
    alpha_ridge: float,
    synth_weight: float,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Fit PCA-8 (real neg) -> CORAL (synth train) -> LEACE -> (LogReg, Ridge) and fold back to 768-D."""
    real_neg = (~syn_tr) & (y_tr == 0)
    if int(real_neg.sum()) < max(n_pca + 2, 10):
        real_neg = ~syn_tr
    if int(real_neg.sum()) < max(n_pca + 2, 10):
        real_neg = np.ones(len(y_tr), dtype=bool)

    mu_real, U_pca = fit_real_neg_pca(X_tok_tr[real_neg], n_components=n_pca)
    Z_tr = (X_tok_tr - mu_real) @ U_pca  # (N, K)

    # CORAL aligns synthetic training rows onto real-Moscow covariance
    Z_aligned = Z_tr.copy()
    if syn_tr.any() and (~syn_tr).any():
        mu_s, mu_r, A_coral = fit_coral_transform(Z_tr[syn_tr], Z_tr[~syn_tr])
        Z_aligned[syn_tr] = (Z_tr[syn_tr] - mu_s) @ A_coral + mu_r

    # LEACE erases residual linear synthetic-vs-real direction
    P_leace = fit_leace_eraser(Z_aligned, syn_tr)
    Z_erased = Z_aligned @ P_leace.T

    sw = _balanced_domain_weights(y_tr, syn_tr, synth_weight=synth_weight)
    w_lr_k, b_lr_k = _fit_weighted_l2_logreg(Z_erased, y_tr, sw, c_reg=c_emb)
    w_rd_k, b_rd_k = _fit_weighted_ridge(Z_erased, np.where(y_tr == 1, 1.0, -1.0), sw, alpha=alpha_ridge)

    # Fold linear map x -> ((x - mu_real) @ U_pca @ P_leace.T) @ w_k + b_k back into D-dim weights
    M = U_pca @ P_leace.T  # (D, K)
    w_lr_d = M @ w_lr_k
    b_lr_d = float(b_lr_k - np.dot(mu_real, w_lr_d))
    w_rd_d = M @ w_rd_k
    b_rd_d = float(b_rd_k - np.dot(mu_real, w_rd_d))
    return w_lr_d, b_lr_d, w_rd_d, b_rd_d


def fit_lowdim_v9_judge(
    X_tok: np.ndarray,
    X_tab: np.ndarray,
    y: np.ndarray,
    is_synth: np.ndarray,
    groups: Sequence[str],
    feature_names: Sequence[str],
    n_pca: int = 8,
    c_emb: float = 0.25,
    c_stack: float = 0.25,
    alpha_ridge: float = 10.0,
    synth_weight: float = 0.35,
    decision_threshold: float = 0.50,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[dict, dict]:
    """Fit a drop-in `roofcheck_phase2_stacked_judge_v2` JSON using Real-Neg PCA-8 + CORAL + LEACE."""
    X_tok64 = np.asarray(X_tok, dtype=np.float64)
    X_tab64 = np.asarray(X_tab, dtype=np.float64)
    y_i = np.asarray(y, dtype=np.int32).reshape(-1)
    syn = np.asarray(is_synth, dtype=bool).reshape(-1)

    folds = _make_group_folds(groups, y_i, n_splits=n_splits, seed=seed)
    oof_e_logit = np.zeros(len(y_i), dtype=np.float64)
    oof_e_ord = np.zeros(len(y_i), dtype=np.float64)

    for f in range(n_splits):
        val_m = folds == f
        tr_m = ~val_m
        if not val_m.any() or not tr_m.any():
            continue
        w_lr, b_lr, w_rd, b_rd = _fit_token_head_fold(
            X_tok64[tr_m], y_i[tr_m], syn[tr_m],
            n_pca=n_pca, c_emb=c_emb, alpha_ridge=alpha_ridge, synth_weight=synth_weight,
        )
        oof_e_logit[val_m] = X_tok64[val_m] @ w_lr + b_lr
        oof_e_ord[val_m] = X_tok64[val_m] @ w_rd + b_rd

    oof_e_mat = np.stack([oof_e_logit, oof_e_ord], axis=1)

    # Out-of-fold stacked probabilities for honest symmetric Beta calibration
    oof_stack_p = np.zeros(len(y_i), dtype=np.float64)
    for f in range(n_splits):
        val_m = folds == f
        tr_m = ~val_m
        if not val_m.any() or not tr_m.any():
            continue
        tab_mu = X_tab64[tr_m].mean(axis=0)
        tab_sd = np.maximum(X_tab64[tr_m].std(axis=0), 1e-6)
        emb_mu = oof_e_mat[tr_m].mean(axis=0)
        emb_sd = np.maximum(oof_e_mat[tr_m].std(axis=0), 1e-6)
        X_tr_all = np.concatenate([(X_tab64[tr_m] - tab_mu) / tab_sd, (oof_e_mat[tr_m] - emb_mu) / emb_sd], axis=1)
        X_va_all = np.concatenate([(X_tab64[val_m] - tab_mu) / tab_sd, (oof_e_mat[val_m] - emb_mu) / emb_sd], axis=1)
        sw_tr = _balanced_domain_weights(y_i[tr_m], syn[tr_m], synth_weight=synth_weight)
        w_st, b_st = _fit_weighted_l2_logreg(X_tr_all, y_i[tr_m], sw_tr, c_reg=c_stack)
        oof_stack_p[val_m] = _sigmoid_arr(X_va_all @ w_st + b_st)

    # Fit symmetric Beta calibration strictly on real-Moscow OOF predictions
    real_m = ~syn
    cal_mask = real_m if (real_m.any() and len(np.unique(y_i[real_m])) > 1) else np.ones(len(y_i), dtype=bool)
    beta_cal = fit_symmetric_beta_calibration(oof_stack_p[cal_mask], y_i[cal_mask], c_reg=1.0)

    # Final fit on all rows
    final_w_lr, final_b_lr, final_w_rd, final_b_rd = _fit_token_head_fold(
        X_tok64, y_i, syn,
        n_pca=n_pca, c_emb=c_emb, alpha_ridge=alpha_ridge, synth_weight=synth_weight,
    )
    tab_mu = X_tab64.mean(axis=0)
    tab_sd = np.maximum(X_tab64.std(axis=0), 1e-6)
    emb_mu = oof_e_mat.mean(axis=0)
    emb_sd = np.maximum(oof_e_mat.std(axis=0), 1e-6)
    X_all_final = np.concatenate([(X_tab64 - tab_mu) / tab_sd, (oof_e_mat - emb_mu) / emb_sd], axis=1)
    sw_all = _balanced_domain_weights(y_i, syn, synth_weight=synth_weight)
    stack_w, stack_b = _fit_weighted_l2_logreg(X_all_final, y_i, sw_all, c_reg=c_stack)

    # OOF diagnostics
    a_cal = beta_cal["a_log_s"]
    c_cal = beta_cal["c_intercept"]
    eps = beta_cal["eps"]
    p_clip = np.clip(oof_stack_p, eps, 1.0 - eps)
    oof_cal_p = _sigmoid_arr(a_cal * np.log(p_clip) - a_cal * np.log(1.0 - p_clip) + c_cal)
    metrics = {
        "n_total": int(len(y_i)),
        "n_real": int(real_m.sum()),
        "n_real_pos": int((real_m & (y_i == 1)).sum()),
        "n_synth": int(syn.sum()),
        "n_pca": int(n_pca),
        "oof_all_roc_auc": round(_roc_auc_binary(y_i, oof_cal_p), 4),
        "oof_real_roc_auc": round(_roc_auc_binary(y_i[real_m], oof_cal_p[real_m]), 4) if real_m.any() else 0.5,
        "oof_real_tok_roc_auc": round(_roc_auc_binary(y_i[real_m], oof_e_logit[real_m]), 4) if real_m.any() else 0.5,
        "oof_real_brier": round(float(np.mean((oof_cal_p[real_m] - y_i[real_m]) ** 2)), 4) if real_m.any() else 0.0,
    }

    judge_json = {
        "schema": "roofcheck_phase2_stacked_judge_v2",
        "is_phase2_corn": True,
        "trainer": "lowdim_pca_coral_leace_v1",
        "decision_threshold": float(decision_threshold),
        "uses_roi_tokens": True,
        "tabular_feature_names": list(feature_names),
        "tab_scaler_mean": [round(float(v), 6) for v in tab_mu],
        "tab_scaler_scale": [round(float(v), 6) for v in tab_sd],
        "emb_logreg_coef": [round(float(v), 6) for v in final_w_lr],
        "emb_logreg_intercept": round(float(final_b_lr), 6),
        "emb_ridge_coef": [round(float(v), 6) for v in final_w_rd],
        "emb_ridge_intercept": round(float(final_b_rd), 6),
        "emb_meta_scaler_mean": [round(float(v), 6) for v in emb_mu],
        "emb_meta_scaler_scale": [round(float(v), 6) for v in emb_sd],
        "stack_logreg_coef": [round(float(v), 6) for v in stack_w],
        "stack_logreg_intercept": round(float(stack_b), 6),
        "beta_calibration": beta_cal,
        "oof_metrics": metrics,
    }
    return judge_json, metrics
