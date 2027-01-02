"""Beta Calibrator, 768-D DINOv2 Token Stacked Judge, and Moscow-Code Verdict Engine.

Fixes Defects C-02, C-04, C-05, C-06, and C-08:
  - Integrates the 4th OpenVINO output (`768-D` ROI-pooled DINOv2 patch tokens -> `emb_viol_logit`
    and `emb_ord_score` + 23 tabular geometry features in `Phase1StackedJudge`).
  - Removes the unsafe 25% `cls_ood_roof_bypass_pct` street-snow loophole.
  - Handles `bottom_up_deferred` street-level facade photos and promotes confirmed icicles to
    `violation_icicle` (`is_violation=True`) under Moscow Municipal Code Rule 2.
  - Enforces Moscow Municipal Code Rule 1 (ЖНМ-2005/04): flags heavy eave-rim & panel-bridged snow
    while clearing <5cm protective frost / blotchy residue where standing seams and dark metal remain visible.
  - Eliminates inverted `0%` confidence banners by computing frost-adjusted calibrated posteriors.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..config import Config


def _sigmoid(z: float) -> float:
    zc = max(-40.0, min(40.0, float(z)))
    return 1.0 / (1.0 + math.exp(-zc))


class Calibrator:
    """Beta Calibration (Kull et al., 2017) + DINOv2 [CLS] Cosine Prototype OOD Guard."""

    def __init__(self, cal_path: Path | None, default_override_pct: float = 5.0):
        self.kind = "identity"
        self.params: dict[str, float] = {}
        self.cls_prototypes: np.ndarray | None = None
        self.cls_threshold: float | None = None
        self.roof_area_gate_override_pct: float = default_override_pct
        self.is_phase2_corn: bool = False

        if not cal_path or not cal_path.is_file():
            return
        data = json.loads(cal_path.read_text(encoding="utf-8"))
        self.is_phase2_corn = bool(data.get("is_phase2_corn", False))
        if data.get("type") == "beta_calibration_kull2017":
            self.kind = "beta"
            self.params = {
                "a": float(data["a_log_s"]),
                "b": float(data["b_neg_log_1_minus_s"]),
                "c": float(data["c_intercept"]),
                "eps": float(data.get("eps", 1e-4)),
            }
        if data.get("roof_area_gate_override_pct") is not None:
            self.roof_area_gate_override_pct = float(data["roof_area_gate_override_pct"])

        ood = data.get("cls_ood_guard") or {}
        protos = ood.get("prototypes") or {}
        if protos and ood.get("cosine_threshold") is not None:
            mat = np.stack([np.asarray(v, dtype=np.float32) for v in protos.values()], axis=0)
            self.cls_prototypes = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
            self.cls_threshold = float(ood["cosine_threshold"])

    @property
    def has_cls_ood_guard(self) -> bool:
        return self.cls_prototypes is not None and self.cls_threshold is not None

    def cls_similarity(self, cls_emb: np.ndarray | None) -> float | None:
        if cls_emb is None or self.cls_prototypes is None:
            return None
        vec = np.asarray(cls_emb, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(vec))
        if n > 1e-8:
            vec = vec / n
        return float((self.cls_prototypes @ vec).max())

    def predict(self, raw_score: float) -> float:
        s = float(np.clip(raw_score, 0.0, 1.0))
        if self.kind == "beta":
            eps = self.params["eps"]
            sc = min(max(s, eps), 1.0 - eps)
            z = self.params["a"] * math.log(sc) - self.params["b"] * math.log(1.0 - sc) + self.params["c"]
            return _sigmoid(z)
        return s


class Phase1StackedJudge:
    """Zero-FLOP 768-D DINOv2 patch-token meta-scorer + 23-feature standardized logistic judge."""

    def __init__(self, judge_path: Path | None):
        self.loaded = False
        self.uses_tokens = False
        self.is_phase2_corn = False
        self.decision_threshold = 0.50
        if not judge_path or not judge_path.is_file():
            return
        data = json.loads(judge_path.read_text(encoding="utf-8"))
        if data.get("schema") not in (
            "roofcheck_phase1_stacked_judge_v1",
            "roofcheck_phase2_stacked_judge_v2",
        ):
            return
        self.is_phase2_corn = bool(
            data.get("is_phase2_corn", False)
            or data.get("schema") == "roofcheck_phase2_stacked_judge_v2"
        )
        if data.get("decision_threshold") is not None:
            self.decision_threshold = float(data["decision_threshold"])

        self.feature_names: list[str] = list(data["tabular_feature_names"])
        self.tab_mean = np.asarray(data["tab_scaler_mean"], dtype=np.float32)
        self.tab_scale = np.maximum(np.asarray(data["tab_scaler_scale"], dtype=np.float32), 1e-6)
        self.stack_w = np.asarray(data["stack_logreg_coef"], dtype=np.float32)
        self.stack_b = float(data["stack_logreg_intercept"])
        self.uses_tokens = bool(data.get("uses_roi_tokens", False))

        if self.uses_tokens:
            self.emb_log_w = np.asarray(data["emb_logreg_coef"], dtype=np.float32)
            self.emb_log_b = float(data["emb_logreg_intercept"])
            self.emb_ridge_w = np.asarray(data["emb_ridge_coef"], dtype=np.float32)
            self.emb_ridge_b = float(data["emb_ridge_intercept"])
            self.emb_mean = np.asarray(data["emb_meta_scaler_mean"], dtype=np.float32)
            self.emb_scale = np.maximum(np.asarray(data["emb_meta_scaler_scale"], dtype=np.float32), 1e-6)

        bcal = data.get("beta_calibration") or {}
        self.beta_params = (
            {
                "a": float(bcal["a_log_s"]),
                "b": float(bcal["b_neg_log_1_minus_s"]),
                "c": float(bcal["c_intercept"]),
                "eps": float(bcal.get("eps", 1e-4)),
            }
            if bcal.get("type") == "beta_calibration_kull2017"
            else None
        )
        self.loaded = True

    def score(self, tabular_features: dict | None, roi_token_vec: np.ndarray | None) -> tuple[float | None, dict]:
        if not self.loaded or not tabular_features:
            return None, {}
        x_tab = np.asarray([float(tabular_features.get(k, 0.0)) for k in self.feature_names], dtype=np.float32)
        x_tab_z = (x_tab - self.tab_mean) / self.tab_scale
        diag: dict[str, float] = {}

        if self.uses_tokens:
            if roi_token_vec is None or len(roi_token_vec) != len(self.emb_log_w):
                return None, {}
            e_logit = float(np.dot(self.emb_log_w, roi_token_vec) + self.emb_log_b)
            e_ord = float(np.dot(self.emb_ridge_w, roi_token_vec) + self.emb_ridge_b)
            e_vec = (np.asarray([e_logit, e_ord], dtype=np.float32) - self.emb_mean) / self.emb_scale
            x_all = np.concatenate([x_tab_z, e_vec], axis=0)
            diag["emb_viol_logit"] = round(e_logit, 4)
            diag["emb_ord_score"] = round(e_ord, 4)
        else:
            x_all = x_tab_z

        if len(x_all) != len(self.stack_w):
            return None, diag

        logit = float(np.dot(self.stack_w, x_all) + self.stack_b)
        p_raw = _sigmoid(logit)
        if self.beta_params:
            eps = self.beta_params["eps"]
            sc = min(max(p_raw, eps), 1.0 - eps)
            z = self.beta_params["a"] * math.log(sc) - self.beta_params["b"] * math.log(1.0 - sc) + self.beta_params["c"]
            p_cal = _sigmoid(z)
        else:
            p_cal = p_raw

        diag["stacked_raw_prob"] = round(p_raw, 4)
        diag["stacked_cal_prob"] = round(p_cal, 4)
        return p_cal, diag


def decide_moscow_code_verdict(
    vp: str,
    gate_conf: float,
    cls_sim: float | None,
    cls_thresh: float | None,
    override_roof_pct: float,
    feats: dict,
    beta_cal: Calibrator,
    stacked_judge: Phase1StackedJudge | None,
    icicle_boxes: list[list[int]],
    roof_type: str,
    cfg: Config,
) -> dict:
    """Evaluate both Moscow Municipal Code pillars: (1) roof/eave snow & (2) icicles."""
    roof_pct = feats["roof_area_pct"]
    has_roi = bool(feats.get("has_roi", False))
    has_callouts = bool(feats.get("has_callouts", False))
    has_icicles = len(icicle_boxes) > 0

    in_domain_cls = (cls_sim is None) or (cls_thresh is None) or (cls_sim >= cls_thresh)
    in_domain_roof = (roof_pct >= override_roof_pct) and in_domain_cls

    clear_title = "ОЧИЩЕНО (СВЕСЫ)" if roof_type == "soft" else "ОЧИЩЕНО"
    viol_snow_title = "НАРУШЕНИЕ: СНЕГ НА СВЕСАХ" if roof_type == "soft" else "НАРУШЕНИЕ: СНЕГ НА КРОВЛЕ"
    viol_both_title = "НАРУШЕНИЕ: СНЕГ И СОСУЛЬКИ"
    viol_ice_title = "НАРУШЕНИЕ: СОСУЛЬКИ / НАЛЕДЬ НА СВЕСАХ"

    stacked_p, stack_diag = (
        stacked_judge.score(feats.get("tabular_features"), feats.get("roi_token_vec"))
        if stacked_judge is not None
        else (None, {})
    )
    beta_p = beta_cal.predict(feats["raw_score"])

    # 1) Street-level bottom-up facade / eave route (checked BEFORE low_roof_area OOD!)
    if vp == "bottom_up_deferred" and roof_pct < override_roof_pct and not has_roi:
        if has_icicles:
            return {
                "code": "violation_icicle",
                "title": viol_ice_title,
                "reason": "Обнаружены сосульки или наледь на карнизном свесе / водостоке.",
                "conf": 0.88,
                "cal_prob": round(beta_p, 4),
                "is_violation": True,
                "roof_cleared": False,
                "is_ood": False,
                "needs_review": False,
                "review_reasons": [],
                "diag": {**stack_diag, "fails": ["bottom_up_facade"], "icicle_violation": True},
            }
        code = "cleared" if cfg.strict_binary else "needs_human_review"
        title = clear_title if cfg.strict_binary else "ПРОВЕРКА ОПЕРАТОРА (СЪЁМКА СНИЗУ)"
        return {
            "code": code,
            "title": title,
            "reason": "Съёмка фасада снизу: кровля не видна, крупные сосульки не обнаружены.",
            "conf": round(max(0.65, gate_conf), 4),
            "cal_prob": 0.0,
            "is_violation": False,
            "roof_cleared": True if cfg.strict_binary else None,
            "is_ood": False,
            "needs_review": not cfg.strict_binary,
            "review_reasons": [] if cfg.strict_binary else ["bottom_up_facade_view"],
            "diag": {**stack_diag, "fails": ["bottom_up_deferred"]},
        }

    # 2) Strict Domain & OOD Guards (icicles always take precedence over OOD; explicit ROI overrides OOD)
    if cls_sim is not None and cls_thresh is not None and cls_sim < cls_thresh and not has_roi:
        if has_icicles:
            return {
                "code": "violation_icicle",
                "title": viol_ice_title,
                "reason": "Обнаружены сосульки или наледь в зоне осмотра.",
                "conf": 0.86,
                "cal_prob": round(beta_p, 4),
                "is_violation": True,
                "roof_cleared": False,
                "is_ood": False,
                "needs_review": False,
                "review_reasons": [],
                "diag": {**stack_diag, "fails": ["cls_ood"], "icicle_violation": True},
            }
        code = "cleared" if cfg.strict_binary else "rejected_ood"
        title = clear_title if cfg.strict_binary else "ВНЕ ДОМЕНА (КАДР ОТКЛОНЁН)"
        return {
            "code": code,
            "title": title,
            "reason": "Вне домена кровель (CLS-OOD) — требуется релевантный снимок кровли.",
            "conf": round(max(0.65, 1.0 - cls_sim), 4),
            "cal_prob": 0.0,
            "is_violation": False,
            "roof_cleared": True if cfg.strict_binary else None,
            "is_ood": not cfg.strict_binary,
            "needs_review": not cfg.strict_binary,
            "review_reasons": [] if cfg.strict_binary else ["cls_ood"],
            "diag": {**stack_diag, "fails": ["cls_ood"]},
        }

    # Track 05 Safeguard: Depth-verified dense matte eave / balcony-visor overhang (0.8%-1.8% frame area)
    # Prevents side-view narrow eaves & balcony visors with solid matte snowpacks from being dropped as low_roof_area/junk_ood.
    depth_verified_eave_overhang = (
        bool(feats.get("roof_verifier_active", False))
        and feats["roof_frac"] >= 0.008
        and feats["snow_frac"] >= 0.22
        and feats["largest_blob_fill"] >= 0.18
        and float(feats.get("matte_dome_in_snow", 0.0)) >= 0.65
        and (feats["snow_frac"] + float(feats.get("thin_frost_frac", 0.0))) >= 0.34
        and (
            vp in ("elevated_oblique", "cctv_overlook")
            or (vp == "junk_ood" and feats["roof_frac"] >= 0.012 and feats["snow_frac"] >= 0.45)
        )
    )

    if vp == "junk_ood" and gate_conf >= 0.50 and not in_domain_roof and not has_roi and not depth_verified_eave_overhang:
        if has_icicles:
            return {
                "code": "violation_icicle",
                "title": viol_ice_title,
                "reason": "Обнаружены сосульки или наледь в зоне осмотра.",
                "conf": 0.86,
                "cal_prob": round(beta_p, 4),
                "is_violation": True,
                "roof_cleared": False,
                "is_ood": False,
                "needs_review": False,
                "review_reasons": [],
                "diag": {**stack_diag, "fails": ["junk_ood"], "icicle_violation": True},
            }
        code = "cleared" if cfg.strict_binary else "rejected_ood"
        title = clear_title if cfg.strict_binary else "НЕРЕЛЕВАНТНЫЙ КАДР"
        return {
            "code": code,
            "title": title,
            "reason": "Нерелевантный кадр — проверяемая кровля не обнаружена.",
            "conf": round(float(np.clip(gate_conf, 0.55, 0.90)), 4),
            "cal_prob": round(float(np.clip(1.0 - gate_conf, 0.10, 0.45)), 4),
            "is_violation": False,
            "roof_cleared": True if cfg.strict_binary else None,
            "is_ood": not cfg.strict_binary,
            "needs_review": not cfg.strict_binary,
            "review_reasons": [] if cfg.strict_binary else ["junk_ood"],
            "diag": {**stack_diag, "fails": ["junk_ood"]},
        }

    eff_min_roof = 0.003 if has_roi else cfg.min_roof_frac
    if feats.get("zoom_verified_distant_snow", False) or feats.get("crown_zoom_rescued_roof", False):
        eff_min_roof = min(eff_min_roof, 0.0035)
    if feats["roof_frac"] < eff_min_roof and not depth_verified_eave_overhang:
        if has_icicles:
            return {
                "code": "violation_icicle",
                "title": viol_ice_title,
                "reason": "Обнаружены сосульки или наледь в зоне осмотра.",
                "conf": 0.86,
                "cal_prob": round(beta_p, 4),
                "is_violation": True,
                "roof_cleared": False,
                "is_ood": False,
                "needs_review": False,
                "review_reasons": [],
                "diag": {**stack_diag, "fails": [], "icicle_violation": True},
            }
        in_domain_on_roof = (vp == "on_roof") and (gate_conf >= 0.85) and in_domain_cls
        if cfg.strict_binary:
            code, title, is_ood_flag = "cleared", clear_title, False
        elif in_domain_on_roof:
            code, title, is_ood_flag = "needs_human_review", "ПРОВЕРКА ОПЕРАТОРА (НИЗКАЯ МАСКА КРОВЛИ)", False
        else:
            code, title, is_ood_flag = "rejected_ood", "КРОВЛЯ НЕ ОБНАРУЖЕНА", True
        low_roof_p = float(np.clip(0.35 * beta_p + 0.12, 0.10, 0.45)) if cfg.strict_binary else 0.0
        return {
            "code": code,
            "title": title,
            "reason": "Площадь кровли в кадре недостаточна для автоматической оценки.",
            "conf": round(1.0 - low_roof_p, 4) if cfg.strict_binary else round(max(0.65, 1.0 - feats["roof_frac"]), 4),
            "cal_prob": round(low_roof_p, 4),
            "is_violation": False,
            "roof_cleared": True if cfg.strict_binary else None,
            "is_ood": is_ood_flag,
            "needs_review": not cfg.strict_binary,
            "review_reasons": [] if cfg.strict_binary else ["low_roof_area"],
            "diag": {**stack_diag, "fails": ["low_roof_area"]},
        }

    # 3) Moscow Code Rule 1: Snowbank, Panel-Bridged, and Eave-Edge Qualification
    fails: list[str] = []
    review_reasons: list[str] = []
    if feats.get("ambiguous_multi_roof") and not cfg.strict_binary:
        review_reasons.append("ambiguous_multi_roof")

    # Unmarked tiny-component guard (blocks <4.5% foreground camera-bracket snow caps like MMC_hd_TSAO_102_0).
    # When the depth-aware fused roof verifier is active on an elevated/CCTV scene and confirms a dense
    # matte snowpack on a distant roof or narrow visor overhang, keep it rather than treating it as a bracket cap.
    depth_verified_distant_roof = (
        depth_verified_eave_overhang
        or (
            bool(feats.get("roof_verifier_active", False))
            and vp in ("elevated_oblique", "cctv_overlook")
            and feats["roof_frac"] >= 0.025
            and feats["largest_blob_fill"] >= 0.20
            and float(feats.get("matte_dome_in_snow", 0.0)) >= 0.75
        )
        or (
            bool(feats.get("roof_verifier_active", False))
            and vp in ("elevated_oblique", "cctv_overlook")
            and feats["roof_frac"] >= 0.022
            and feats["snow_frac"] >= 0.82
            and feats["largest_blob_fill"] >= 0.45
            and float(feats.get("matte_dome_in_snow", 0.0)) >= 0.35
            and stacked_p is not None
            and stacked_p >= 0.80
        )
    )
    unmarked_tiny_occlusion = (
        not has_roi
        and not has_callouts
        and not depth_verified_distant_roof
        and not bool(feats.get("zoom_verified_distant_snow", False))
        and not bool(feats.get("crown_zoom_rescued_roof", False))
        and feats["roof_frac"] < 0.045
        and feats["largest_blob_frame_frac"] < cfg.min_bank_frame_frac
    )
    if unmarked_tiny_occlusion:
        fails.append("tiny_unmarked_foreground_occlusion")

    eave_hazard = (
        feats.get("eave_matte_fill", 0.0) >= cfg.min_eave_rim_snow_fill
        and feats.get("matte_dome_on_roof", 0.0) >= 0.045
    )
    bulk_snow_qualifies = (
        feats["largest_blob_fill"] >= cfg.min_per_roof_fill
        or feats.get("bridged_panel_fill", 0.0) >= cfg.min_bridged_roof_fill
        or eave_hazard
    )
    if not bulk_snow_qualifies:
        fails.append("insufficient_bank_or_eave_area")

    # 4) Physical <5cm Protective Frost & Visible-Seam Exclusions (ЖНМ-2005/04 Clause 5.2)
    #    Strictly gated by Nyquist observability (`roof_scale_px >= 165`) so distant CCTV snow is never dropped!
    roof_scale = float(feats["roof_scale_px"])
    dome_in_snow = float(feats.get("matte_dome_in_snow", 1.0))
    dark_break = float(feats.get("dark_or_edge_break", 0.0))
    grad_med = float(feats.get("snow_grad_med", 0.0))

    heavy_eave_drift = (
        feats.get("eave_matte_fill", 0.0) >= 0.30 and feats.get("matte_dome_on_roof", 0.0) >= 0.12
    )
    frost_blotchy = (
        roof_scale >= 165.0
        and not heavy_eave_drift
        and dome_in_snow < cfg.frost_max_matte_core_frac
        and dark_break >= cfg.frost_min_dark_edge_break
        and grad_med >= 14.5
    )
    if frost_blotchy:
        fails.append("frost_blotchy_metal_visible")

    lsd_seams_visible = (
        feats.get("lsd_seam_norm_len", 0.0) >= 2.0
        and feats["seam_algn_blk"] >= 0.58
        and feats["seam_r_global"] >= cfg.seam_r_global_thresh
    )
    radon_seams_visible = (
        feats["seam_radon_hp"] >= cfg.seam_radon_hp_thresh
        and feats["seam_r_global"] >= cfg.seam_r_global_thresh
        and (
            feats["seam_algn_blk"] >= cfg.seam_algn_blk_thresh
            or feats["seam_fft_dir"] >= cfg.seam_fft_dir_thresh
        )
    )
    visible_seams = (
        roof_scale >= 165.0
        and feats["seam_observable"]
        and dome_in_snow < 0.30
        and grad_med >= cfg.frost_min_median_grad
        and (lsd_seams_visible or radon_seams_visible)
    )
    if visible_seams:
        fails.append("visible_seams")

    translucent_green = (
        feats["blob_median_green_excess"] > cfg.max_blob_green_excess and feats["snow_frac"] < 0.75
    )
    if translucent_green:
        fails.append("translucent_green")

    if (
        feats["small_frags"] >= 6
        and feats["blob_dominance"] < 0.50
        and feats["clean_gap_in_hull"] >= 0.52
        and feats["granulometry_05"] < 0.22
        and feats.get("matte_dome_on_roof", 0.0) < 0.08
    ):
        fails.append("splattered_frost")

    # ЖНМ-2005/04 Soft-Roof (`мягкая кровля`) Eave-Only Rule:
    # Roofers only clear the eaves/cornices (`только свесы`) to avoid puncturing flat waterproofing membranes.
    # Interior flat-roof snow or thin frost must NEVER trigger `violation_snow` when the eave band is cleared.
    soft_eave_max_clean = float(feats.get("soft_eave_max_clean_frac", 0.0))
    soft_lateral_max_clean = float(feats.get("soft_lateral_eave_max_clean_frac", 0.0))
    soft_outer_lr_max = float(feats.get("soft_outer_apron_lr_max_frac", 0.0))
    soft_bilateral_cleared = bool(feats.get("soft_bilateral_eave_apron_cleared", False))
    soft_flat_parapet_interior = vp == "on_roof" and bool(feats.get("soft_flat_parapet_interior", False))
    soft_lateral_eave_cleared = (
        vp != "on_roof"
        and soft_lateral_max_clean >= 0.55
        and soft_eave_max_clean >= 0.18
        and soft_outer_lr_max >= 0.30
    )
    # Warm sodium-vapor night lighting can cause RGB bare-roof logits to fire on dark night snow edges;
    # do not auto-clear dense un-frosted matte snowpacks on close-up on_roof night eaves lacking an outer bare apron.
    soft_night_snow_guard = (
        roof_type == "soft"
        and vp == "on_roof"
        and feats["snow_frac"] >= 0.70
        and float(feats.get("thin_frost_frac", 0.0)) <= 0.02
        and dome_in_snow >= 0.95
        and bool(feats.get("soft_night_warm_snow_eave", False))
    )
    soft_roi_eave_bare = (
        has_roi
        and roof_scale >= 60.0
        and dome_in_snow < 0.20
        and dark_break >= 0.65
        and grad_med >= 18.0
    )
    soft_eaves_cleared = roof_type == "soft" and (
        (
            not has_roi
            and not soft_night_snow_guard
            and (
                soft_eave_max_clean >= 0.37
                or soft_bilateral_cleared
                or soft_lateral_eave_cleared
                or soft_flat_parapet_interior
            )
        )
        or soft_roi_eave_bare
    )
    if soft_eaves_cleared:
        fails.append("soft_roof_eaves_cleared")

    # Fuse neural probability (`stacked_p` & `beta_p`) with physical matte-dome evidence for calibrated confidence
    use_phase2_judge = bool(
        stacked_judge is not None and stacked_judge.loaded and stacked_judge.is_phase2_corn and stacked_p is not None
    )
    if use_phase2_judge and stacked_p is not None:
        neural_p = float(stacked_p)
    elif stacked_p is not None:
        neural_p = 0.55 * stacked_p + 0.45 * beta_p
    else:
        neural_p = beta_p

    # When a trained Phase-2 token stacked judge is active and confident above its calibrated threshold,
    # allow it to rescue real thick snow that slipped below `insufficient_bank_or_eave_area` while preserving
    # physical seam/frost guards (disabled on soft roofs where interior frost/snow is legal).
    if (
        roof_type != "soft"
        and use_phase2_judge
        and stacked_p is not None
        and stacked_p >= stacked_judge.decision_threshold
        and not (visible_seams or frost_blotchy or translucent_green)
        and fails == ["insufficient_bank_or_eave_area"]
        and (feats["snow_frac"] + feats.get("thin_frost_frac", 0.0)) >= 0.15
    ):
        fails = []

    # Symmetrical Phase-2 calibrated-posterior veto: when the out-of-fold 768-D DINOv2 + geometry
    # judge predicts cleared below `cfg.phase2_snow_min_prob` (default 0.50 Bayes cutoff), do not
    # force `violation_snow` by clipping a low posterior up to 0.52 (icicles still trigger Rule 2).
    unmistakable_dense_hard_snow = (
        roof_type == "hard"
        and feats["snow_frac"] >= 0.78
        and feats["largest_blob_fill"] >= 0.70
        and dome_in_snow >= 0.55
        and stacked_p is not None
        and stacked_p >= max(0.38, float(stacked_judge.decision_threshold))
    )
    if (
        use_phase2_judge
        and stacked_p is not None
        and not fails
        and stacked_p < float(cfg.phase2_snow_min_prob)
        and not unmistakable_dense_hard_snow
        and not soft_night_snow_guard
    ):
        if (
            not has_icicles
            and vp == "on_roof"
            and feats["roof_frac"] >= 0.40
            and float(feats.get("thin_frost_frac", 0.0)) >= 0.22
            and feats["snow_frac"] < 0.40
            and stacked_p < 0.38
        ):
            fails.append("on_roof_phase2_frost_veto")
        else:
            fails.append("phase2_judge_below_posterior")

    diag = {
        **stack_diag,
        "mask_cleanliness_score": feats["mask_cleanliness_score"],
        "eave_edge_contact": feats["eave_edge_contact"],
        "eave_matte_fill": feats.get("eave_matte_fill", 0.0),
        "soft_eave_max_clean_frac": soft_eave_max_clean,
        "soft_lateral_eave_max_clean_frac": soft_lateral_max_clean,
        "soft_bilateral_eave_apron_cleared": soft_bilateral_cleared,
        "soft_flat_parapet_interior": soft_flat_parapet_interior,
        "soft_night_snow_guard": soft_night_snow_guard,
        "matte_dome_in_snow": dome_in_snow,
        "dark_or_edge_break": dark_break,
        "snow_grad_med": grad_med,
        "eave_hazard": eave_hazard,
        "visible_periodic_seams": visible_seams,
        "frost_blotchy_metal_visible": frost_blotchy,
        "phase2_judge_active": use_phase2_judge,
        "fails": fails,
    }

    # 5) Emit Final Calibrated Verdict Across Snow + Icicles
    if not fails:
        if use_phase2_judge:
            eff_p = float(np.clip(neural_p, 0.52, 0.995))
        else:
            phys_p = min(0.95, 0.52 + 0.43 * max(0.75 * dome_in_snow, feats["snow_frac"]))
            eff_p = float(np.clip(0.50 * neural_p + 0.50 * phys_p, 0.52, 0.985))
        title = viol_both_title if has_icicles else viol_snow_title
        if has_icicles:
            reason = "Обнаружен снежный покров на кровле и сосульки/наледь на свесах."
        elif roof_type == "soft":
            reason = "Обнаружен неочищенный снег на карнизных свесах мягкой кровли (ЖНМ-2005/04)."
        elif eave_hazard and feats["largest_blob_fill"] < cfg.min_per_roof_fill:
            reason = "Обнаружено опасное скопление снега у края/свеса кровли (ЖНМ-2005/04)."
        else:
            reason = "Обнаружен неочищенный снежный покров на кровле."
        return {
            "code": "violation_snow",
            "title": title,
            "reason": reason,
            "conf": round(float(eff_p), 4),
            "cal_prob": round(float(eff_p), 4),
            "is_violation": True,
            "roof_cleared": False,
            "is_ood": False,
            "needs_review": False if cfg.strict_binary else bool(review_reasons),
            "review_reasons": [] if cfg.strict_binary else review_reasons,
            "diag": diag,
        }

    # Snow passed/excluded -> check if icicles alone trigger Rule 2 violation!
    if has_icicles:
        return {
            "code": "violation_icicle",
            "title": viol_ice_title,
            "reason": "Кровля очищена, но обнаружены сосульки/наледь на карнизном свесе или водостоке.",
            "conf": 0.89,
            "cal_prob": round(float(min(neural_p, 0.25)), 4),
            "is_violation": True,
            "roof_cleared": False,
            "is_ood": False,
            "needs_review": False if cfg.strict_binary else bool(review_reasons),
            "review_reasons": [] if cfg.strict_binary else review_reasons,
            "diag": {**diag, "icicle_violation": True},
        }

    # Both snow and icicles cleared: compute calibrated cleared posterior (honest uncertainty when heavy frost present)
    thin_frost_frac = float(feats.get("thin_frost_frac", 0.0))
    if soft_eaves_cleared:
        eave_clean_score = (
            0.82
            if (soft_bilateral_cleared or soft_flat_parapet_interior)
            else max(0.37, soft_eave_max_clean, soft_lateral_max_clean if soft_lateral_eave_cleared else 0.0)
        )
        frost_viol_p = float(np.clip(0.32 * (1.0 - eave_clean_score) + 0.05, 0.05, 0.28))
        reason = "Свесы мягкой кровли очищены; снежный покров на внутренней плоскости допускается по ЖНМ-2005/04."
    elif use_phase2_judge:
        frost_viol_p = float(np.clip(neural_p, 0.01, 0.48))
        reason = (
            "Просматриваются фальцевые рёбра и покрытие кровли (допустимый слой < 5 см по ЖНМ-2005/04)."
            if (visible_seams or frost_blotchy or translucent_green)
            else "Поверхность кровли и свесы очищены от опасных скоплений снега и сосулек."
        )
    elif visible_seams or frost_blotchy or translucent_green:
        frost_viol_p = float(np.clip(min(neural_p, max(0.05, 0.40 * dome_in_snow)), 0.03, 0.45))
        reason = "Просматриваются фальцевые рёбра и покрытие кровли (допустимый слой < 5 см по ЖНМ-2005/04)."
    elif feats["snow_frac"] == 0.0 and thin_frost_frac < 0.15:
        frost_viol_p = float(np.clip(min(neural_p, 0.04), 0.01, 0.12))
        reason = "Поверхность кровли и свесы полностью очищены от снега и сосулек."
    else:
        # Avoid 98% overconfident clear when substantial white cover sits in frost_prob
        ambiguity_floor = min(0.38, 0.06 + 0.30 * thin_frost_frac + 0.25 * feats["snow_frac"])
        frost_viol_p = float(np.clip(max(ambiguity_floor, min(neural_p, 0.46)), 0.04, 0.46))
        reason = "Незначительный остаточный иней — опасных скоплений у свесов и сосулек нет."

    clear_conf = float(np.clip(1.0 - frost_viol_p, 0.54, 0.99))
    return {
        "code": "cleared",
        "title": clear_title,
        "reason": reason,
        "conf": round(clear_conf, 4),
        "cal_prob": round(float(frost_viol_p), 4),
        "is_violation": False,
        "roof_cleared": True,
        "is_ood": False,
        "needs_review": False if cfg.strict_binary else bool(review_reasons),
        "review_reasons": [] if cfg.strict_binary else review_reasons,
        "diag": diag,
    }
