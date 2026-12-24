"""Unit tests for FusedRoofVerifier, TokenGroundFilter, benchmark harness, multi-teacher masks & strict-binary verdict fixes."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from snowclearance.config import Config
from snowclearance.diagnostics.benchmark import compute_binary_metrics, discover_benchmark_items
from snowclearance.inference.roof_verifier import (
    FusedRoofVerifier,
    TokenGroundFilter,
    extract_depth_rgb_features,
    refine_4class_probs_with_roof_and_ground,
)
from snowclearance.inference.stacked_judge import (
    Calibrator,
    Phase1StackedJudge,
    decide_moscow_code_verdict,
)
from snowclearance.training.auto_annotate import IGNORE_INDEX, build_4class_multiteacher_mask


def test_fused_roof_verifier_and_mutual_background_veto(tmp_path: Path):
    w_int = np.zeros(396, dtype=np.float32)
    w_int[-1] = 2.0  # positive weight on v8.2 roof prob
    b_int = np.array(-0.5, dtype=np.float32)
    int_npz = tmp_path / "interior.npz"
    np.savez(int_npz, depth0=w_int, depth1=b_int)

    w_edge = np.zeros(396, dtype=np.float32)
    w_edge[-1] = 2.0
    b_edge = np.array(-1.0, dtype=np.float32)
    edge_npz = tmp_path / "edge.npz"
    np.savez(edge_npz, depth0=w_edge, depth1=b_edge)

    fusion_npy = tmp_path / "fusion.npy"
    np.save(fusion_npy, np.array([0.4, 0.3, 0.3, 0.1], dtype=np.float32))

    verifier = FusedRoofVerifier(int_npz, edge_npz, fusion_npy, depth_runner=None)
    rgb = np.full((392, 392, 3), 120, dtype=np.uint8)
    depth = np.linspace(0.0, 1.0, 294 * 294, dtype=np.float32).reshape(294, 294)
    tokens = np.ones((384, 28, 28), dtype=np.float32)

    # Top half background (p_bg=0.95), bottom half roof (p_bg=0.05)
    seg = np.zeros((4, 392, 392), dtype=np.float32)
    seg[0, :196, :] = 0.95
    seg[1, :196, :] = 0.05
    seg[0, 196:, :] = 0.05
    seg[3, 196:, :] = 0.95

    tok, dense = extract_depth_rgb_features(rgb, depth, seg, tokens)
    assert tok.shape == (28, 28, 384)
    assert dense.shape == (392, 392, 13)

    fused = verifier.predict_roof_prob(rgb, depth, seg, tokens)
    assert fused.shape == (392, 392)
    # Mutual-background veto keeps top half <= 0.49
    assert float(fused[:196, :].max()) <= 0.491
    assert float(fused[196:, :].mean()) > 0.60


def test_token_ground_filter_feature_contracts():
    tokens = np.random.default_rng(0).standard_normal((384, 28, 28)).astype(np.float32)
    depth = np.linspace(0.0, 1.0, 294 * 294, dtype=np.float32).reshape(294, 294)

    f1152 = TokenGroundFilter.build_token_features(tokens, 1152)
    f776 = TokenGroundFilter.build_token_features(tokens, 776, depth_map=depth)
    f776_nod = TokenGroundFilter.build_token_features(tokens, 776, depth_map=None)
    f768 = TokenGroundFilter.build_token_features(tokens, 768)
    f1160 = TokenGroundFilter.build_token_features(tokens, 1160, depth_map=depth)

    assert f1152.shape == (784, 1152)
    assert f776.shape == (784, 776)
    assert f776_nod.shape == (784, 776)
    assert f768.shape == (784, 768)
    assert f1160.shape == (784, 1160)
    assert np.isfinite(f776).all()
    # Depth channels differ from zero-padded fallback
    assert not np.allclose(f776[:, -8:], f776_nod[:, -8:])


def test_refine_4class_probs_with_roof_and_ground():
    probs = np.zeros((4, 64, 64), dtype=np.float32)
    probs[0] = 0.10
    probs[1] = 0.18
    probs[2] = 0.27
    probs[3] = 0.45

    fused_roof = np.full((64, 64), 0.90, dtype=np.float32)
    ground_prob = np.zeros((64, 64), dtype=np.float32)
    ground_prob[32:, :] = 0.95  # bottom half is snowy parking lot

    refined, removed_frac = refine_4class_probs_with_roof_and_ground(
        probs, fused_roof_prob=fused_roof, ground_prob=ground_prob, ground_veto_thresh=0.85
    )
    assert refined.shape == (4, 64, 64)
    assert np.allclose(refined.sum(axis=0), 1.0, atol=1e-4)
    assert abs(removed_frac - 0.50) < 0.02
    assert float(refined[0, 32:, :].mean()) >= 0.97
    assert float(refined[3, :32, :].mean()) > 0.40


def test_benchmark_discovery_and_metrics(tmp_path: Path):
    # Create zip with good/, bad/, and __MACOSX/._* junk entries
    zpath = tmp_path / "benchmark.zip"
    im = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8))
    good_p = tmp_path / "g1.jpg"
    bad_p = tmp_path / "b1.jpg"
    im.save(good_p)
    im.save(bad_p)

    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(good_p, arcname="benchmark/good/g1.jpg")
        zf.write(bad_p, arcname="benchmark/bad/b1.jpg")
        zf.writestr("__MACOSX/benchmark/good/._g1.jpg", b"mac-junk")

    items = discover_benchmark_items(zpath)
    assert len(items) == 2
    assert {it["label"] for it in items} == {0, 1}

    m = compute_binary_metrics(
        [
            {"label": 0, "is_violation": False, "violation_prob": 0.10, "verdict_code": "cleared", "total_ms": 100.0},
            {"label": 0, "is_violation": True, "violation_prob": 0.70, "verdict_code": "violation_snow", "total_ms": 120.0},
            {"label": 1, "is_violation": True, "violation_prob": 0.85, "verdict_code": "violation_snow", "total_ms": 110.0},
            {"label": 1, "is_violation": True, "violation_prob": 0.95, "verdict_code": "violation_icicle", "total_ms": 90.0},
        ]
    )
    assert m["tp"] == 2 and m["tn"] == 1 and m["fp"] == 1 and m["fn"] == 0
    assert m["violation_recall"] == 1.0
    assert 0.0 <= m["brier_score"] <= 1.0
    assert 0.0 <= m["ece"] <= 1.0


def test_build_4class_multiteacher_mask():
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    roof_p = np.zeros((64, 64), dtype=np.float32)
    roof_p[10:54, 10:54] = 0.92
    snow_p = np.zeros((64, 64), dtype=np.float32)
    snow_p[14:50, 14:50] = 0.88

    m_heavy, _, st_h = build_4class_multiteacher_mask(rgb, roof_p, snow_p, tier_4=3, seam_visible=False)
    assert st_h["heavy_frac"] > 0.25 and st_h["bg_frac"] > 0.30
    assert int((m_heavy == 3).sum()) > 500

    # Seam visibility routes snow pixels into legal class 2 frost
    m_frost, _, st_f = build_4class_multiteacher_mask(rgb, roof_p, snow_p, tier_4=3, seam_visible=True)
    assert st_f["frost_frac"] > 0.25 and st_f["heavy_frac"] == 0.0
    assert int((m_frost == 2).sum()) > 500

    # Bare roof (tier_4=0) maps low-snow roof pixels to class 1
    m_bare, _, st_b = build_4class_multiteacher_mask(rgb, roof_p, np.zeros_like(snow_p), tier_4=0)
    assert st_b["bare_frac"] > 0.35 and int((m_bare == IGNORE_INDEX).sum()) >= 0


def test_strict_binary_icicle_precedence_and_phase2_judge(tmp_path: Path):
    cfg = Config(strict_binary=True)
    cal = Calibrator(None)
    base_feats = {
        "roof_area_pct": 1.0,
        "roof_frac": 0.01,
        "raw_score": 0.1,
        "has_roi": False,
        "has_callouts": False,
        "largest_blob_fill": 0.0,
        "largest_blob_frame_frac": 0.0,
        "bridged_panel_fill": 0.0,
        "eave_matte_fill": 0.0,
        "matte_dome_on_roof": 0.0,
        "matte_dome_in_snow": 0.0,
        "dark_or_edge_break": 0.0,
        "snow_grad_med": 0.0,
        "roof_scale_px": 80.0,
        "seam_observable": False,
        "seam_algn_blk": 0.0,
        "seam_r_global": 0.0,
        "seam_radon_hp": 0.0,
        "seam_fft_dir": 0.0,
        "blob_median_green_excess": 0.0,
        "snow_frac": 0.0,
        "thin_frost_frac": 0.0,
        "small_frags": 0,
        "blob_dominance": 0.0,
        "clean_gap_in_hull": 0.0,
        "granulometry_05": 0.0,
        "mask_cleanliness_score": 1.0,
        "eave_edge_contact": 0.0,
    }

    # 1) Icicles must trigger violation_icicle even on junk_ood / low_roof_area
    v_ice = decide_moscow_code_verdict(
        vp="junk_ood",
        gate_conf=0.92,
        cls_sim=None,
        cls_thresh=None,
        override_roof_pct=5.0,
        feats=base_feats,
        beta_cal=cal,
        stacked_judge=None,
        icicle_boxes=[[10, 10, 30, 60]],
        roof_type="hard",
        cfg=cfg,
    )
    assert v_ice["code"] == "violation_icicle"
    assert v_ice["is_violation"] is True
    assert v_ice["needs_review"] is False

    # 2) Strict binary never emits needs_review=True on bottom_up_deferred or junk_ood
    for vp in ("bottom_up_deferred", "junk_ood"):
        v_clear = decide_moscow_code_verdict(
            vp=vp,
            gate_conf=0.80,
            cls_sim=None,
            cls_thresh=None,
            override_roof_pct=5.0,
            feats=base_feats,
            beta_cal=cal,
            stacked_judge=None,
            icicle_boxes=[],
            roof_type="hard",
            cfg=cfg,
        )
        assert v_clear["code"] == "cleared"
        assert v_clear["needs_review"] is False
        assert v_clear["review_reasons"] == []

    # 3) Phase-2 Stacked Judge v2 schema loads cleanly and rescues thick snow
    jp = tmp_path / "phase2_stacked_judge.json"
    jp.write_text(
        json.dumps(
            {
                "schema": "roofcheck_phase2_stacked_judge_v2",
                "is_phase2_corn": True,
                "decision_threshold": 0.50,
                "tabular_feature_names": ["mean_snow_prob"],
                "uses_roi_tokens": False,
                "tab_scaler_mean": [0.0],
                "tab_scaler_scale": [1.0],
                "stack_logreg_coef": [4.0],
                "stack_logreg_intercept": 1.0,
            }
        ),
        encoding="utf-8",
    )
    judge = Phase1StackedJudge(jp)
    assert judge.loaded and judge.is_phase2_corn
    feats_rescue = {
        **base_feats,
        "roof_area_pct": 12.0,
        "roof_frac": 0.12,
        "snow_frac": 0.05,
        "thin_frost_frac": 0.65,
        "tabular_features": {"mean_snow_prob": 0.70},
    }
    v_rescue = decide_moscow_code_verdict(
        vp="elevated_oblique",
        gate_conf=0.95,
        cls_sim=None,
        cls_thresh=None,
        override_roof_pct=5.0,
        feats=feats_rescue,
        beta_cal=cal,
        stacked_judge=judge,
        icicle_boxes=[],
        roof_type="hard",
        cfg=cfg,
    )
    assert v_rescue["code"] == "violation_snow"
    assert v_rescue["diag"]["phase2_judge_active"] is True
