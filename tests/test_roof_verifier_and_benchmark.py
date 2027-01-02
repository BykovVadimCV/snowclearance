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


def test_red_arrow_and_circle_icicle_callout_detection():
    import cv2
    from snowclearance.geometry.roi_router import resolve_roi_and_callouts

    # 1) Compact red circle around an icicle on a facade (no FPN roof)
    img_circle = np.full((480, 640, 3), 140, dtype=np.uint8)
    cv2.circle(img_circle, (320, 180), 42, (235, 25, 25), thickness=4)
    fpn_empty = np.zeros((480, 640), dtype=bool)
    res_c = resolve_roi_and_callouts(
        rgb=img_circle,
        fpn_roof_mask=fpn_empty,
        explicit_polygon=None,
        camera_roi_polygon=None,
        use_auto_roi=True,
        roof_type="hard",
        input_size=392,
        soft_eave_frac=0.18,
    )
    assert len(res_c["inspector_callout_boxes_xyxy"]) >= 1
    assert res_c["roi_source"] == "full_frame_fpn_callouts_ignored"

    # 2) Isolated red pointer arrow aimed at a facade icicle
    img_arrow = np.full((480, 640, 3), 135, dtype=np.uint8)
    cv2.arrowedLine(img_arrow, (220, 260), (310, 175), (240, 20, 20), thickness=6, tipLength=0.35)
    res_a = resolve_roi_and_callouts(
        rgb=img_arrow,
        fpn_roof_mask=fpn_empty,
        explicit_polygon=None,
        camera_roi_polygon=None,
        use_auto_roi=True,
        roof_type="hard",
        input_size=392,
        soft_eave_frac=0.18,
    )
    assert len(res_a["inspector_callout_boxes_xyxy"]) >= 1

    # 3) Large red oval encircling cornice icicles (~18% frame area, low roof overlap)
    img_oval = np.full((392, 392, 3), 145, dtype=np.uint8)
    cv2.ellipse(img_oval, (240, 200), (105, 88), 0, 0, 360, (235, 20, 20), thickness=4)
    res_o = resolve_roi_and_callouts(
        rgb=img_oval,
        fpn_roof_mask=np.zeros((392, 392), dtype=bool),
        explicit_polygon=None,
        camera_roi_polygon=None,
        use_auto_roi=True,
        roof_type="hard",
        input_size=392,
        soft_eave_frac=0.18,
    )
    assert len(res_o["inspector_callout_boxes_xyxy"]) >= 1
    assert res_o["roi_source"] == "full_frame_fpn_callouts_ignored"

    # 4) Tall vertical red box around close-up hanging icicles (~25% frame area, low roof overlap)
    img_tall = np.full((392, 392, 3), 140, dtype=np.uint8)
    cv2.rectangle(img_tall, (185, 45), (350, 305), (235, 20, 20), thickness=4)
    res_t = resolve_roi_and_callouts(
        rgb=img_tall,
        fpn_roof_mask=np.zeros((392, 392), dtype=bool),
        explicit_polygon=None,
        camera_roi_polygon=None,
        use_auto_roi=True,
        roof_type="hard",
        input_size=392,
        soft_eave_frac=0.18,
    )
    assert len(res_t["inspector_callout_boxes_xyxy"]) >= 1
    assert res_t["roi_source"] == "full_frame_fpn_callouts_ignored"


def test_depth_plane_target_roof_isolation_and_eave_drop():
    from snowclearance.geometry.eave_features import extract_roof_and_eave_features

    h, w = 240, 320
    rgb = np.full((h, w, 3), 110, dtype=np.uint8)
    probs = np.zeros((3, h, w), dtype=np.float32)
    probs[0] = 0.96
    probs[1] = 0.02
    probs[2] = 0.02

    # Foreground left roof (clean) at depth=0.85 vs distant right roof (snowy) at depth=0.20
    # Both have identical area (~9% frame) so depth prior determines foreground target & isolates bg roof
    probs[0, 60:140, 30:120] = 0.04
    probs[1, 60:140, 30:120] = 0.92
    probs[2, 60:140, 30:120] = 0.04

    probs[0, 60:140, 195:285] = 0.04
    probs[1, 60:140, 195:285] = 0.10
    probs[2, 60:140, 195:285] = 0.86
    rgb[60:140, 195:285] = 235

    depth = np.full((h, w), 0.30, dtype=np.float32)
    depth[60:140, 30:120] = 0.85
    depth[60:140, 195:285] = 0.20

    feats = extract_roof_and_eave_features(
        rgb=rgb,
        probs=probs,
        ov_mask=np.zeros((h, w), dtype=bool),
        roi_mask=None,
        ink_rim_mask=None,
        vp="elevated_oblique",
        patch_tokens=None,
        has_callouts=False,
        cfg=Config(),
        depth_map=depth,
    )
    # Foreground left roof wins, distant right snowy roof is isolated in background depth plane
    assert feats["depth_isolated_bg_roofs"] >= 1
    assert feats["ambiguous_multi_roof"] is False
    assert feats["target_roof_depth_med"] is not None and feats["target_roof_depth_med"] > 0.75
    assert feats["eave_depth_drop"] is not None and feats["eave_depth_drop"] > 0.35
    assert feats["snow_frac"] < 0.05


def test_depth_verified_eave_overhang_rescue():
    cfg = Config(strict_binary=True)
    cal = Calibrator(None)
    base_feats = {
        "roof_area_pct": 1.25,
        "roof_frac": 0.0125,
        "raw_score": 0.65,
        "has_roi": False,
        "has_callouts": False,
        "roof_verifier_active": True,
        "largest_blob_fill": 0.42,
        "largest_blob_frame_frac": 0.005,
        "bridged_panel_fill": 0.45,
        "eave_matte_fill": 0.35,
        "matte_dome_on_roof": 0.40,
        "matte_dome_in_snow": 0.85,
        "dark_or_edge_break": 0.10,
        "snow_grad_med": 3.0,
        "roof_scale_px": 70.0,
        "seam_observable": False,
        "seam_algn_blk": 0.0,
        "seam_r_global": 0.0,
        "seam_radon_hp": 0.0,
        "seam_fft_dir": 0.0,
        "blob_median_green_excess": 0.0,
        "snow_frac": 0.45,
        "thin_frost_frac": 0.05,
        "small_frags": 1,
        "blob_dominance": 0.90,
        "clean_gap_in_hull": 0.05,
        "granulometry_05": 0.30,
        "mask_cleanliness_score": 0.95,
        "eave_edge_contact": 0.60,
    }
    v_snow = decide_moscow_code_verdict(
        vp="elevated_oblique",
        gate_conf=0.90,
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
    assert v_snow["code"] == "violation_snow"
    assert v_snow["is_violation"] is True

    # Same small roof area without dense matte snow must remain cleared
    bare_feats = {**base_feats, "snow_frac": 0.04, "largest_blob_fill": 0.03, "matte_dome_in_snow": 0.10}
    v_bare = decide_moscow_code_verdict(
        vp="elevated_oblique",
        gate_conf=0.90,
        cls_sim=None,
        cls_thresh=None,
        override_roof_pct=5.0,
        feats=bare_feats,
        beta_cal=cal,
        stacked_judge=None,
        icicle_boxes=[],
        roof_type="hard",
        cfg=cfg,
    )
    assert v_bare["code"] == "cleared"


def test_extended_camera_rois_bare_luma_anchor(tmp_path: Path):
    from snowclearance.inference.engine import RoofCheckEngine

    cam_file = tmp_path / "camera_rois.json"
    cam_file.write_text(
        json.dumps(
            {
                "cam_legacy": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
                "cam_anchor": {
                    "polygon": [[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]],
                    "bare_roof_luma_p50": 72.5,
                },
            }
        ),
        encoding="utf-8",
    )
    eng = RoofCheckEngine(Config(camera_rois_json=cam_file), infer_request=object())
    assert "cam_legacy" in eng.camera_rois and len(eng.camera_rois["cam_legacy"]) == 4
    assert "cam_anchor" in eng.camera_rois and len(eng.camera_rois["cam_anchor"]) == 4
    assert eng.camera_bare_luma["cam_anchor"] == 72.5
    assert "cam_legacy" not in eng.camera_bare_luma


def test_track02_v3_frost_preservation_and_cleared_ribs_remap():
    from snowclearance.training.synthesizer import remap_legacy_v2_mask_to_4class

    # 1) tier_4=1 recovers bright neutral frost even when binary snow teacher is weak (0.15)
    rgb = np.full((64, 64, 3), 50, dtype=np.uint8)
    rgb[12:52, 12:52] = 215  # bright neutral frost on roof
    roof_p = np.zeros((64, 64), dtype=np.float32)
    roof_p[10:54, 10:54] = 0.90
    weak_snow_p = np.full((64, 64), 0.15, dtype=np.float32)
    m_frost, _, st = build_4class_multiteacher_mask(rgb, roof_p, weak_snow_p, tier_4=1)
    assert st["frost_frac"] > 0.25 and st["heavy_frac"] == 0.0

    # 2) tier_4=2 preserves confident v8.2 frost without poisoning class 3
    v82_4c = np.zeros((4, 64, 64), dtype=np.float32)
    v82_4c[0] = 0.05
    v82_4c[2] = 0.70
    v82_4c[3] = 0.05
    m_t2, _, st2 = build_4class_multiteacher_mask(rgb, roof_p, weak_snow_p, tier_4=2, v82_probs_4c_hw=v82_4c)
    assert st2["frost_frac"] > 0.30 and st2["heavy_frac"] == 0.0

    # 3) client_synth_v2 cleared_ribs_visible maps bright neutral ribs to class 2 frost
    old_m = np.full((64, 64), 255, dtype=np.uint8)
    old_m[10:54, 10:54] = 0
    m_cs = remap_legacy_v2_mask_to_4class(old_m, rgb, regime="cleared_ribs_visible")
    assert int((m_cs == 2).sum()) > 500
    assert int((m_cs == 3).sum()) == 0


def test_phase2_on_roof_frost_veto(tmp_path: Path):
    jp = tmp_path / "phase2_veto_judge.json"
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
                "stack_logreg_coef": [5.0],
                "stack_logreg_intercept": -2.5,
            }
        ),
        encoding="utf-8",
    )
    judge = Phase1StackedJudge(jp)
    cfg = Config(strict_binary=True)
    cal = Calibrator(None)
    feats = {
        "roof_area_pct": 62.0,
        "roof_frac": 0.62,
        "raw_score": 0.55,
        "has_roi": False,
        "has_callouts": False,
        "largest_blob_fill": 0.25,
        "largest_blob_frame_frac": 0.15,
        "bridged_panel_fill": 0.30,
        "eave_matte_fill": 0.22,
        "matte_dome_on_roof": 0.25,
        "matte_dome_in_snow": 0.80,
        "dark_or_edge_break": 0.10,
        "snow_grad_med": 3.5,
        "roof_scale_px": 250.0,
        "seam_observable": False,
        "seam_algn_blk": 0.0,
        "seam_r_global": 0.0,
        "seam_radon_hp": 0.0,
        "seam_fft_dir": 0.0,
        "blob_median_green_excess": 0.0,
        "snow_frac": 0.28,
        "thin_frost_frac": 0.55,
        "small_frags": 2,
        "blob_dominance": 0.80,
        "clean_gap_in_hull": 0.10,
        "granulometry_05": 0.25,
        "mask_cleanliness_score": 0.90,
        "eave_edge_contact": 0.50,
        "tabular_features": {"mean_snow_prob": 0.10},  # stacked_p ~ 0.12 -> veto!
    }
    v_veto = decide_moscow_code_verdict(
        vp="on_roof",
        gate_conf=0.95,
        cls_sim=None,
        cls_thresh=None,
        override_roof_pct=5.0,
        feats=feats,
        beta_cal=cal,
        stacked_judge=judge,
        icicle_boxes=[],
        roof_type="hard",
        cfg=cfg,
    )
    assert v_veto["code"] == "cleared"
    assert "on_roof_phase2_frost_veto" in v_veto["diag"]["fails"]

    # High stacked_p (mean_snow_prob=0.90 -> stacked_p ~ 0.88) stays violation_snow
    feats_pos = {**feats, "tabular_features": {"mean_snow_prob": 0.90}}
    v_pos = decide_moscow_code_verdict(
        vp="on_roof",
        gate_conf=0.95,
        cls_sim=None,
        cls_thresh=None,
        override_roof_pct=5.0,
        feats=feats_pos,
        beta_cal=cal,
        stacked_judge=judge,
        icicle_boxes=[],
        roof_type="hard",
        cfg=cfg,
    )
    assert v_pos["code"] == "violation_snow"


def test_track02_v3_sky_negatives_corn_int8_ops_and_notebook_guards():
    from snowclearance.training.export_openvino import SELECTIVE_INT8_FP32_OPS

    # 1) Upper-frame low-gradient sky (0.15 < p_roof < 0.35) becomes explicit class 0 on non-on_roof buckets
    rgb = np.full((64, 64, 3), 220, dtype=np.uint8)
    roof_p = np.full((64, 64), 0.25, dtype=np.float32)  # ambiguous halo (previously 255 ignore everywhere)
    roof_p[28:56, 12:52] = 0.90
    snow_p = np.zeros((64, 64), dtype=np.float32)
    m_oblique, _, _ = build_4class_multiteacher_mask(rgb, roof_p, snow_p, tier_4=0, bucket="elevated_oblique")
    assert int((m_oblique[:12, :] == 0).sum()) == 12 * 64
    assert int((m_oblique[20:26, :10] == IGNORE_INDEX).sum()) == 6 * 10  # below top 20% remains ignore

    # on_roof is exempt so upper-frame snowbanks are never forced to bg
    m_on_roof, _, _ = build_4class_multiteacher_mask(rgb, roof_p, snow_p, tier_4=0, bucket="on_roof")
    assert int((m_on_roof[:12, :] == 0).sum()) == 0

    # 2) CORN probability arithmetic ops are protected in FP32 during NNCF INT8 export
    for op in ("Sigmoid", "Subtract", "Multiply", "Divide"):
        assert op in SELECTIVE_INT8_FP32_OPS

    # 3) Track 2 v3 notebook structural safeguards
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "RoofCheck_Retrain_02_Snow_Frost_CORN_Distill.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert 'Path("/content/snowclearance_repo")' in src
    assert 'Path("/content/snowclearance")' not in src
    assert '("scipy", "scipy")' in src
    assert "VERIFIED_SNOW_BENCH_ZIP" in src
    assert 'if t4 == 3 and r.get("source") == "vlm_triage":' in src
    assert "kd_mask = ((t4s[:, None, None] == 0) & (masks == 1)).float()" in src
    assert "measure_corn_int8_fp16_drift" in src
    assert "non_on_roof_top20_sky_heavy_snow_mean_pct" in src


def test_track07_fused_roof_verifier_trainer_and_notebook(tmp_path: Path):
    from snowclearance.inference.roof_verifier import FusedRoofVerifier, extract_depth_rgb_features
    from snowclearance.training.roof_verifier_trainer import (
        build_hard_negative_zones,
        eval_verifier_logits_on_pixels,
        fit_constrained_fusion_weights,
        fit_linear_depth_head,
        sample_verifier_training_pixels,
        save_fused_roof_verifier_bundle,
    )

    rng = np.random.default_rng(7)
    rgb = np.full((392, 392, 3), 120, dtype=np.uint8)
    rgb[:80, :, :] = 225  # smooth bright upper sky
    depth = np.full((294, 294), 0.30, dtype=np.float32)
    depth[180:, :] = 0.85  # close foreground balcony/railing
    seg = np.zeros((4, 392, 392), dtype=np.float32)
    seg[0] = 0.80
    seg[0, 120:260, 100:290] = 0.10
    seg[0, :60, :120] = 0.40  # simulated v8.2 sky bleed (p_roof=0.60)
    seg[1] = 1.0 - seg[0]
    tokens = rng.normal(0.0, 0.2, size=(384, 28, 28)).astype(np.float32)
    tokens[:, 8:19, 7:21] += 1.5  # distinct roof token cluster

    gt = np.zeros((392, 392), dtype=np.uint8)
    gt[120:260, 100:290] = 1

    zones = build_hard_negative_zones(rgb, np.full((392, 392), 0.80, dtype=np.float32), gt, 1.0 - seg[0], bucket="elevated_oblique")
    assert zones["sky"].sum() > 1000
    assert zones["balcony_fg"].sum() > 1000
    assert zones["v82_bleed"].sum() > 1000

    samp = sample_verifier_training_pixels(rgb, depth, seg, tokens, gt, rng, bucket="elevated_oblique")
    X_i, y_i, w_i = samp["interior"]
    X_e, y_e, w_e = samp["edge"]
    assert X_i.shape[1] == 396 and X_e.shape[1] == 396
    assert y_i.min() == 0 and y_i.max() == 1
    assert y_e.min() == 0 and y_e.max() == 1

    w_int, b_int = fit_linear_depth_head(X_i, y_i, sample_weight=w_i)
    w_edg, b_edg = fit_linear_depth_head(X_e, y_e, sample_weight=w_e)
    assert w_int.shape == (396,) and w_edg.shape == (396,)

    tok, dense = extract_depth_rgb_features(rgb, depth, seg, tokens)
    ys = np.array([150, 180, 200, 20, 40, 350], dtype=np.int32)
    xs = np.array([150, 200, 220, 40, 80, 200], dtype=np.int32)
    z_v82 = np.array([2.0, 2.0, 2.0, 0.4, 0.4, -1.4], dtype=np.float32)
    z_int = eval_verifier_logits_on_pixels(tok, dense, w_int, b_int, ys, xs)
    z_edg = eval_verifier_logits_on_pixels(tok, dense, w_edg, b_edg, ys, xs)
    y_val = np.array([1, 1, 1, 0, 0, 0], dtype=np.int32)
    fus = fit_constrained_fusion_weights(z_v82, z_int, z_edg, y_val)
    assert fus.shape == (4,) and float(fus[0]) >= 0.35 - 1e-6 and np.all(fus[1:3] > 0.0)

    info = save_fused_roof_verifier_bundle(tmp_path, w_int, b_int, w_edg, b_edg, fus)
    verifier = FusedRoofVerifier(Path(info["interior_npz"]), Path(info["edge_npz"]), Path(info["fusion_npy"]))
    prob = verifier.predict_roof_prob(rgb, depth, seg, tokens)
    assert prob.shape == (392, 392)
    assert float(prob[150:230, 130:260].mean()) > float(prob[:60, :120].mean())

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "RoofCheck_Retrain_07_Fused_Roof_Verifier_Sky_Balcony_Hardening.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert 'Path("/content/snowclearance_repo")' in src
    assert "VERIFIED_SNOW_BENCH_ZIP" in src
    assert "roof_verifier_interior.npz" in src
    assert "roof_verifier_edge.npz" in src
    assert "roof_verifier_fusion.npy" in src


def test_corn_z2_logit_adjustment_invariance_and_seam_damping():
    from snowclearance.inference.engine import (
        apply_corn_z2_logit_adjustment,
        compute_structure_tensor_coherency,
    )

    # Construct 4-class CORN probs [p0=bg, p1=bare, p2=frost, p3=heavy]
    probs_4 = np.zeros((4, 64, 64), dtype=np.float32)
    probs_4[0] = 0.10
    probs_4[1] = 0.10
    probs_4[2] = 0.60  # frost (q2 = 0.20 / 0.80 = 0.25)
    probs_4[3] = 0.20

    # Vertical standing-seam stripes on left half, flat matte snow on right half
    rgb = np.full((64, 64, 3), 210, dtype=np.uint8)
    for x in range(0, 32, 4):
        rgb[:, x : x + 2, :] = 120
    c_seam = compute_structure_tensor_coherency(rgb, out_hw=(64, 64))
    assert float(c_seam[:, 4:28].mean()) > 0.65
    assert float(c_seam[:, 48:62].mean()) < 0.05

    adj = apply_corn_z2_logit_adjustment(probs_4, z2_shift=1.015, seam_coherency=c_seam, seam_damp=0.85)
    # p0 (sky/bg) and p1 (bare metal) MUST remain identically invariant everywhere
    assert np.allclose(adj[0], probs_4[0], atol=1e-6)
    assert np.allclose(adj[1], probs_4[1], atol=1e-6)
    assert np.allclose(adj.sum(axis=0), 1.0, atol=1e-5)
    # Matte overcast right half shifts strongly toward class 3; ribbed left half stays dampened
    assert float(adj[3, :, 48:62].mean()) > float(adj[3, :, 4:28].mean()) + 0.10


def test_rank2_context_locked_zoom_fusion():
    from snowclearance.inference.engine import (
        compute_context_padded_zoom_box,
        fuse_context_locked_zoom_probs,
    )

    # Small distant roof (~1% area) centered in a 392x392 Stage-1 grid
    p4_s1 = np.zeros((4, 392, 392), dtype=np.float32)
    p4_s1[0] = 0.95  # background everywhere
    p4_s1[1] = 0.05
    p4_s1[0, 180:212, 180:212] = 0.10  # small 32x32 roof (0.67% area)
    p4_s1[1, 180:212, 180:212] = 0.10
    p4_s1[2, 180:212, 180:212] = 0.60  # Stage-1 sees mostly frost (q2=0.25)
    p4_s1[3, 180:212, 180:212] = 0.20

    roof_m = (1.0 - p4_s1[0]) >= 0.50
    zbox = compute_context_padded_zoom_box(roof_m, img_w=784, img_h=784)
    assert zbox is not None
    x0, y0, x1, y1 = zbox
    assert (x1 - x0) == (y1 - y0) and 270 <= (x1 - x0) <= 400

    # Stage-2 crop falsely predicts roof EVERYWHERE (simulating hallucination on courtyard/balcony)
    # AND predicts strong heavy snow (q2=0.90) on the roof
    p4_crop = np.zeros((4, 392, 392), dtype=np.float32)
    p4_crop[0] = 0.05
    p4_crop[1] = 0.10
    p4_crop[2] = 0.085
    p4_crop[3] = 0.765

    fused, info = fuse_context_locked_zoom_probs(p4_s1, p4_crop, zbox, img_w=784, img_h=784, beta_max=0.80)
    assert info["zoom_triggered"] is True
    assert info["zoom_verified_distant_snow"] is True
    # Outside M_allow (e.g., corner of crop at [140, 140]), Stage-2 MUST NOT hallucinate roof!
    assert float(1.0 - fused[0, 140, 140]) <= float(1.0 - p4_s1[0, 140, 140]) + 1e-5
    # Inside Stage-1 roof center [196, 196], heavy snow p3 jumps strongly from 0.20 -> >0.55
    assert float(fused[3, 196, 196]) > 0.55


def test_lowdim_pca_coral_leace_judge_trainer(tmp_path: Path):
    from snowclearance.inference.stacked_judge import Phase1StackedJudge
    from snowclearance.training.lowdim_judge_trainer import (
        fit_leace_eraser,
        fit_lowdim_v9_judge,
    )

    rng = np.random.default_rng(7)
    n_real, n_synth, d_tok, d_tab = 80, 60, 32, 4
    y_real = np.array([0] * 55 + [1] * 25, dtype=np.int32)
    y_synth = np.array([0] * 20 + [1] * 40, dtype=np.int32)
    y = np.concatenate([y_real, y_synth])
    is_synth = np.array([False] * n_real + [True] * n_synth, dtype=bool)
    groups = [f"g_{i // 2}" for i in range(len(y))]

    # Shared snow signal along dim 0, strong domain-shift artifact along dim 1
    X_tok = rng.normal(0.0, 0.5, size=(len(y), d_tok))
    X_tok[:, 0] += 1.6 * y
    X_tok[is_synth, 1] += 3.5  # strong synthetic-vs-real shortcut!
    X_tab = rng.normal(0.0, 0.5, size=(len(y), d_tab))
    X_tab[:, 0] += 1.8 * y

    # 1) Verify LEACE erases linear correlation with `is_synth`
    P = fit_leace_eraser(X_tok[:, :8], is_synth, reg=1e-6)
    Z_erased = X_tok[:, :8] @ P.T
    cov_zd = np.abs(np.cov(Z_erased.T, is_synth.astype(np.float64))[:-1, -1])
    assert float(cov_zd.max()) < 1e-4

    # 2) Verify full judge fit, symmetric Beta (a == b), and Phase1StackedJudge round-trip
    fnames = [f"f{i}" for i in range(d_tab)]
    jdict, metrics = fit_lowdim_v9_judge(
        X_tok, X_tab, y, is_synth, groups, fnames, n_pca=6, n_splits=4, seed=42
    )
    assert jdict["schema"] == "roofcheck_phase2_stacked_judge_v2"
    assert jdict["beta_calibration"]["a_log_s"] == jdict["beta_calibration"]["b_neg_log_1_minus_s"]
    assert metrics["oof_real_roc_auc"] > 0.85

    jp = tmp_path / "lowdim_judge.json"
    jp.write_text(json.dumps(jdict), encoding="utf-8")
    judge = Phase1StackedJudge(jp)
    assert judge.loaded and judge.is_phase2_corn and judge.uses_tokens

    p_neg, _ = judge.score({f"f{i}": float(X_tab[0, i]) for i in range(d_tab)}, X_tok[0].astype(np.float32))
    p_pos, _ = judge.score({f"f{i}": float(X_tab[65, i]) for i in range(d_tab)}, X_tok[65].astype(np.float32))
    assert p_neg is not None and p_pos is not None and p_pos > p_neg + 0.30


def test_soft_roof_eave_only_clearance_and_thin_green_eave_roi():
    import cv2
    from snowclearance.geometry.roi_router import apply_soft_eave_ring, resolve_roi_and_callouts

    cfg = Config(strict_binary=False)
    cal = Calibrator(None)
    base_feats = {
        "roof_area_pct": 24.0,
        "roof_frac": 0.24,
        "raw_score": 0.90,
        "has_roi": False,
        "has_callouts": False,
        "largest_blob_fill": 0.85,
        "largest_blob_frame_frac": 0.20,
        "bridged_panel_fill": 0.85,
        "eave_matte_fill": 0.25,
        "matte_dome_on_roof": 0.60,
        "matte_dome_in_snow": 0.80,
        "dark_or_edge_break": 0.05,
        "snow_grad_med": 3.5,
        "roof_scale_px": 240.0,
        "seam_observable": False,
        "seam_algn_blk": 0.0,
        "seam_r_global": 0.0,
        "seam_radon_hp": 0.0,
        "seam_fft_dir": 0.0,
        "blob_median_green_excess": 0.0,
        "snow_frac": 0.85,
        "thin_frost_frac": 0.05,
        "small_frags": 1,
        "blob_dominance": 0.95,
        "clean_gap_in_hull": 0.02,
        "granulometry_05": 0.35,
        "mask_cleanliness_score": 0.92,
        "eave_edge_contact": 0.55,
    }

    # ЖНМ-2005/04 soft roof with cleared eave perimeter -> cleared despite interior flat snow
    v_clear = decide_moscow_code_verdict(
        vp="elevated_oblique",
        gate_conf=0.95,
        cls_sim=None,
        cls_thresh=None,
        override_roof_pct=5.0,
        feats={**base_feats, "soft_eave_max_clean_frac": 0.52, "soft_bilateral_eave_apron_cleared": False},
        beta_cal=cal,
        stacked_judge=None,
        icicle_boxes=[],
        roof_type="soft",
        cfg=cfg,
    )
    assert v_clear["code"] == "cleared"
    assert "soft_roof_eaves_cleared" in v_clear["diag"]["fails"]

    # ЖНМ-2005/04 soft roof with snow-buried eaves -> violation_snow
    v_viol = decide_moscow_code_verdict(
        vp="elevated_oblique",
        gate_conf=0.95,
        cls_sim=None,
        cls_thresh=None,
        override_roof_pct=5.0,
        feats={**base_feats, "soft_eave_max_clean_frac": 0.08, "soft_bilateral_eave_apron_cleared": False},
        beta_cal=cal,
        stacked_judge=None,
        icicle_boxes=[],
        roof_type="soft",
        cfg=cfg,
    )
    assert v_viol["code"] == "violation_snow"

    # Thin diagonal green customer eave-strip polygon must stay intact through apply_soft_eave_ring & router
    h, w = 480, 640
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    pts = np.array([[180, 260], [560, 175], [570, 198], [190, 285]], dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=True, color=(30, 235, 30), thickness=4)
    fpn_roof = np.zeros((h, w), dtype=bool)
    cv2.fillPoly(fpn_roof_u8 := np.zeros((h, w), dtype=np.uint8), [pts], 1)
    fpn_roof = fpn_roof_u8 > 0
    kept_strip = apply_soft_eave_ring(fpn_roof, 0.18)
    assert int(kept_strip.sum()) == int(fpn_roof.sum())

    routed = resolve_roi_and_callouts(
        rgb=img,
        fpn_roof_mask=fpn_roof,
        explicit_polygon=None,
        camera_roi_polygon=None,
        use_auto_roi=True,
        roof_type="soft",
        input_size=392,
        soft_eave_frac=0.18,
    )
    assert routed["roi_source"] == "tier2_customer_green"
    assert routed["roi_mask"] is not None and int(routed["roi_mask"].sum()) > 100


def test_bare_roof_ground_veto_protection_and_sibling_reunion():
    from snowclearance.geometry.eave_features import extract_roof_and_eave_features
    from snowclearance.inference.roof_verifier import refine_4class_probs_with_roof_and_ground

    # 1) Dark bare-metal/bitumen roof (c_bare >= 0.48) must not be erased as wet asphalt by ground_prob
    p4 = np.zeros((4, 32, 32), dtype=np.float32)
    p4[0] = 0.05
    p4[1] = 0.85  # bare roof
    p4[2] = 0.05
    p4[3] = 0.05
    # Bottom half is snowy parking lot (c_bare < 0.48)
    p4[1, 16:, :] = 0.05
    p4[3, 16:, :] = 0.85
    ground_prob = np.full((32, 32), 0.90, dtype=np.float32)
    refined, removed = refine_4class_probs_with_roof_and_ground(
        p4, fused_roof_prob=None, ground_prob=ground_prob, ground_veto_thresh=0.65
    )
    assert float(refined[1, :16, :].mean()) > 0.70  # bare roof preserved
    assert float(refined[0, 16:, :].mean()) > 0.90  # snowy ground vetoed
    assert 0.40 <= removed <= 0.60

    # 2) Aligned roof bays split by a central dormer with gentle perspective depth drift reunite
    h, w = 240, 400
    rgb = np.full((h, w, 3), 100, dtype=np.uint8)
    probs = np.zeros((3, h, w), dtype=np.float32)
    probs[0] = 0.96
    probs[1] = 0.02
    probs[2] = 0.02
    # Right bay (1.3% frame) and center bay (0.9% frame) separated by 28px dormer gap on same roofline
    probs[0, 70:98, 220:268] = 0.05
    probs[1, 70:98, 220:268] = 0.90
    probs[2, 70:98, 220:268] = 0.05
    probs[0, 72:98, 156:192] = 0.06
    probs[1, 72:98, 156:192] = 0.89
    probs[2, 72:98, 156:192] = 0.05
    depth = np.full((h, w), 0.30, dtype=np.float32)
    depth[70:98, 220:268] = 0.58
    depth[72:98, 156:192] = 0.82
    feats = extract_roof_and_eave_features(
        rgb=rgb,
        probs=probs,
        ov_mask=np.zeros((h, w), dtype=bool),
        roi_mask=None,
        ink_rim_mask=None,
        vp="cctv_overlook",
        patch_tokens=None,
        has_callouts=False,
        cfg=Config(),
        depth_map=depth,
        roof_type="soft",
    )
    assert feats["roof_frac"] > 0.021


def test_icicle_false_positive_guards_and_street_cornice_detection():
    import cv2
    from snowclearance.geometry.roi_router import resolve_roi_and_callouts
    from snowclearance.inference.icicle_detector import detect_icicles

    # 1) Red-brick facade with dark windows/downspout must NOT emit fake red callouts or arrow hints
    h, w = 480, 360
    brick = np.zeros((h, w, 3), dtype=np.uint8)
    brick[:, :] = (185, 45, 40)  # solid red brick facade
    cv2.rectangle(brick, (60, 80), (140, 210), (45, 45, 50), -1)  # dark window hole
    cv2.rectangle(brick, (220, 40), (242, 440), (185, 188, 192), -1)  # silver downspout pipe
    routed = resolve_roi_and_callouts(
        rgb=brick,
        fpn_roof_mask=np.zeros((h, w), dtype=bool),
        explicit_polygon=None,
        camera_roi_polygon=None,
        use_auto_roi=True,
        roof_type="hard",
        input_size=392,
        soft_eave_frac=0.18,
    )
    assert routed["inspector_callout_boxes_xyxy"] == []

    # 2) Close-up on_roof worker view with >=15% roof and no callouts must skip eave icicle search
    roof_on = np.zeros((320, 320), dtype=bool)
    roof_on[80:280, 40:280] = True
    boxes_on, searched_on = detect_icicles(
        rgb=np.full((320, 320, 3), 180, dtype=np.uint8),
        roof=roof_on,
        excluded=np.zeros((320, 320), dtype=bool),
        callouts=[],
        viewpoint="on_roof",
    )
    assert boxes_on == [] and searched_on is False

    # 3) Upward street view (roof_frac < 0.005) with bright icicle teeth hanging from a dark cornice against sky
    sh, sw = 512, 320
    street = np.full((sh, sw, 3), 85, dtype=np.uint8)
    street[:200, 145:] = (210, 215, 222)  # overcast sky right/top
    street[:210, 95:145] = (55, 58, 62)   # dark cornice overhang adjacent to sky
    for tx in (122, 128, 134, 140):
        cv2.line(street, (tx, 25), (tx, 95), (230, 236, 242), thickness=2)
    tiny_stray_roof = np.zeros((sh, sw), dtype=bool)
    tiny_stray_roof[10:14, 10:14] = True  # <0.01% stray pixels should still allow cornice icicle check
    boxes_c, searched_c = detect_icicles(
        rgb=street,
        roof=tiny_stray_roof,
        excluded=np.zeros((sh, sw), dtype=bool),
        callouts=[],
        viewpoint="junk_ood",
    )
    assert searched_c is True and len(boxes_c) >= 1


def test_soft_outer_apron_and_distant_heavy_snow_rescue(tmp_path: Path):
    from snowclearance.geometry.eave_features import _compute_soft_roof_eave_metrics
    from snowclearance.inference.stacked_judge import Phase1StackedJudge

    # 1) Flat soft roof where segmentation tightly hugs white interior snow (~12% area)
    #    while cool-grey cleared metal eave aprons sit 2..16px outside on both left and right at same depth
    h, w = 240, 320
    kept = np.zeros((h, w), dtype=bool)
    kept[60:160, 100:220] = True
    snow = kept.copy()
    p_bg = np.where(kept, 0.05, 0.95).astype(np.float32)
    p_clean = np.zeros((h, w), dtype=np.float32)
    rgb = np.full((h, w, 3), 235, dtype=np.uint8)  # bright white snow everywhere by default
    # Cleared cool-grey metal aprons immediately flanking left & right edges
    rgb[55:165, 80:100] = (120, 124, 130)
    rgb[55:165, 220:240] = (120, 124, 130)
    rel_lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32) / 255.0
    sat = np.zeros((h, w), dtype=np.float32)
    depth = np.full((h, w), 0.55, dtype=np.float32)
    m_cleared = _compute_soft_roof_eave_metrics(
        kept_roof_mask=kept,
        snow_smooth=snow,
        p_bg=p_bg,
        p_clean=p_clean,
        rel_lum=rel_lum,
        sat=sat,
        rf=rgb.astype(np.int16),
        depth_hw=depth,
        excl=np.zeros((h, w), dtype=bool),
    )
    assert m_cleared["soft_bilateral_eave_apron_cleared"] is True

    # If the flanking pixels are bright snow (not cleared metal), bilateral apron MUST remain False
    rgb_snowy = np.full((h, w, 3), 235, dtype=np.uint8)
    rel_lum_s = (0.299 * rgb_snowy[..., 0] + 0.587 * rgb_snowy[..., 1] + 0.114 * rgb_snowy[..., 2]).astype(np.float32) / 255.0
    m_snowy = _compute_soft_roof_eave_metrics(
        kept_roof_mask=kept,
        snow_smooth=snow,
        p_bg=p_bg,
        p_clean=p_clean,
        rel_lum=rel_lum_s,
        sat=sat,
        rf=rgb_snowy.astype(np.int16),
        depth_hw=depth,
        excl=np.zeros((h, w), dtype=bool),
    )
    assert m_snowy["soft_bilateral_eave_apron_cleared"] is False

    # 2) Distant heavy-snow hard roof (2.8% area, 94% snow, dome=0.43, stacked_p>0.85) rescued from tiny_occlusion
    jp = tmp_path / "dist_judge.json"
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
                "stack_logreg_coef": [5.0],
                "stack_logreg_intercept": -2.0,
            }
        ),
        encoding="utf-8",
    )
    judge = Phase1StackedJudge(jp)
    v = decide_moscow_code_verdict(
        vp="elevated_oblique",
        gate_conf=0.99,
        cls_sim=None,
        cls_thresh=None,
        override_roof_pct=5.0,
        feats={
            "roof_area_pct": 2.8,
            "roof_frac": 0.028,
            "raw_score": 0.90,
            "has_roi": False,
            "has_callouts": False,
            "roof_verifier_active": True,
            "largest_blob_fill": 0.55,
            "largest_blob_frame_frac": 0.013,
            "bridged_panel_fill": 0.55,
            "eave_matte_fill": 0.36,
            "matte_dome_on_roof": 0.38,
            "matte_dome_in_snow": 0.43,
            "dark_or_edge_break": 0.50,
            "snow_grad_med": 10.6,
            "roof_scale_px": 120.0,
            "seam_observable": False,
            "seam_algn_blk": 0.0,
            "seam_r_global": 0.0,
            "seam_radon_hp": 0.0,
            "seam_fft_dir": 0.0,
            "blob_median_green_excess": 0.0,
            "snow_frac": 0.94,
            "thin_frost_frac": 0.0,
            "small_frags": 1,
            "blob_dominance": 0.95,
            "clean_gap_in_hull": 0.05,
            "granulometry_05": 0.90,
            "mask_cleanliness_score": 0.41,
            "eave_edge_contact": 1.0,
            "tabular_features": {"mean_snow_prob": 0.95},
        },
        beta_cal=Calibrator(None),
        stacked_judge=judge,
        icicle_boxes=[],
        roof_type="hard",
        cfg=Config(strict_binary=True),
    )
    assert v["code"] == "violation_snow"


def test_round2_soft_roof_eave_geometry_and_night_guard(tmp_path: Path):
    from snowclearance.geometry.eave_features import _compute_soft_roof_eave_metrics

    # 1) Frame-clipped L-corner soft roof (right edge clipped by camera border; left & bottom outer aprons bare metal)
    h, w = 240, 240
    kept = np.zeros((h, w), dtype=bool)
    kept[40:180, 70:238] = True  # right edge touches w-2 -> clipped
    snow = kept.copy()
    p_bg = np.where(kept, 0.05, 0.95).astype(np.float32)
    p_clean = np.full((h, w), 0.02, dtype=np.float32)
    rgb = np.full((h, w, 3), 235, dtype=np.uint8)
    rgb[40:180, 45:68] = (122, 126, 130)  # left metal apron
    rgb[182:205, 70:238] = (120, 124, 128)  # bottom metal apron
    rel_lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32) / 255.0
    m_lcorner = _compute_soft_roof_eave_metrics(
        kept_roof_mask=kept,
        snow_smooth=snow,
        p_bg=p_bg,
        p_clean=p_clean,
        rel_lum=rel_lum,
        sat=np.zeros((h, w), dtype=np.float32),
        rf=rgb.astype(np.int16),
        depth_hw=np.full((h, w), 0.5, dtype=np.float32),
        excl=np.zeros((h, w), dtype=bool),
    )
    assert m_lcorner["soft_bilateral_eave_apron_cleared"] is True

    # 2) Flat parapet interior on_roof (bottom-touching interior roof below open bright sky top 30%)
    kept_p = np.zeros((h, w), dtype=bool)
    kept_p[115:, :] = True
    rgb_p = np.full((h, w, 3), 210, dtype=np.uint8)
    rel_lum_p = (0.299 * rgb_p[..., 0] + 0.587 * rgb_p[..., 1] + 0.114 * rgb_p[..., 2]).astype(np.float32) / 255.0
    m_parapet = _compute_soft_roof_eave_metrics(
        kept_roof_mask=kept_p,
        snow_smooth=kept_p,
        p_bg=np.where(kept_p, 0.05, 0.95).astype(np.float32),
        p_clean=np.full((h, w), 0.02, dtype=np.float32),
        rel_lum=rel_lum_p,
        sat=np.zeros((h, w), dtype=np.float32),
        rf=rgb_p.astype(np.int16),
        depth_hw=np.full((h, w), 0.5, dtype=np.float32),
        excl=np.zeros((h, w), dtype=bool),
    )
    assert m_parapet["soft_flat_parapet_interior"] is True

    # 3) Warm-lit night on_roof snow eave guard blocks both false soft auto-clear AND daytime phase2 posterior veto
    rgb_night = np.full((h, w, 3), (105, 92, 72), dtype=np.uint8)  # dim warm sodium tint (lum~0.37, R-B=33)
    kept_n = np.zeros((h, w), dtype=bool)
    kept_n[70:190, 40:200] = True
    m_night = _compute_soft_roof_eave_metrics(
        kept_roof_mask=kept_n,
        snow_smooth=kept_n,
        p_bg=np.where(kept_n, 0.05, 0.95).astype(np.float32),
        p_clean=np.where(kept_n, 0.85, 0.02).astype(np.float32),
        rel_lum=np.full((h, w), 0.80, dtype=np.float32),
        sat=np.full((h, w), 35.0, dtype=np.float32),
        rf=rgb_night.astype(np.int16),
        depth_hw=np.full((h, w), 0.5, dtype=np.float32),
        excl=np.zeros((h, w), dtype=bool),
    )
    assert m_night["soft_night_warm_snow_eave"] is True

    jp = tmp_path / "night_phase2_judge.json"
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
                "stack_logreg_coef": [1.0],
                "stack_logreg_intercept": -1.0,  # stacked_p < 0.50 under OOD warm night lighting
            }
        ),
        encoding="utf-8",
    )
    v_night = decide_moscow_code_verdict(
        vp="on_roof",
        gate_conf=0.95,
        cls_sim=None,
        cls_thresh=None,
        override_roof_pct=5.0,
        feats={
            "roof_area_pct": 16.0,
            "roof_frac": 0.16,
            "raw_score": 0.85,
            "has_roi": False,
            "has_callouts": False,
            "largest_blob_fill": 0.72,
            "largest_blob_frame_frac": 0.12,
            "bridged_panel_fill": 0.72,
            "eave_matte_fill": 0.75,
            "matte_dome_on_roof": 0.75,
            "matte_dome_in_snow": 1.0,
            "dark_or_edge_break": 0.05,
            "snow_grad_med": 3.0,
            "roof_scale_px": 220.0,
            "seam_observable": False,
            "seam_algn_blk": 0.0,
            "seam_r_global": 0.0,
            "seam_radon_hp": 0.0,
            "seam_fft_dir": 0.0,
            "blob_median_green_excess": 0.0,
            "snow_frac": 0.75,
            "thin_frost_frac": 0.0,
            "small_frags": 1,
            "blob_dominance": 0.95,
            "clean_gap_in_hull": 0.02,
            "granulometry_05": 0.80,
            "mask_cleanliness_score": 0.95,
            "eave_edge_contact": 1.0,
            "soft_eave_max_clean_frac": 0.98,
            "soft_bilateral_eave_apron_cleared": False,
            "soft_flat_parapet_interior": False,
            "soft_night_warm_snow_eave": True,
            "tabular_features": {"mean_snow_prob": 0.50},
        },
        beta_cal=Calibrator(None),
        stacked_judge=Phase1StackedJudge(jp),
        icicle_boxes=[],
        roof_type="soft",
        cfg=Config(strict_binary=True),
    )
    assert v_night["code"] == "violation_snow"
    assert v_night["diag"]["soft_night_snow_guard"] is True


def test_track04_v3_vlm_icicle_pipeline_and_notebook(tmp_path: Path):
    import ast
    from snowclearance.training.icicle_trainer import (
        build_vlm_verified_icicle_records,
        calibrate_icicle_thresholds,
        synthesize_icicle_curtain_on_eave,
    )

    # 1) Create synthetic crop + mask files and verify VLM cross-filtering converts GDINO FPs -> Hard Negatives
    crop_p = tmp_path / "c.jpg"
    mask_pos_p = tmp_path / "m_pos.png"
    mask_neg_p = tmp_path / "m_neg.png"
    img = np.full((120, 240, 3), 130, dtype=np.uint8)
    img[:36, :] = 210  # bright sky above horizontal cornice edge at y=36
    Image.fromarray(img).save(crop_p)
    m_pos = np.zeros((120, 240), dtype=np.uint8)
    m_pos[36:75, 100:115] = 255
    Image.fromarray(m_pos).save(mask_pos_p)
    Image.fromarray(np.zeros((120, 240), dtype=np.uint8)).save(mask_neg_p)

    crop_records = [
        {"id": "real_ice", "crop_path": str(crop_p), "mask_path": str(mask_pos_p), "has_icicle": True, "dhash": "0000000000000001"},
        {"id": "pipe_fp", "crop_path": str(crop_p), "mask_path": str(mask_pos_p), "has_icicle": True, "dhash": "00000000000000f0"},
        {"id": "clean_eave", "crop_path": str(crop_p), "mask_path": str(mask_neg_p), "has_icicle": False, "dhash": "000000000000ff00"},
        {"id": "unverified_pos", "crop_path": str(crop_p), "mask_path": str(mask_pos_p), "has_icicle": True, "dhash": "0000000000ff0000"},
        {"id": "holdout_leak", "crop_path": str(crop_p), "mask_path": str(mask_pos_p), "has_icicle": True, "dhash": "ffffffffffffffff"},
    ]
    vlm_records = [
        {"id": "real_ice", "triage_model": "Qwen/Qwen3-VL-8B-Instruct", "has_icicles": True, "hazard_score": 0.90},
        {"id": "pipe_fp", "triage_model": "Qwen/Qwen3-VL-8B-Instruct", "has_icicles": False, "hazard_score": 0.05, "hard_negative_type": "bare_drainpipe"},
        {"id": "clean_eave", "triage_model": "Qwen/Qwen3-VL-8B-Instruct", "has_icicles": False, "hazard_score": 0.02, "hard_negative_type": "clean_gutter"},
        {"id": "holdout_leak", "triage_model": "Qwen/Qwen3-VL-8B-Instruct", "has_icicles": True, "hazard_score": 0.95},
    ]
    clean, stats = build_vlm_verified_icicle_records(
        crop_records=crop_records,
        vlm_records=vlm_records,
        forbidden_hashes=[int("ffffffffffffffff", 16)],
        max_hamming=10,
    )
    by_id = {r["id"]: r for r in clean}
    assert stats["vlm_verified_pos"] == 1
    assert stats["gdino_false_pos_hard_neg"] == 1
    assert stats["vlm_verified_neg"] == 1
    assert stats["quarantined_ambiguous_or_unverified"] == 1
    assert stats["holdout_excluded"] == 1
    assert by_id["real_ice"]["has_icicle"] is True and by_id["real_ice"]["force_zero_mask"] is False
    assert by_id["pipe_fp"]["has_icicle"] is False and by_id["pipe_fp"]["hard_negative"] is True and by_id["pipe_fp"]["force_zero_mask"] is True
    assert "unverified_pos" not in by_id and "holdout_leak" not in by_id

    # 2) Eave-anchored synthesizer creates valid mask on cornice crop
    syn_rgb, syn_m = synthesize_icicle_curtain_on_eave(img, np.random.default_rng(7))
    assert syn_rgb.shape == img.shape and syn_m.shape == img.shape[:2]
    assert int(syn_m.sum()) >= 48

    # 3) OOF threshold calibration enforces FPR <= 0.03 while separating positives from negatives
    val_probs = [np.full((28, 56), 0.85, dtype=np.float32) for _ in range(10)] + [
        np.full((28, 56), 0.25, dtype=np.float32) for _ in range(40)
    ]
    val_pres = [0.88] * 10 + [0.30] * 40
    val_gt = [True] * 10 + [False] * 40
    cal = calibrate_icicle_thresholds(val_probs, val_pres, val_gt, max_fpr=0.03, min_box_area=36)
    assert cal["val_fpr"] <= 0.03
    assert cal["val_f1"] >= 0.95

    # 4) Unified snow+icicle VLM response parser (ground_only_snow_trap forces tier_4=0 cleanly)
    from snowclearance.training.icicle_triage import parse_unified_vlm_triage_response

    u_heavy = parse_unified_vlm_triage_response(
        '{"roof_visible": true, "is_snow_covered": true, "snow_tier_4": 3, "snow_score": 0.92, '
        '"has_icicles": true, "icicle_score": 0.88, "ground_only_snow_trap": false, "viewpoint": "elevated_oblique"}'
    )
    assert u_heavy["snow_tier_4"] == 3 and u_heavy["tier_4"] == 3 and u_heavy["has_icicles"] is True
    u_trap = parse_unified_vlm_triage_response(
        '{"roof_visible": true, "is_snow_covered": true, "snow_tier_4": 3, "ground_only_snow_trap": true, "has_icicles": false}'
    )
    assert u_trap["snow_tier_4"] == 0 and u_trap["is_snow_covered"] is False

    # 5) Track 04 v3 + Snow v9_v5 notebook structural & syntax checks
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "RoofCheck_Retrain_04_v3_Icicle_VLM_Clean_SegNet.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_sources = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_sources) >= 8
    for src in code_sources:
        ast.parse(src)
    full_src = "\n".join(code_sources)
    assert 'Path("/content/snowclearance_repo")' in full_src
    assert 'Path("/content/snowclearance")' not in full_src
    assert "run_unified_vlm_triage" in full_src
    assert "build_vlm_verified_icicle_records" in full_src
    assert "calibrate_icicle_thresholds" in full_src
    assert "measure_icicle_int8_fp16_drift" in full_src
    assert "RUN_SNOW_V9_V5_RETRAIN" in full_src
    assert "snowclearance_v9_v5_corn392" in full_src
    assert "scan_source_tree" in full_src


