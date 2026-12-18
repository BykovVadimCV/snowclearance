"""Unit and smoke tests for Phase 2 4-class CORN dataset synthesis, losses, model, and license compliance."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from snowclearance.diagnostics.check_licenses import scan_source_tree
from snowclearance.training.auto_annotate import (
    build_4class_moscow_pseudo_mask,
    filter_commercial_safe_coco_records,
)
from snowclearance.training.config import IGNORE_INDEX, Phase2TrainConfig
from snowclearance.training.export_openvino import fit_beta_calibration_kull2017
from snowclearance.training.losses import (
    corn_logits_to_probs,
    corn_ordinal_seg_loss,
    eave_weighted_dice_boundary_loss,
    roof_ordinal_mil_loss,
)
from snowclearance.training.models_dpt_corn import (
    DINOv2SmallDPTCORNWithHeads,
    ExportableDPTCORNWrapper,
)
from snowclearance.training.synthesizer import (
    derive_eave_edge_band,
    paste_roof_onto_winter_background,
    remap_legacy_v2_mask_to_4class,
    synthesize_heavy_snow_class3,
    synthesize_thin_frost_class2,
)


class _DummyDINOv2Backbone(nn.Module):
    """Fast CPU mock matching HuggingFace DINOv2-S/14 hidden_states contract (13 states, 384-D)."""

    def __init__(self, patch_size: int = 14, embed_dim: int = 384):
        super().__init__()
        self.config = SimpleNamespace(patch_size=patch_size, hidden_size=embed_dim)
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = True, return_dict: bool = True):
        x = self.proj(pixel_values)  # (B, C, Gh, Gw)
        b, c, gh, gw = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, N, C)
        cls = tokens.mean(dim=1, keepdim=True)
        seq = torch.cat([cls, tokens], dim=1)
        return SimpleNamespace(hidden_states=tuple(seq for _ in range(13)))


def _make_standing_seam_roof(h: int = 256, w: int = 256) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.full((h, w, 3), 115, dtype=np.uint8)
    # Draw vertical standing-seam ribs every 20 px
    for x in range(10, w, 20):
        rgb[:, max(0, x - 1) : min(w, x + 2)] = 65
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[40:210, 30:225] = 1  # bare_roof
    return rgb, mask


def test_commercial_license_compliance():
    repo_src = Path(__file__).resolve().parents[1] / "src"
    assert scan_source_tree(repo_src) == []

    coco_sample = [
        {"id": 1, "license": 1},  # NC-SA -> banned
        {"id": 2, "license": 2},  # NC -> banned
        {"id": 3, "license": 4},  # CC BY 2.0 -> allowed
        {"id": 4, "license": 7},  # No known restrictions -> allowed
        {"id": 5, "license": 8},  # US Gov -> allowed
    ]
    kept = filter_commercial_safe_coco_records(coco_sample)
    assert [x["id"] for x in kept] == [3, 4, 5]


def test_synthesizer_frost_heavy_and_copy_paste():
    rng = np.random.default_rng(42)
    rgb, mask = _make_standing_seam_roof()

    # 1) Thin frost produces class 2 (never class 3!)
    f_rgb, f_mask = synthesize_thin_frost_class2(rgb, mask, rng)
    assert int((f_mask == 2).sum()) > 1000
    assert int((f_mask == 3).sum()) == 0
    assert f_rgb.shape == rgb.shape

    # 2) Heavy snow & eave drift produce class 3
    h_rgb, h_mask = synthesize_heavy_snow_class3(rgb, mask, rng, mode="eave_drift")
    assert int((h_mask == 3).sum()) > 200
    assert derive_eave_edge_band(mask > 0).sum() > 500

    # 3) Roof-on-Winter-Street Copy-Paste labels all non-roof winter snow strictly as class 0
    winter_street = np.full((320, 420, 3), 230, dtype=np.uint8)  # bright white snowy street
    cp_rgb, cp_mask = paste_roof_onto_winter_background(h_rgb, h_mask, winter_street, rng)
    assert cp_rgb.shape == winter_street.shape
    assert int((cp_mask == 0).sum()) > int(0.45 * winter_street.shape[0] * winter_street.shape[1])
    assert int((cp_mask >= 1).sum()) > 500
    assert int((cp_mask == 3).sum()) > 50


def test_4class_auto_annotator_separates_frost_and_heavy():
    rgb, mask = _make_standing_seam_roof()
    h, w = rgb.shape[:2]
    # Simulate v6 3-class teacher predicting roof snow inside mask==1
    probs = np.zeros((3, h, w), dtype=np.float32)
    probs[0] = np.where(mask == 0, 0.95, 0.05)
    probs[1] = np.where(mask == 1, 0.20, 0.02)
    probs[2] = np.where(mask == 1, 0.75, 0.03)

    # tier_4 == 1 (legal <5cm frost) -> class 2, ZERO class 3!
    m_frost, _, st_f = build_4class_moscow_pseudo_mask(rgb, probs, tier_4=1)
    assert st_f["frost_frac"] > 0.10
    assert st_f["heavy_frac"] == 0.0
    assert int((m_frost == 3).sum()) == 0

    # tier_4 == 0 (bare roof) -> class 1 only
    m_bare, _, st_b = build_4class_moscow_pseudo_mask(rgb, probs, tier_4=0)
    assert st_b["bare_frac"] > 0.30
    assert st_b["heavy_frac"] == 0.0


def test_legacy_v2_mask_remap_to_4class():
    rgb = np.full((128, 128, 3), 180, dtype=np.uint8)
    old = np.full((128, 128), IGNORE_INDEX, dtype=np.uint8)
    old[20:100, 20:100] = 0
    old[50:90, 40:80] = 1
    m_heavy = remap_legacy_v2_mask_to_4class(old, rgb, regime="heavy_covered")
    m_frost = remap_legacy_v2_mask_to_4class(old, rgb, regime="thin_frost")
    assert int((m_heavy == 3).sum()) > 1000
    assert int((m_frost == 2).sum()) > 1000 and int((m_frost == 3).sum()) == 0


def test_corn_model_losses_and_392_export_shapes():
    torch.manual_seed(0)
    model = DINOv2SmallDPTCORNWithHeads(
        backbone=_DummyDINOv2Backbone(),
        fpn_dim=64,
        rgb_skip_dim=16,
        unfreeze_last_n_blocks=0,
    )
    x = torch.randn(2, 3, 392, 392)
    out = model(x)

    assert out["corn_logits"].shape == (2, 3, 392, 392)
    assert out["eave_logits"].shape == (2, 392, 392)
    assert out["gate_logits"].shape == (2, 5)
    assert out["roof_type_logit"].shape == (2,)
    assert out["cls_emb"].shape == (2, 384)
    assert out["patch_tokens"].shape == (2, 384, 28, 28)

    probs = corn_logits_to_probs(out["corn_logits"])
    assert probs.shape == (2, 4, 392, 392)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2, 392, 392), atol=1e-4)

    target = torch.randint(0, 4, (2, 392, 392))
    target[:, :10, :] = IGNORE_INDEX
    eave = torch.zeros(2, 392, 392)
    eave[:, 180:200, :] = 1.0
    roof_m = (target >= 1).float() * (target != IGNORE_INDEX).float()
    tier4 = torch.tensor([1, 3], dtype=torch.long)

    loss = (
        corn_ordinal_seg_loss(out["corn_logits"], target, eave_band=eave)
        + eave_weighted_dice_boundary_loss(out["corn_logits"], target, eave_band=eave)
        + roof_ordinal_mil_loss(out["corn_logits"], roof_m, tier4)
    )
    assert torch.isfinite(loss)
    loss.backward()

    # Export wrapper shapes
    wrapper = ExportableDPTCORNWrapper(model.eval())
    with torch.inference_mode():
        outs = wrapper(x[:1])
    assert len(outs) == 6
    assert outs[0].shape == (1, 4, 392, 392)
    assert outs[3].shape == (1, 384, 28, 28)

    # Beta calibrator sanity
    cal = fit_beta_calibration_kull2017(
        np.array([0.01, 0.02, 0.05, 0.10, 0.65, 0.85, 0.92, 0.98]),
        np.array([0, 0, 0, 0, 1, 1, 1, 1]),
    )
    assert cal["type"] == "beta_calibration_kull2017"
    assert cal["p_at_005_020_050"][0] < cal["p_at_005_020_050"][-1]


def test_discover_baseline_dataset_images_recursive_and_dedup(tmp_path: Path) -> None:
    from PIL import Image
    from snowclearance.training.auto_annotate import (
        compute_dhash,
        discover_baseline_dataset_images,
        infer_bucket_from_subpath,
    )

    assert infer_bucket_from_subpath(Path("ЕЦХД/cam01.png")) == "cctv_overlook"
    assert infer_bucket_from_subpath(Path("С высотных зданий/a.jpg")) == "elevated_oblique"
    assert infer_bucket_from_subpath(Path("По ракурсам/x.webp")) == "elevated_oblique"

    d_echd = tmp_path / "dataset" / "ЕЦХД"
    d_high = tmp_path / "dataset" / "С высотных зданий"
    d_chk = tmp_path / "dataset" / ".ipynb_checkpoints"
    for d in (d_echd, d_high, d_chk):
        d.mkdir(parents=True, exist_ok=True)

    # Distinct synthetic patterns so dHash separates them cleanly
    yy, xx = np.mgrid[0:128, 0:128]
    img1 = np.stack([(xx * 2) % 255, (yy * 2) % 255, ((xx + yy)) % 255], axis=-1).astype(np.uint8)
    img2 = np.stack([((xx > 64) * 200 + 20), ((yy > 64) * 180 + 30), ((xx ^ yy) % 255)], axis=-1).astype(np.uint8)
    img_holdout = np.stack([((yy < 40) * 240), ((xx < 90) * 210), ((xx * 3) % 255)], axis=-1).astype(np.uint8)

    p1 = d_echd / "cam_01.png"
    p1_dup = d_high / "cam_01_copy.jpg"  # Duplicate of img1 in another subfolder -> must be deduped
    p2 = d_high / "tower_02.jpg"
    p_hold = d_echd / "holdout_03.png"
    p_chk = d_chk / "ignored.jpg"

    Image.fromarray(img1).save(p1)
    Image.fromarray(img1).save(p1_dup)
    Image.fromarray(img2).save(p2)
    Image.fromarray(img_holdout).save(p_hold)
    Image.fromarray(img2).save(p_chk)

    holdout_hash = int(compute_dhash(Image.fromarray(img_holdout)), 16)
    rows = discover_baseline_dataset_images(tmp_path / "dataset", forbidden_hashes=[holdout_hash])
    assert len(rows) == 2
    subfolders = {r["subfolder"] for r in rows}
    assert subfolders == {"ЕЦХД", "С высотных зданий"}
    buckets = {r["subfolder"]: r["bucket"] for r in rows}
    assert buckets["ЕЦХД"] == "cctv_overlook"
    assert buckets["С высотных зданий"] == "elevated_oblique"


def test_phase1_callout_icicles_and_on_roof_fallback() -> None:
    from snowclearance.config import Config
    from snowclearance.geometry.eave_features import extract_roof_and_eave_features
    from snowclearance.inference.icicle_detector import detect_icicles

    # 1) Dim overcast fluted grey icicle column inside callout over warm yellow stucco
    h, w = 240, 320
    rgb = np.full((h, w, 3), (215, 200, 145), dtype=np.uint8)  # warm yellow stucco
    # Draw vertical fluted grey/white ice column inside x=[135..165], y=[55..175]
    for x in range(138, 162):
        val = 148 if (x % 4) < 2 else 104
        rgb[55:175, x] = (val - 2, val, val + 4)
    callout = [[120, 45, 180, 185]]
    boxes, found = detect_icicles(
        rgb=rgb,
        roof=np.zeros((h, w), dtype=bool),
        excluded=np.zeros((h, w), dtype=bool),
        callouts=callout,
        viewpoint="on_roof",
    )
    assert found is True
    assert len(boxes) >= 1

    # 2) Close-up on_roof fallback rescues roof when p_bg is moderately elevated (0.65)
    probs = np.zeros((3, h, w), dtype=np.float32)
    probs[0] = 0.65
    probs[1] = 0.25
    probs[2] = 0.10
    feats = extract_roof_and_eave_features(
        rgb=rgb,
        probs=probs,
        ov_mask=np.zeros((h, w), dtype=bool),
        roi_mask=None,
        ink_rim_mask=None,
        vp="on_roof",
        patch_tokens=None,
        has_callouts=False,
        cfg=Config(),
    )
    assert feats["roof_area_pct"] > 50.0


def test_single_target_roof_central_lower_priority_and_callout_coupling() -> None:
    from snowclearance.config import Config
    from snowclearance.geometry.eave_features import (
        compute_target_roof_spatial_prior,
        extract_roof_and_eave_features,
    )
    from snowclearance.inference.icicle_detector import (
        detect_icicles,
        filter_callouts_to_target_building,
    )

    h, w = 240, 320
    # 1) Central roof vs shallow bottom-border ledge (00006/00030 pattern)
    central = np.zeros((h, w), dtype=bool)
    central[75:145, 70:230] = True  # cy ~ 0.46, cx ~ 0.47
    ledge = np.zeros((h, w), dtype=bool)
    ledge[190:240, 40:280] = True   # y0_norm = 0.79, y1 = 240 == h -> bottom ledge
    p_cent, box_cent = compute_target_roof_spatial_prior(central, callout_boxes=None, has_central_competitor=False)
    p_ledge, _ = compute_target_roof_spatial_prior(ledge, callout_boxes=None, has_central_competitor=True)
    assert p_cent > p_ledge * 2.5

    # 2) Close-up single bottom-half roof (NO central competitor) must NOT be penalized
    p_single, _ = compute_target_roof_spatial_prior(ledge, callout_boxes=None, has_central_competitor=False)
    assert p_single > p_ledge * 2.0

    # 3) Full extract_roof_and_eave_features picks central-lower building over horizon & corner shed
    probs = np.zeros((3, h, w), dtype=np.float32)
    probs[0] = 0.96
    # Horizon distant roof
    probs[1, 10:42, 60:260] = 0.90
    probs[0, 10:42, 60:260] = 0.05
    # Central lower target roof (slightly smaller pixel count than corner + horizon combined)
    probs[1, 70:145, 75:235] = 0.92
    probs[0, 70:145, 75:235] = 0.04
    # Extreme bottom-right corner shed
    probs[1, 175:239, 195:319] = 0.92
    probs[0, 175:239, 195:319] = 0.04

    rgb = np.full((h, w, 3), 140, dtype=np.uint8)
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
        callout_boxes=None,
    )
    tbox = feats["target_building_box_xyxy"]
    assert tbox is not None
    # Verify kept roof sits inside central region (not bottom-right corner or horizon)
    ys_k, _ = np.nonzero(feats["roof_mask"])
    assert 65 <= int(ys_k.mean()) <= 155

    # 4) Callout coupling filters out neighbor-building callouts (`00025`/`00027`)
    target_box = [70, 65, 240, 220]
    calls = [[100, 140, 130, 190], [275, 40, 315, 110]]  # 1st on target building, 2nd on neighbor
    kept = filter_callouts_to_target_building(calls, target_box)
    assert kept == [[100, 140, 130, 190]]

    # 5) Unattached bright vertical taper outside/without roof above (`00004` street pole) is rejected
    rgb_pole = np.full((h, w, 3), 65, dtype=np.uint8)
    for dy in range(42):
        half_w = max(1, 5 - dy // 8)
        rgb_pole[165 + dy, 45 - half_w : 45 + half_w + 1] = 240
    roof_top = np.zeros((h, w), dtype=bool)
    roof_top[70:130, 80:240] = True
    ic_boxes, _ = detect_icicles(
        rgb=rgb_pole,
        roof=roof_top,
        excluded=np.zeros((h, w), dtype=bool),
        callouts=[],
        viewpoint="elevated_oblique",
        target_building_box=target_box,
    )
    assert ic_boxes == []


def test_v81_decontaminated_pseudo_mask_and_wet_worker_synthesis() -> None:
    from snowclearance.training.auto_annotate import infer_tier4_from_teacher
    from snowclearance.training.synthesizer import synthesize_wet_glare_and_worker_occlusion

    # 1) High-gradient standing-seam roof with overconfident v6 p_snow=0.92 MUST NOT become class 3 heavy_snow
    rgb, bare_mask = _make_standing_seam_roof()
    h, w = rgb.shape[:2]
    # Add realistic bright high-gradient frost streaks along seams so grad_med >= 12 & dark_break >= 0.58
    for y in range(45, 205):
        for x in range(35, 220):
            if (x % 6) < 3:
                rgb[y, x] = (230, 232, 236)
            else:
                rgb[y, x] = (68, 70, 74)

    probs = np.zeros((3, h, w), dtype=np.float32)
    probs[0] = np.where(bare_mask == 0, 0.95, 0.03)
    probs[1] = np.where(bare_mask == 1, 0.05, 0.02)
    probs[2] = np.where(bare_mask == 1, 0.92, 0.03)

    t4 = infer_tier4_from_teacher(rgb, probs)
    assert t4 == 1
    m4, _, _ = build_4class_moscow_pseudo_mask(rgb, probs, tier_4=3, bucket="elevated_oblique")
    assert int((m4 == 3).sum()) < int(0.05 * (bare_mask == 1).sum())

    # 2) Wet glare keeps bare_roof (1); worker occlusion creates heavy (3) + wet (1) + worker PPE (0)
    rng0 = np.random.default_rng(1)
    found_wet = found_worker = False
    for seed in range(25):
        out_rgb, out_m, wt4 = synthesize_wet_glare_and_worker_occlusion(
            *_make_standing_seam_roof(), rng=np.random.default_rng(seed)
        )
        assert out_rgb.shape == (h, w, 3)
        if wt4 == 0:
            assert int((out_m == 3).sum()) == 0 and int((out_m == 1).sum()) > 500
            found_wet = True
        elif wt4 == 3:
            assert int((out_m == 3).sum()) > 200 and int((out_m == 1).sum()) > 200 and int((out_m == 0).sum()) > 200
            found_worker = True
    assert found_wet and found_worker


def test_eave_icicle_seg_net_and_detector() -> None:
    from snowclearance.training.icicle_trainer import (
        EaveIcicleSegNet,
        ExportableEaveIcicleWrapper,
        synthesize_icicle_curtain_on_eave,
    )

    # Ensure zero commercial license violations across all new code
    repo_src = Path(__file__).resolve().parents[1] / "src"
    assert scan_source_tree(repo_src) == []

    rng = np.random.default_rng(7)
    clean_eave = np.full((280, 560, 3), 120, dtype=np.uint8)
    aug_eave, mask_u8 = synthesize_icicle_curtain_on_eave(clean_eave, rng)
    assert aug_eave.shape == (280, 560, 3)
    assert int(mask_u8.sum()) > 80

    net = EaveIcicleSegNet(backbone=_DummyDINOv2Backbone(), fpn_dim=64, rgb_skip_dim=16, unfreeze_last_n_blocks=0)
    x = torch.randn(2, 3, 280, 560)
    out = net(x)
    assert out["seg_logits"].shape == (2, 1, 280, 560)
    assert out["presence_logit"].shape == (2,)
    loss = out["seg_logits"].mean() + out["presence_logit"].mean()
    loss.backward()

    wrap = ExportableEaveIcicleWrapper(net.eval())
    with torch.inference_mode():
        sp, pl = wrap(x[:1])
    assert sp.shape == (1, 1, 280, 560) and float(sp.min()) >= 0.0 and float(sp.max()) <= 1.0
    assert pl.shape == (1,)


def test_small_vertical_icicle_box_rejects_roof_boxes() -> None:
    import cv2
    from snowclearance.geometry.roi_router import resolve_roi_and_callouts
    from snowclearance.inference.icicle_detector import (
        filter_callouts_to_target_building,
        is_small_vertical_icicle_box,
    )

    h, w = 400, 600
    wide_roof_box = [120, 90, 420, 175]       # 300x85 (aspect 3.53) -> roof box, NOT icicle
    large_square_box = [100, 80, 320, 300]    # 220x220 (20.2% area) -> too large, NOT icicle
    small_vert_icicle = [260, 170, 295, 250]  # 35x80 (aspect 0.44, 1.2% area) -> valid icicle

    assert not is_small_vertical_icicle_box(wide_roof_box, h, w)
    assert not is_small_vertical_icicle_box(large_square_box, h, w)
    assert is_small_vertical_icicle_box(small_vert_icicle, h, w)

    kept = filter_callouts_to_target_building(
        [wide_roof_box, large_square_box, small_vert_icicle],
        target_building_box=[80, 70, 500, 360],
        img_shape=(h, w),
    )
    assert kept == [small_vert_icicle]

    # Wide horizontal red rectangle drawn over a roof must route as a customer target-roof ROI, not an icicle callout
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    fpn_roof = np.zeros((h, w), dtype=bool)
    fpn_roof[100:170, 130:410] = True
    cv2.rectangle(rgb, (120, 90), (420, 175), (235, 30, 30), thickness=4)
    res = resolve_roi_and_callouts(
        rgb=rgb,
        fpn_roof_mask=fpn_roof,
        explicit_polygon=None,
        camera_roi_polygon=None,
        use_auto_roi=True,
        roof_type="hard",
        input_size=392,
        soft_eave_frac=0.05,
        top_bar_h=0,
        ov_mask=None,
    )
    assert res["roi_mask"] is not None
    assert res["inspector_callout_boxes_xyxy"] == []
