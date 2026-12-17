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

