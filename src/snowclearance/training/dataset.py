"""Phase 2 PyTorch Dataset supporting 3-way controlled ablation, Roof-on-Winter Copy-Paste, and 4-class CORN."""
from __future__ import annotations

import inspect
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..diagnostics.split import assign as assign_building_split
from ..preprocessing.overlays import detect_overlay_mask
from .auto_annotate import load_clean_rgb
from .config import BUCKET_TO_ID, IGNORE_INDEX, Phase2TrainConfig
from .synthesizer import (
    apply_winter_cctv_haze,
    derive_eave_edge_band,
    paste_roof_onto_winter_background,
    remap_legacy_v2_mask_to_4class,
    synthesize_heavy_snow_class3,
    synthesize_thin_frost_class2,
    synthesize_wet_glare_and_worker_occlusion,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_phase2_augmentations(input_size: int, enable_augs: bool):
    import albumentations as A

    if not enable_augs:
        return A.Compose(
            [A.Resize(input_size, input_size, interpolation=cv2.INTER_AREA)],
            additional_targets={"roof_mask": "mask", "eave_mask": "mask"},
        )

    affine_sig = inspect.signature(A.Affine.__init__).parameters
    geom = (
        A.Affine(
            scale=(0.84, 1.16),
            translate_percent=(-0.06, 0.06),
            rotate=(-14, 14),
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=IGNORE_INDEX,
            p=0.50,
        )
        if "fill" in affine_sig
        else A.Affine(
            scale=(0.84, 1.16),
            translate_percent=(-0.06, 0.06),
            rotate=(-14, 14),
            mode=cv2.BORDER_CONSTANT,
            cval=0,
            cval_mask=IGNORE_INDEX,
            p=0.50,
        )
    )
    comp_sig = inspect.signature(A.ImageCompression.__init__).parameters
    comp = (
        A.ImageCompression(quality_range=(48, 92), p=1.0)
        if "quality_range" in comp_sig
        else A.ImageCompression(quality_lower=48, quality_upper=92, p=1.0)
    )
    return A.Compose(
        [
            A.HorizontalFlip(p=0.50),
            A.RandomRotate90(p=0.15),
            geom,
            A.RandomBrightnessContrast(brightness_limit=0.20, contrast_limit=0.22, p=0.55),
            A.HueSaturationValue(hue_shift_limit=6, sat_shift_limit=22, val_shift_limit=16, p=0.40),
            A.OneOf([A.GaussianBlur(blur_limit=(3, 5), p=1.0), comp], p=0.45),
            A.Resize(input_size, input_size, interpolation=cv2.INTER_AREA),
        ],
        additional_targets={"roof_mask": "mask", "eave_mask": "mask"},
    )


def build_building_disjoint_splits(
    real_rows: list[dict],
    synth_rows: list[dict],
    winter_ood_rows: list[dict],
    bottom_up_rows: list[dict],
    cfg: Phase2TrainConfig,
    frozen_test_groups: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Deterministic building-disjoint train/val split respecting `cfg.ablation_mode`."""
    train_items: list[dict] = []
    val_items: list[dict] = []
    rng = random.Random(cfg.seed)

    # 1) Real frames (always included; split strictly by building_group_id hash)
    for r in real_rows:
        gid = str(r.get("building_group_id") or r["id"])
        sp = assign_building_split(gid, frozen_test=frozen_test_groups)
        if sp == "test":
            continue
        item = {
            **r,
            "sample_mode": r.get("sample_mode", "real_4class"),
            "tier_4": int(r.get("tier_4", -1)),
            "roof_type_y": int(r.get("roof_type_y", -1)),
        }
        if sp == "val":
            val_items.append(item)
        else:
            rep = int(r.get("sample_weight", 2 if item["tier_4"] in (1, 3) else 1))
            train_items.extend([item] * max(1, rep))

    # 2) Winter OOD & general junk negatives (all-0 background -> fixes 00007 street bleed)
    for r in winter_ood_rows:
        gid = str(r.get("building_group_id") or r["id"])
        sp = assign_building_split(gid, frozen_test=frozen_test_groups)
        if sp == "test":
            continue
        item = {
            **r,
            "sample_mode": "winter_ood_all_bg",
            "bucket": "junk_ood",
            "tier_4": -1,
            "roof_type_y": -1,
        }
        (val_items if sp == "val" else train_items).append(item)

    # 3) Bottom-up facade gate replay
    for r in bottom_up_rows:
        gid = str(r.get("building_group_id") or r["id"])
        sp = assign_building_split(gid, frozen_test=frozen_test_groups)
        if sp == "test":
            continue
        item = {
            **r,
            "sample_mode": "gate_only",
            "bucket": "bottom_up_deferred",
            "tier_4": -1,
            "roof_type_y": -1,
        }
        (val_items if sp == "val" else train_items).append(item)

    # 4) Synthetic replay (ONLY in `real_plus_synth` ablation mode, never in val if real val exists)
    if cfg.ablation_mode == "real_plus_synth" and synth_rows:
        s_tr = []
        for r in synth_rows:
            gid = str(r.get("building_group_id") or r["id"])
            if assign_building_split(gid, frozen_test=frozen_test_groups) == "train":
                s_tr.append({
                    **r,
                    "sample_mode": "synth_v2_replay",
                    "tier_4": -1,
                    "roof_type_y": -1,
                })
        rng.shuffle(s_tr)
        cap = max(300, min(len(s_tr), int(0.85 * max(len(train_items), 300))))
        train_items.extend(s_tr[:cap])

    rng.shuffle(train_items)
    return train_items, val_items


class RoofPhase2Dataset(Dataset):
    """4-Class CORN Dataset with online Roof-on-Winter Copy-Paste and physical frost/snow synthesis."""

    def __init__(
        self,
        items: list[dict],
        cfg: Phase2TrainConfig,
        winter_bg_paths: list[Path] | None = None,
        train: bool = True,
    ):
        self.items = items
        self.cfg = cfg
        self.train = train
        self.winter_bg_paths = [Path(p) for p in (winter_bg_paths or []) if Path(p).is_file()]
        enable_augs = train and cfg.ablation_mode in ("real_plus_augs", "real_plus_synth")
        self.aug = build_phase2_augmentations(cfg.input_size, enable_augs=enable_augs)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rec = self.items[idx]
        im = load_clean_rgb(rec["image_path"], max_long_edge=1024)
        rgb = np.asarray(im)
        h, w = rgb.shape[:2]
        mode = rec["sample_mode"]
        tier_4 = int(rec.get("tier_4", -1))
        rng = np.random.default_rng(self.cfg.seed + idx * 9973 + (1 if self.train else 0))

        if mode == "gate_only":
            mask = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
            roof_m = np.zeros((h, w), dtype=np.uint8)
        elif mode == "winter_ood_all_bg":
            ov, _, _ = detect_overlay_mask(rgb)
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[ov] = IGNORE_INDEX
            roof_m = np.zeros((h, w), dtype=np.uint8)
        elif mode == "synth_v2_replay":
            old_m = np.array(Image.open(rec["mask_path"]))
            if old_m.shape != (h, w):
                old_m = cv2.resize(old_m, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = remap_legacy_v2_mask_to_4class(old_m, rgb, regime=rec.get("regime", ""))
            roof_m = ((mask >= 1) & (mask <= 3)).astype(np.uint8)
        else:
            mask = np.array(Image.open(rec["mask_path"]))
            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            if rec.get("teacher_roof_path") and Path(rec["teacher_roof_path"]).is_file():
                rm_raw = np.array(Image.open(rec["teacher_roof_path"]))
                if rm_raw.shape != (h, w):
                    rm_raw = cv2.resize(rm_raw, (w, h), interpolation=cv2.INTER_NEAREST)
                roof_m = (rm_raw > 127).astype(np.uint8)
            else:
                roof_m = ((mask >= 1) & (mask <= 3)).astype(np.uint8)

        # Online Phase 2 Synthesis (strictly gated by `ablation_mode == "real_plus_synth"`)
        if self.train and self.cfg.ablation_mode == "real_plus_synth" and mode in ("real_4class", "synth_v2_replay"):
            has_bare = int((mask == 1).sum()) >= 300
            has_heavy = int((mask == 3).sum()) >= 120
            if has_bare and not has_heavy:
                u = float(rng.random())
                if u < self.cfg.p_synth_thin_frost_c2:
                    rgb, mask = synthesize_thin_frost_class2(rgb, mask, rng)
                    tier_4 = 1
                elif u < self.cfg.p_synth_thin_frost_c2 + self.cfg.p_synth_heavy_snow_c3:
                    rgb, mask = synthesize_heavy_snow_class3(rgb, mask, rng)
                    tier_4 = 3
                elif u < (
                    self.cfg.p_synth_thin_frost_c2
                    + self.cfg.p_synth_heavy_snow_c3
                    + self.cfg.p_synth_wet_glare_or_workers
                ):
                    rgb, mask, wt4 = synthesize_wet_glare_and_worker_occlusion(rgb, mask, rng)
                    if wt4 in (0, 3):
                        tier_4 = wt4
                    roof_m = ((mask >= 1) & (mask <= 3)).astype(np.uint8)

            # Roof-on-Winter-Street Copy-Paste (teaches pixel-level rejection of snowy sidewalks/trees!)
            if self.winter_bg_paths and float(rng.random()) < self.cfg.p_copy_paste_winter_bg:
                bg_p = self.winter_bg_paths[int(rng.integers(0, len(self.winter_bg_paths)))]
                bg_rgb = np.asarray(load_clean_rgb(bg_p, max_long_edge=1024))
                rgb, mask = paste_roof_onto_winter_background(rgb, mask, bg_rgb, rng)
                roof_m = ((mask >= 1) & (mask <= 3)).astype(np.uint8)

            if float(rng.random()) < self.cfg.p_winter_cctv_haze:
                rgb = apply_winter_cctv_haze(rgb, rng)
        elif self.train and self.cfg.ablation_mode == "real_plus_augs" and mode != "gate_only":
            if float(rng.random()) < self.cfg.p_winter_cctv_haze:
                rgb = apply_winter_cctv_haze(rgb, rng)

        eave_m = derive_eave_edge_band(roof_m)
        out = self.aug(image=rgb, mask=mask, roof_mask=roof_m, eave_mask=eave_m)
        img_f = (out["image"].astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD

        return {
            "pixel_values": torch.from_numpy(img_f).permute(2, 0, 1).contiguous(),
            "mask": torch.from_numpy(out["mask"].astype(np.int64)),
            "roof_mask": torch.from_numpy((out["roof_mask"] > 0).astype(np.float32)),
            "eave_mask": torch.from_numpy((out["eave_mask"] > 0).astype(np.float32)),
            "gate_y": torch.tensor(BUCKET_TO_ID.get(rec.get("bucket", "elevated_oblique"), 2), dtype=torch.long),
            "tier_4": torch.tensor(tier_4, dtype=torch.long),
            "roof_type_y": torch.tensor(int(rec.get("roof_type_y", -1)), dtype=torch.float32),
            "is_real": torch.tensor(1 if mode == "real_4class" else 0, dtype=torch.long),
        }
