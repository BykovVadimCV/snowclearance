"""Commercial-safe Neural Eave-Crop Icicle Segmentation Pipeline (Apache-2.0).

Architecture & workflow:
  1) Single-target-roof eave/cornice strip cropping (`extract_target_eave_strip_box` -> `280x560`,
     40x20 DINOv2-S/14 tokens + 1/2-res HighResRGBSkipStem for 3-6px icicles & cornice fringes).
  2) Dataset mining from real inspector callout boxes + optional Apache-2.0 Grounding DINO
     (`IDEA-Research/grounding-dino-base`) + clean hard-negative eaves with realistic online
     synthesized fluted icicle curtains (`synthesize_icicle_curtain_on_eave`).
  3) FP16 GPU training + Selective Mixed-Precision NNCF INT8 OpenVINO export (`280x560`)
     producing `icicle_eave_v1_int8.xml/.bin` + SHA-256 manifest.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..diagnostics.split import assign as assign_building_split
from ..geometry.roi_router import resolve_roi_and_callouts
from ..inference.icicle_detector import (
    _detect_callout_ice_columns,
    extract_target_eave_strip_box,
    filter_callouts_to_target_building,
)
from ..preprocessing.overlays import detect_overlay_mask
from .auto_annotate import load_clean_rgb, load_jsonl
from .dataset import IMAGENET_MEAN, IMAGENET_STD
from .export_openvino import SELECTIVE_INT8_FP32_OPS, _sha256
from .models_dpt_corn import ConvBNAct, HighResRGBSkipStem, ResConvBlock

EAVE_CROP_WH = (560, 280)  # (W, H) both divisible by 14 -> 40x20 DINOv2 patches


class EaveIcicleSegNet(nn.Module):
    """DINOv2-S/14 + DPT + 1/2-res RGB skip icicle segmentation network on eave crops (`280x560`)."""

    def __init__(
        self,
        backbone_id: str = "facebook/dinov2-small",
        fpn_dim: int = 96,
        rgb_skip_dim: int = 32,
        tap_layers: tuple[int, ...] = (3, 6, 9, 12),
        unfreeze_last_n_blocks: int = 2,
        backbone: nn.Module | None = None,
    ):
        super().__init__()
        if backbone is not None:
            self.backbone = backbone
            self.patch_size = int(getattr(backbone.config, "patch_size", 14))
            self.embed_dim = int(getattr(backbone.config, "hidden_size", 384))
        else:
            from transformers import AutoModel

            self.backbone = AutoModel.from_pretrained(backbone_id)
            self.patch_size = int(self.backbone.config.patch_size)
            self.embed_dim = int(self.backbone.config.hidden_size)

        self.tap_layers = tap_layers
        self.unfreeze_last_n_blocks = unfreeze_last_n_blocks

        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_last_n_blocks > 0 and hasattr(self.backbone, "encoder"):
            for blk in self.backbone.encoder.layer[-unfreeze_last_n_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
            if hasattr(self.backbone, "layernorm"):
                for p in self.backbone.layernorm.parameters():
                    p.requires_grad = True

        self.proj = nn.ModuleList([ConvBNAct(self.embed_dim, fpn_dim, k=1, p=0) for _ in tap_layers])
        self.up_l3 = ResConvBlock(fpn_dim)
        self.up_l2 = ResConvBlock(fpn_dim)
        self.up_l1 = ResConvBlock(fpn_dim)
        self.up_l0 = ResConvBlock(fpn_dim)

        self.rgb_stem = HighResRGBSkipStem(out_ch=rgb_skip_dim)
        self.fuse_half = nn.Sequential(
            ConvBNAct(fpn_dim + rgb_skip_dim, fpn_dim, k=3, p=1),
            nn.Dropout2d(0.10),
            ConvBNAct(fpn_dim, fpn_dim // 2, k=3, p=1),
        )
        self.seg_head = nn.Conv2d(fpn_dim // 2, 1, kernel_size=1)
        self.presence_head = nn.Sequential(
            nn.LayerNorm(self.embed_dim * 2),
            nn.Linear(self.embed_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, 1),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.unfreeze_last_n_blocks == 0:
            self.backbone.eval()
        return self

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, h, w = pixel_values.shape
        gh, gw = h // self.patch_size, w // self.patch_size
        out = self.backbone(pixel_values=pixel_values, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states
        last = hs[-1]
        cls_tok = last[:, 0, :]
        patch_flat = last[:, 1:, :]

        presence_logit = self.presence_head(torch.cat([cls_tok, patch_flat.mean(dim=1)], dim=-1)).squeeze(-1)

        taps = [
            proj(hs[idx][:, 1:, :].transpose(1, 2).reshape(b, self.embed_dim, gh, gw))
            for idx, proj in zip(self.tap_layers, self.proj)
        ]
        f = self.up_l3(taps[3])
        f = self.up_l2(
            F.interpolate(f, size=(gh * 2, gw * 2), mode="bilinear", align_corners=False)
            + F.interpolate(taps[2], size=(gh * 2, gw * 2), mode="bilinear", align_corners=False)
        )
        f = self.up_l1(
            F.interpolate(f, size=(h // 4, w // 4), mode="bilinear", align_corners=False)
            + F.interpolate(taps[1], size=(h // 4, w // 4), mode="bilinear", align_corners=False)
        )
        f = self.up_l0(
            F.interpolate(f, size=(h // 2, w // 2), mode="bilinear", align_corners=False)
            + F.interpolate(taps[0], size=(h // 2, w // 2), mode="bilinear", align_corners=False)
        )

        rgb_f = self.rgb_stem(pixel_values)
        if rgb_f.shape[-2:] != f.shape[-2:]:
            rgb_f = F.interpolate(rgb_f, size=f.shape[-2:], mode="bilinear", align_corners=False)
        dec = self.fuse_half(torch.cat([f, rgb_f], dim=1))
        seg_logits = F.interpolate(self.seg_head(dec), size=(h, w), mode="bilinear", align_corners=False)
        return {"seg_logits": seg_logits, "presence_logit": presence_logit}


class ExportableEaveIcicleWrapper(nn.Module):
    """Static OpenVINO wrapper outputting `(seg_probs, presence_logit)`."""

    def __init__(self, core: EaveIcicleSegNet):
        super().__init__()
        self.core = core

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.core(pixel_values)
        return torch.sigmoid(out["seg_logits"].float()), out["presence_logit"].float()


def synthesize_icicle_curtain_on_eave(
    crop_rgb: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize translucent fluted icicle curtains and frozen downspout columns along an eave crop."""
    h, w = crop_rgb.shape[:2]
    out = crop_rgb.astype(np.float32)
    ice_layer = np.zeros((h, w, 3), dtype=np.float32)
    alpha_map = np.zeros((h, w), dtype=np.float32)
    mask_u8 = np.zeros((h, w), dtype=np.uint8)

    y_anchor = int(rng.uniform(0.14, 0.36) * h)
    n_clusters = int(rng.integers(1, 3))
    for _ in range(n_clusters):
        cx0 = int(rng.uniform(0.12, 0.65) * w)
        span_w = int(rng.uniform(0.14, 0.35) * w)
        n_teeth = int(rng.integers(4, 13))
        dx = max(4, span_w // max(n_teeth, 1))
        for j in range(n_teeth):
            tx = min(w - 4, max(4, cx0 + j * dx + int(rng.integers(-2, 3))))
            top_half = int(rng.integers(3, 8))
            tip_len = int(rng.uniform(0.16, 0.56) * h)
            y_tip = min(h - 3, y_anchor + tip_len)
            if y_tip - y_anchor < 12:
                continue
            pts = np.array(
                [
                    [max(0, tx - top_half), y_anchor],
                    [min(w - 1, tx + top_half), y_anchor],
                    [tx + int(rng.integers(-1, 2)), y_tip],
                ],
                dtype=np.int32,
            )
            tooth_m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(tooth_m, [pts], 1)
            mask_u8 |= tooth_m

            # Cool specular ice core + darker vertical fluting highlight
            shade = float(rng.uniform(175.0, 232.0))
            col = np.array([shade - 8.0, shade, min(250.0, shade + 12.0)], dtype=np.float32)
            flute_col = col * 0.72
            tm_b = tooth_m > 0
            ice_layer[tm_b] = col
            # Internal vertical ridge highlight
            cv2.line(ice_layer, (tx, y_anchor + 1), (tx, max(y_anchor + 2, y_tip - 3)), tuple(flute_col.tolist()), 1)
            alpha_map[tm_b] = float(rng.uniform(0.62, 0.90))

    if int(mask_u8.sum()) < 80:
        return crop_rgb, np.zeros((h, w), dtype=np.uint8)

    alpha_blur = cv2.GaussianBlur(alpha_map, (3, 3), 0.7)[..., None]
    out_rgb = np.clip(out * (1.0 - alpha_blur) + ice_layer * alpha_blur, 0.0, 255.0).astype(np.uint8)
    return out_rgb, (mask_u8 > 0).astype(np.uint8)


def _refine_boxes_to_eave_mask(
    crop_rgb: np.ndarray,
    boxes_rel_xyxy: list[list[int]],
) -> np.ndarray:
    """Convert `[x1, y1, x2, y2]` box detections in a strip crop into a clean binary icicle mask."""
    ch, cw = crop_rgb.shape[:2]
    mask = np.zeros((ch, cw), dtype=np.uint8)
    if not boxes_rel_xyxy:
        return mask

    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    gx_abs = np.abs(cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16.0)
    rf = crop_rgb.astype(np.int16)
    cool_neutral = (np.ptp(rf, axis=2) <= 46) & ((rf[..., 0] - rf[..., 2]) <= 18)

    for bx1, by1, bx2, by2 in boxes_rel_xyxy:
        x1 = max(0, min(cw - 1, int(bx1)))
        y1 = max(0, min(ch - 1, int(by1)))
        x2 = max(x1 + 1, min(cw, int(bx2)))
        y2 = max(y1 + 1, min(ch, int(by2)))
        sub = cool_neutral[y1:y2, x1:x2] & (gray[y1:y2, x1:x2] >= 88) & (gx_abs[y1:y2, x1:x2] >= 5.0)
        if int(sub.sum()) >= 24:
            sub_u8 = cv2.morphologyEx(sub.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
            mask[y1:y2, x1:x2] |= sub_u8
        else:
            # Elliptic interior fallback so boxes always carry positive supervision
            ell = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
            cv2.ellipse(
                ell,
                ((x2 - x1) // 2, (y2 - y1) // 2),
                (max(2, (x2 - x1) // 3), max(4, int(0.45 * (y2 - y1)))),
                0.0,
                0.0,
                360.0,
                1,
                -1,
            )
            mask[y1:y2, x1:x2] |= ell
    return mask


def mine_icicle_eave_dataset(
    baseline_rows: list[dict],
    roof_engine,
    out_dir: Path,
    use_grounding_dino: bool = True,
    gdino_model_id: str = "IDEA-Research/grounding-dino-base",
    box_threshold: float = 0.26,
    max_images: int | None = None,
    show_progress: bool = True,
) -> Path:
    """Harvest single-target-roof eave crops + binary icicle masks for training `EaveIcicleSegNet`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    masks_dir = out_dir / "masks"
    crops_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "icicle_eave_manifest.jsonl"

    done_ids = {r["id"] for r in load_jsonl(manifest_path) if r.get("id")}
    rows = baseline_rows[:max_images] if max_images is not None else baseline_rows
    pending = [r for r in rows if r["id"] not in done_ids]
    if not pending:
        return manifest_path

    gdino_proc = None
    gdino_model = None
    gdino_dev = "cuda" if torch.cuda.is_available() else "cpu"
    if use_grounding_dino:
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            gdino_proc = AutoProcessor.from_pretrained(gdino_model_id)
            gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_model_id).to(gdino_dev).eval()
        except Exception as exc:
            print(f"Grounding DINO unavailable ({exc}); mining using callout boxes + optical rules only.")
            gdino_proc = None
            gdino_model = None

    it = pending
    if show_progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(pending, desc="Mining single-roof eave icicle crops", unit="img")
        except Exception:
            pass

    with manifest_path.open("a", encoding="utf-8") as mf:
        for idx, row in enumerate(it, start=1):
            img_path = Path(row["image_path"])
            if not img_path.is_file():
                continue
            try:
                im = load_clean_rgb(img_path, max_long_edge=1280)
            except Exception:
                continue
            rgb = np.asarray(im)
            h, w = rgb.shape[:2]

            tbox = None
            callouts: list[list[int]] = []
            vp = row.get("bucket", "elevated_oblique")
            if roof_engine is not None:
                v, _ = roof_engine.inspect(img_path.read_bytes(), use_auto_roi=True, return_visual=False)
                tbox = v.get("target_building_box_xyxy")
                callouts = list(v.get("inspector_callout_boxes_xyxy") or [])
                vp = v.get("viewpoint", vp)
            else:
                ov_mask, _, top_bar_h = detect_overlay_mask(rgb)
                roi_r = resolve_roi_and_callouts(
                    rgb=rgb,
                    fpn_roof_mask=np.zeros((h, w), dtype=bool),
                    explicit_polygon=None,
                    camera_roi_polygon=None,
                    use_auto_roi=True,
                    roof_type="hard",
                    input_size=392,
                    soft_eave_frac=0.05,
                    top_bar_h=top_bar_h,
                    ov_mask=ov_mask,
                )
                callouts = list(roi_r.get("inspector_callout_boxes_xyxy") or [])

            # Build crop tightly around the target building's eave zone + target callouts
            fake_roof = np.zeros((h, w), dtype=bool)
            if tbox is not None:
                bx0, by0, bx1, by1 = tbox
                # Upper ~58% of target building box covers the roof polygon; extract_target_eave_strip_box crops lower eave
                roof_y1 = max(by0 + 8, by0 + int(0.58 * max(1, by1 - by0)))
                fake_roof[max(0, by0) : min(h, roof_y1), max(0, bx0) : min(w, bx1)] = True
            filtered_calls = filter_callouts_to_target_building(callouts, tbox, img_shape=(h, w))
            strip = extract_target_eave_strip_box(h, w, fake_roof, tbox, filtered_calls, vp)
            if strip is None:
                continue

            sx0, sy0, sx1, sy1 = strip
            crop_rgb = rgb[sy0:sy1, sx0:sx1]
            ch, cw = crop_rgb.shape[:2]

            pos_boxes_rel: list[list[int]] = []
            # 1) Confirmed small+vertical target inspector callout icicles
            if filtered_calls:
                gray_f = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                gx_f = np.abs(cv2.Scharr(gray_f, cv2.CV_32F, 1, 0) / 16.0)
                gy_f = np.abs(cv2.Scharr(gray_f, cv2.CV_32F, 0, 1) / 16.0)
                ov_f, _, _ = detect_overlay_mask(rgb)
                for cb in _detect_callout_ice_columns(rgb, gray_f, gx_f, gy_f, ov_f, filtered_calls):
                    rx1, ry1 = max(0, cb[0] - sx0), max(0, cb[1] - sy0)
                    rx2, ry2 = min(cw, cb[2] - sx0), min(ch, cb[3] - sy0)
                    bw_c, bh_c = rx2 - rx1, ry2 - ry1
                    if bw_c >= 4 and bh_c >= 8 and (float(bw_c) / float(max(bh_c, 1)) <= 1.20):
                        pos_boxes_rel.append([rx1, ry1, rx2, ry2])

            # 2) Optional zero-shot Apache-2.0 Grounding DINO teacher on the target eave strip
            # Strictly filter to small + vertical boxes so wide roof/cornice slabs are never labeled as icicles
            if gdino_model is not None and gdino_proc is not None:
                crop_pil = Image.fromarray(crop_rgb)
                inputs = gdino_proc(
                    images=crop_pil,
                    text=[["icicle", "hanging ice", "frozen drainpipe"]],
                    return_tensors="pt",
                ).to(gdino_dev)
                with torch.inference_mode():
                    outputs = gdino_model(**inputs)
                post = gdino_proc.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=box_threshold,
                    text_threshold=0.22,
                    target_sizes=[(ch, cw)],
                )[0]
                crop_area = float(max(1, ch * cw))
                for box in post["boxes"].cpu().tolist():
                    bx1, by1, bx2, by2 = map(int, box)
                    bw_i, bh_i = bx2 - bx1, by2 - by1
                    aspect_i = float(bw_i) / float(max(bh_i, 1))
                    area_i = float(bw_i * bh_i) / crop_area
                    if (
                        bh_i >= 10
                        and bw_i >= 3
                        and bw_i <= int(0.18 * cw)
                        and area_i <= 0.14
                        and aspect_i <= 1.15
                    ):
                        pos_boxes_rel.append([bx1, by1, bx2, by2])

            mask_u8 = _refine_boxes_to_eave_mask(crop_rgb, pos_boxes_rel)
            has_icicle = int(mask_u8.sum()) >= 24

            crop_out = crops_dir / f"{row['id']}.jpg"
            mask_out = masks_dir / f"{row['id']}.png"
            Image.fromarray(crop_rgb).save(crop_out, format="JPEG", quality=92)
            Image.fromarray((mask_u8 * 255).astype(np.uint8), mode="L").save(mask_out)

            rec = {
                "id": row["id"],
                "crop_path": str(crop_out),
                "mask_path": str(mask_out),
                "building_group_id": row.get("building_group_id", row["id"]),
                "has_icicle": bool(has_icicle),
                "n_boxes": len(pos_boxes_rel),
            }
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 25 == 0:
                mf.flush()

    if gdino_model is not None:
        del gdino_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return manifest_path


class _EaveIcicleDataset(Dataset):
    def __init__(self, records: list[dict], train: bool = True, seed: int = 42):
        self.records = records
        self.train = train
        self.seed = seed
        self.in_w, self.in_h = EAVE_CROP_WH

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        rgb = np.asarray(load_clean_rgb(rec["crop_path"], max_long_edge=960))
        mask = (np.array(Image.open(rec["mask_path"])) > 127).astype(np.uint8)
        if mask.shape != rgb.shape[:2]:
            mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        rng = np.random.default_rng(self.seed + idx * 7919)
        has_ice = bool(rec.get("has_icicle", False))
        # Synthesize crisp icicle curtains on 50% of clean hard negatives during training
        if self.train and not has_ice and rng.random() < 0.50:
            rgb, mask = synthesize_icicle_curtain_on_eave(rgb, rng)
            has_ice = int(mask.sum()) >= 40

        if self.train and rng.random() < 0.50:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])

        rgb_r = np.asarray(Image.fromarray(rgb).resize((self.in_w, self.in_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        mask_r = cv2.resize(mask, (self.in_w, self.in_h), interpolation=cv2.INTER_NEAREST)
        img_n = np.transpose((rgb_r - IMAGENET_MEAN) / IMAGENET_STD, (2, 0, 1)).astype(np.float32)

        return {
            "pixel_values": torch.from_numpy(img_n),
            "mask": torch.from_numpy((mask_r > 0).astype(np.float32)),
            "presence": torch.tensor(1.0 if has_ice else 0.0, dtype=torch.float32),
        }


def train_eave_icicle_net(
    manifest_path: Path,
    out_dir: Path,
    epochs: int = 8,
    batch_size: int = 12,
    lr: float = 1.2e-4,
    backbone: nn.Module | None = None,
    seed: int = 42,
) -> Path:
    """Train `EaveIcicleSegNet` on single-roof eave crops using building-disjoint splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_jsonl(manifest_path)
    tr_recs, val_recs = [], []
    for r in records:
        sp = assign_building_split(str(r.get("building_group_id") or r["id"]))
        if sp == "val":
            val_recs.append(r)
        elif sp != "test":
            tr_recs.append(r)
    if not val_recs and len(tr_recs) >= 4:
        cut = max(1, int(0.15 * len(tr_recs)))
        val_recs, tr_recs = tr_recs[:cut], tr_recs[cut:]

    train_loader = DataLoader(_EaveIcicleDataset(tr_recs, train=True, seed=seed), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(_EaveIcicleDataset(val_recs, train=False, seed=seed), batch_size=batch_size, shuffle=False, num_workers=0)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EaveIcicleSegNet(backbone=backbone, unfreeze_last_n_blocks=2 if backbone is None else 0).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    best_f1 = -1.0
    best_path = out_dir / "icicle_eave_v1_best.pt"
    history: list[dict] = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            x = batch["pixel_values"].to(dev)
            m = batch["mask"].to(dev)
            pres = batch["presence"].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                out = model(x)
            seg_l = out["seg_logits"][:, 0].float()
            pres_l = out["presence_logit"].float()
            bce = F.binary_cross_entropy_with_logits(seg_l, m)
            probs = torch.sigmoid(seg_l)
            inter = (probs * m).sum()
            dice = 1.0 - (2.0 * inter + 1.0) / (probs.sum() + m.sum() + 1.0)
            p_bce = F.binary_cross_entropy_with_logits(pres_l, pres)
            loss = bce + 0.65 * dice + 0.35 * p_bce
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_loss += float(loss.item())
        sched.step()

        model.eval()
        tp = fp = fn = 0
        with torch.inference_mode():
            for batch in val_loader:
                x = batch["pixel_values"].to(dev)
                m = batch["mask"].to(dev) > 0.5
                with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                    out = model(x)
                pred = torch.sigmoid(out["seg_logits"][:, 0].float()) >= 0.45
                tp += int((pred & m).sum().item())
                fp += int((pred & (~m)).sum().item())
                fn += int(((~pred) & m).sum().item())
        f1 = (2.0 * tp) / float(max(2 * tp + fp + fn, 1))
        history.append({"epoch": ep, "train_loss": round(tr_loss / max(1, len(train_loader)), 4), "val_f1": round(f1, 4)})
        if f1 >= best_f1:
            best_f1 = f1
            torch.save({"model": model.state_dict(), "epoch": ep, "val_f1": best_f1}, best_path)

    (out_dir / "icicle_train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return best_path


def export_eave_icicle_openvino(
    model: EaveIcicleSegNet,
    calib_crops: list[np.ndarray],
    out_dir: Path,
    model_stem: str = "icicle_eave_v1",
) -> dict:
    """Export `EaveIcicleSegNet` to Selective Mixed-Precision NNCF INT8 OpenVINO IR (`280x560`)."""
    import nncf
    import openvino as ov

    out_dir.mkdir(parents=True, exist_ok=True)
    in_w, in_h = EAVE_CROP_WH
    fp16_xml = out_dir / "fp16" / f"{model_stem}.xml"
    int8_xml = out_dir / "int8" / f"{model_stem}_int8.xml"
    fp16_xml.parent.mkdir(parents=True, exist_ok=True)
    int8_xml.parent.mkdir(parents=True, exist_ok=True)

    wrapper = ExportableEaveIcicleWrapper(model.cpu().eval()).eval()
    dummy = torch.randn(1, 3, in_h, in_w, dtype=torch.float32)

    ov_model = ov.convert_model(
        wrapper,
        example_input=dummy,
        input=[ov.PartialShape([1, 3, in_h, in_w])],
    )
    ov_model.inputs[0].set_names({"pixel_values"})
    for idx, name in enumerate(("icicle_probs", "presence_logit")):
        if idx < len(ov_model.outputs):
            ov_model.outputs[idx].set_names({name})

    ov.save_model(ov_model, str(fp16_xml), compress_to_fp16=True)

    present_types = {op.get_type_name() for op in ov_model.get_ops()}
    keep_fp32_types = [t for t in SELECTIVE_INT8_FP32_OPS if t in present_types]
    head_op_names = [
        op.get_friendly_name()
        for op in ov_model.get_ops()
        if any(tok in op.get_friendly_name().lower() for tok in ("seg_head", "presence", "pres_head"))
    ]
    ignored_scope = (
        nncf.IgnoredScope(types=keep_fp32_types, names=head_op_names)
        if (keep_fp32_types or head_op_names)
        else None
    )

    cal_ds = nncf.Dataset(calib_crops, lambda x: x)
    mt = getattr(nncf.ModelType, "TRANSFORMER", getattr(nncf.ModelType, "Transformer", None))
    q_kwargs = dict(
        model_type=mt,
        target_device=nncf.TargetDevice.CPU,
        subset_size=len(calib_crops),
        fast_bias_correction=True,
    )
    if ignored_scope is not None:
        q_kwargs["ignored_scope"] = ignored_scope
    quantized = nncf.quantize(ov_model, cal_ds, **q_kwargs)
    ov.save_model(quantized, str(int8_xml))

    int8_bin = int8_xml.with_suffix(".bin")
    manifest = {
        "bundle_version": model_stem,
        "input_wh": [in_w, in_h],
        "named_outputs": ["icicle_probs", "presence_logit"],
        "fp32_protected_ops": keep_fp32_types,
        "artifacts": {
            "model_xml": {"filename": int8_xml.name, "sha256": _sha256(int8_xml)},
            "model_bin": {"filename": int8_bin.name, "sha256": _sha256(int8_bin)},
        },
    }
    manifest_path = out_dir / "bundle_manifest.sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"fp16_xml": str(fp16_xml), "int8_xml": str(int8_xml), "manifest": str(manifest_path)}
