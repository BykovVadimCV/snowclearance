"""Resumable Phase 2 4-Class CORN Fine-Tuning Loop with Eave Weighting and Thin-Frost Safety Tracking."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import IGNORE_INDEX, Phase2TrainConfig
from .dataset import RoofPhase2Dataset
from .losses import (
    corn_logits_to_probs,
    corn_ordinal_seg_loss,
    eave_weighted_dice_boundary_loss,
    roof_ordinal_mil_loss,
)
from .models_dpt_corn import DINOv2SmallDPTCORNWithHeads, load_v6_warm_start


def train_phase2_corn(
    train_items: list[dict],
    val_items: list[dict],
    cfg: Phase2TrainConfig,
    winter_bg_paths: list[Path] | None = None,
    device: torch.device | None = None,
) -> Path:
    """Train 392x392 Multi-Scale DPT + 4-Class CORN model with resumable checkpoints & frost safety metrics."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.output_dir) / f"checkpoints_{cfg.run_tag}_{cfg.ablation_mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = out_dir / "last.pt"
    best_weights = out_dir / f"{cfg.run_tag}_{cfg.ablation_mode}_best.pt"

    train_ds = RoofPhase2Dataset(train_items, cfg, winter_bg_paths=winter_bg_paths, train=True)
    val_ds = RoofPhase2Dataset(val_items, cfg, winter_bg_paths=None, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(dev.type == "cuda"),
        drop_last=len(train_ds) >= cfg.batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(dev.type == "cuda"),
    )

    model = DINOv2SmallDPTCORNWithHeads(
        backbone_id=cfg.backbone_id,
        num_gate_classes=cfg.num_gate_classes,
        fpn_dim=cfg.fpn_dim,
        rgb_skip_dim=cfg.rgb_skip_dim,
        unfreeze_last_n_blocks=cfg.unfreeze_last_n_blocks,
    ).to(dev)

    if cfg.warm_start_ckpt and Path(cfg.warm_start_ckpt).is_file():
        ws_info = load_v6_warm_start(model, Path(cfg.warm_start_ckpt))
        print(f"Warm-started from {cfg.warm_start_ckpt.name}: {ws_info}")

    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    param_groups = [{"params": head_params, "lr": cfg.lr_head}]
    if enc_params:
        param_groups.append({"params": enc_params, "lr": cfg.lr_backbone})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.lr_head * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    start_epoch = 0
    best_score = -1.0
    history: list[dict] = []

    if last_ckpt.is_file():
        st = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_epoch = int(st["epoch"])
        best_score = float(st.get("best_score", -1.0))
        history = list(st.get("history", []))
        print(f"Resumed {cfg.run_tag} ({cfg.ablation_mode}) from epoch {start_epoch}")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        tr_loss = 0.0
        steps = 0

        loader_it = train_loader
        try:
            from tqdm.auto import tqdm
            loader_it = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}", unit="batch", leave=False)
        except Exception:
            pass

        for batch in loader_it:
            imgs = batch["pixel_values"].to(dev, non_blocking=True)
            masks = batch["mask"].to(dev, non_blocking=True)
            roof_m = batch["roof_mask"].to(dev, non_blocking=True)
            eave_m = batch["eave_mask"].to(dev, non_blocking=True)
            gate_y = batch["gate_y"].to(dev, non_blocking=True)
            tier_4 = batch["tier_4"].to(dev, non_blocking=True)
            rt_y = batch["roof_type_y"].to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                out = model(imgs)

            # Compute all ordinal/Dice/MIL losses in FP32 for AMP safety & numerical stability
            corn_logits = out["corn_logits"].float()
            eave_logits = out["eave_logits"].float()
            gate_logits = out["gate_logits"].float()
            rt_logit = out["roof_type_logit"].float()

            l_corn = corn_ordinal_seg_loss(corn_logits, masks, eave_band=eave_m, eave_boost=cfg.eave_loss_boost)
            l_dice = eave_weighted_dice_boundary_loss(corn_logits, masks, eave_band=eave_m, eave_boost=2.0)
            l_eave = F.binary_cross_entropy_with_logits(eave_logits, eave_m)
            l_mil = roof_ordinal_mil_loss(corn_logits, roof_m, tier_4)
            l_gate = F.cross_entropy(gate_logits, gate_y)

            rt_valid = rt_y >= 0.0
            l_rt = (
                F.binary_cross_entropy_with_logits(rt_logit[rt_valid], rt_y[rt_valid])
                if rt_valid.any()
                else corn_logits.sum() * 0.0
            )

            loss = (
                l_corn
                + cfg.dice_boundary_weight * l_dice
                + cfg.eave_aux_weight * l_eave
                + cfg.mil_loss_weight * l_mil
                + cfg.gate_loss_weight * l_gate
                + cfg.roof_type_loss_weight * l_rt
            )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            tr_loss += float(loss.item())
            steps += 1

        scheduler.step()

        # Validation: 4-class mIoU + frost-as-heavy false alarm rate
        model.eval()
        inter = np.zeros(4, dtype=np.int64)
        union = np.zeros(4, dtype=np.int64)
        frost_px_total = frost_fp_heavy = 0

        with torch.inference_mode():
            for batch in val_loader:
                imgs = batch["pixel_values"].to(dev, non_blocking=True)
                masks = batch["mask"].to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                    out = model(imgs)
                probs = corn_logits_to_probs(out["corn_logits"])
                pred = probs.argmax(dim=1)
                valid = masks != IGNORE_INDEX
                for c in range(4):
                    p_c = (pred == c) & valid
                    t_c = (masks == c) & valid
                    inter[c] += int((p_c & t_c).sum().item())
                    union[c] += int((p_c | t_c).sum().item())
                t_frost = (masks == 2) & valid
                frost_px_total += int(t_frost.sum().item())
                frost_fp_heavy += int((t_frost & (pred == 3)).sum().item())

        ious = [inter[c] / max(union[c], 1) for c in range(4)]
        miou = float(np.mean(ious))
        frost_fp_rate = float(frost_fp_heavy) / max(frost_px_total, 1)
        combo = miou - 0.15 * frost_fp_rate

        rec = {
            "epoch": epoch + 1,
            "train_loss": round(tr_loss / max(steps, 1), 4),
            "ious_4c": [round(x, 4) for x in ious],
            "miou": round(miou, 4),
            "frost_false_heavy_px_rate": round(frost_fp_rate, 4),
        }
        history.append(rec)
        print(
            f"[{cfg.ablation_mode}] Ep {epoch+1:02d}/{cfg.epochs} | loss={rec['train_loss']:.4f} | "
            f"IoU(bg/bare/frost/heavy)={rec['ious_4c']} | mIoU={miou:.4f} | frost->heavy={frost_fp_rate*100:.2f}%"
        )

        tmp_last = out_dir / "last.partial"
        torch.save(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_score": max(best_score, combo),
                "history": history,
            },
            tmp_last,
        )
        os.replace(tmp_last, last_ckpt)

        if combo > best_score:
            best_score = combo
            tmp_best = out_dir / "best.partial"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "best_score": best_score,
                    "metrics": rec,
                    "config": {
                        "run_tag": cfg.run_tag,
                        "ablation_mode": cfg.ablation_mode,
                        "input_size": cfg.input_size,
                        "num_seg_classes": 4,
                        "backbone_id": cfg.backbone_id,
                    },
                },
                tmp_best,
            )
            os.replace(tmp_best, best_weights)

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return best_weights
