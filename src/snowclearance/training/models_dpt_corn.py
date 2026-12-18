"""DINOv2-S/14 + Multi-Scale DPT + High-Res RGB Skip + 4-Class CORN Ordinal Decoder.

Upgrades the legacy flat 3-class FPN (`DINOv2SmallFPN3ClassWithGate`) in five ways:
  1) Runs natively at `392x392` (`28x28` tokens -> 2.05x fewer FLOPs, 3.05x less self-attention).
  2) Replaces flat `1/14 -> 1/4 -> 1/1` bilinear upsampling with progressive multi-scale DPT fusion
     (`1/14 -> 1/7 -> 1/4 -> 1/2`) fused with a lightweight 2-layer High-Res RGB Skip Stem (`1/2` scale)
     for crisp eave boundaries and narrow parapet snowbanks.
  3) Outputs 3 conditional CORN ordinal logits -> 4 monotonically ordered classes:
     `[non_roof_bg, bare_roof, thin_frost_<5cm_ribs_visible, heavy_snow_>=5cm]`.
  4) Adds an auxiliary binary `eave_edge_band` head and a zero-FLOP `[CLS]` `hard_vs_soft` roof head.
  5) Exposes `ExportableDPTCORNWrapper` returning named OpenVINO outputs (`seg_probs_4c`, `gate_logits`,
     `cls_emb`, `patch_tokens`, `eave_logits`, `roof_type_logit`) ready for `snowclearance` v4.x inference.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import corn_logits_to_probs


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResConvBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = ConvBNAct(ch, ch, k=3, p=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class HighResRGBSkipStem(nn.Module):
    """Lightweight 2-layer RGB edge stem at 1/2 input resolution (<0.4 GFLOPs at 392x392)."""

    def __init__(self, out_ch: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(3, out_ch // 2, k=3, s=2, p=1),   # 1/2 res (196x196)
            ConvBNAct(out_ch // 2, out_ch, k=3, s=1, p=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class DINOv2SmallDPTCORNWithHeads(nn.Module):
    def __init__(
        self,
        backbone_id: str = "facebook/dinov2-small",
        num_gate_classes: int = 5,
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

        # Multi-scale DPT projections from the 4 transformer taps (shallow -> deep)
        self.proj = nn.ModuleList([ConvBNAct(self.embed_dim, fpn_dim, k=1, p=0) for _ in tap_layers])
        self.up_l3 = ResConvBlock(fpn_dim)
        self.up_l2 = ResConvBlock(fpn_dim)
        self.up_l1 = ResConvBlock(fpn_dim)
        self.up_l0 = ResConvBlock(fpn_dim)

        # High-resolution 1/2-scale RGB edge skip fusion
        self.rgb_stem = HighResRGBSkipStem(out_ch=rgb_skip_dim)
        self.fuse_half = nn.Sequential(
            ConvBNAct(fpn_dim + rgb_skip_dim, fpn_dim, k=3, p=1),
            nn.Dropout2d(0.10),
            ConvBNAct(fpn_dim, fpn_dim // 2, k=3, p=1),
        )

        # 3 conditional CORN ordinal logits -> 4 ordered classes [bg, bare_roof, thin_frost, heavy_snow]
        self.corn_head = nn.Conv2d(fpn_dim // 2, 3, kernel_size=1)
        # Auxiliary eave-edge boundary head
        self.eave_head = nn.Conv2d(fpn_dim // 2, 1, kernel_size=1)

        # Shared [CLS] + mean-patch heads: 5-class viewpoint gate & binary hard(0)/soft(1) roof material
        self.gate_head = nn.Sequential(
            nn.LayerNorm(self.embed_dim * 2),
            nn.Linear(self.embed_dim * 2, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_gate_classes),
        )
        self.roof_type_head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, 64),
            nn.GELU(),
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
        patch_grid = patch_flat.transpose(1, 2).reshape(b, self.embed_dim, gh, gw)

        gate_logits = self.gate_head(torch.cat([cls_tok, patch_flat.mean(dim=1)], dim=-1))
        roof_type_logit = self.roof_type_head(cls_tok).squeeze(-1)

        # Progressive DPT reassembly: 1/14 -> 1/7 -> 1/4 -> 1/2
        taps = [
            proj(hs[idx][:, 1:, :].transpose(1, 2).reshape(b, self.embed_dim, gh, gw))
            for idx, proj in zip(self.tap_layers, self.proj)
        ]
        f = self.up_l3(taps[3])
        f = self.up_l2(F.interpolate(f, size=(gh * 2, gw * 2), mode="bilinear", align_corners=False) + F.interpolate(taps[2], size=(gh * 2, gw * 2), mode="bilinear", align_corners=False))
        f = self.up_l1(F.interpolate(f, size=(h // 4, w // 4), mode="bilinear", align_corners=False) + F.interpolate(taps[1], size=(h // 4, w // 4), mode="bilinear", align_corners=False))
        f = self.up_l0(F.interpolate(f, size=(h // 2, w // 2), mode="bilinear", align_corners=False) + F.interpolate(taps[0], size=(h // 2, w // 2), mode="bilinear", align_corners=False))

        rgb_f = self.rgb_stem(pixel_values)
        if rgb_f.shape[-2:] != f.shape[-2:]:
            rgb_f = F.interpolate(rgb_f, size=f.shape[-2:], mode="bilinear", align_corners=False)
        dec = self.fuse_half(torch.cat([f, rgb_f], dim=1))

        corn_logits = F.interpolate(self.corn_head(dec), size=(h, w), mode="bilinear", align_corners=False)
        eave_logits = F.interpolate(self.eave_head(dec), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)

        return {
            "corn_logits": corn_logits,
            "eave_logits": eave_logits,
            "gate_logits": gate_logits,
            "roof_type_logit": roof_type_logit,
            "cls_emb": F.normalize(cls_tok.float(), dim=-1),
            "patch_tokens": patch_grid,
        }


class ExportableDPTCORNWrapper(nn.Module):
    """Tuple-output wrapper for clean named OpenVINO export (compatible with v4.x 4-output contract)."""

    def __init__(self, model: DINOv2SmallDPTCORNWithHeads):
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor):
        out = self.model(pixel_values)
        seg_probs_4c = corn_logits_to_probs(out["corn_logits"])
        return (
            seg_probs_4c,
            out["gate_logits"],
            out["cls_emb"],
            out["patch_tokens"],
            out["eave_logits"].unsqueeze(1),
            out["roof_type_logit"].unsqueeze(1),
        )


_DINOV2_ATTN_4_TO_5 = (
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
)


def remap_dinov2_state_dict(src: dict[str, torch.Tensor], dst_keys: set[str] | dict) -> dict[str, torch.Tensor]:
    """Translate DINOv2 attention keys transparently between transformers 4.x and 5.x naming."""
    target = set(dst_keys)
    out: dict[str, torch.Tensor] = {}
    for k, v in src.items():
        if k in target:
            out[k] = v
            continue
        nk = k
        for old_s, new_s in _DINOV2_ATTN_4_TO_5:
            if old_s in nk:
                nk = nk.replace(old_s, new_s)
            elif new_s in nk:
                nk = nk.replace(new_s, old_s)
        out[nk if nk in target else k] = v
    return out


def load_v6_warm_start(model: DINOv2SmallDPTCORNWithHeads, ckpt_path: Path) -> dict[str, int]:
    """Transfer compatible weights from a `v6` or `v8` checkpoint across transformers 4.x/5.x."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src = state["model"] if isinstance(state, dict) and "model" in state else state
    dst = model.state_dict()
    remapped = remap_dinov2_state_dict(src, dst.keys())
    matched = {k: v for k, v in remapped.items() if k in dst and dst[k].shape == v.shape}
    missing = [k for k in dst if k not in matched]
    model.load_state_dict(matched, strict=False)
    return {"loaded_tensors": len(matched), "fresh_tensors": len(missing)}
