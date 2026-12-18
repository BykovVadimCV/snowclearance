"""Typed configuration for Phase 2 4-class CORN dataset synthesis, fine-tuning, and OpenVINO export."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SEG_CLASS_NAMES_4 = (
    "non_roof_background",      # 0: streets, sidewalks, trees, facades, sky, ground snow
    "bare_roof",                # 1: dry/wet clean metal or membrane roof
    "thin_frost_ribs_visible",  # 2: legal <5cm translucent frost / residue with visible standing seams (ЖНМ-2005/04)
    "heavy_snow_violation",     # 3: >=5cm opaque snowpack or dangerous eave snowbank
)

GATE_BUCKETS = (
    "on_roof",
    "cctv_overlook",
    "elevated_oblique",
    "bottom_up_deferred",
    "junk_ood",
)
BUCKET_TO_ID = {name: idx for idx, name in enumerate(GATE_BUCKETS)}

IGNORE_INDEX = 255


@dataclass
class Phase2TrainConfig:
    run_tag: str = "v8_phase2_corn392"
    backbone_id: str = "facebook/dinov2-small"
    input_size: int = 392                # 28x28 patches -> 2.05x faster backbone, 3.05x faster attention vs 518
    num_seg_classes: int = 4             # 4-class CORN ordinal segmentation
    num_gate_classes: int = 5
    fpn_dim: int = 96
    rgb_skip_dim: int = 32
    unfreeze_last_n_blocks: int = 2

    # Controlled 3-way ablation mode (mandatory before scaling synthetic volume)
    #   - "real_only":       real labeled/pseudo frames + hard-neg winter OOD only (no augs/synth)
    #   - "real_plus_augs":  real frames + standard photometric/geometric augs + winter CCTV haze
    #   - "real_plus_synth": full Phase 2 mix (real + Roof-on-Winter Copy-Paste + physical <5cm frost / >=5cm snow)
    ablation_mode: Literal["real_only", "real_plus_augs", "real_plus_synth"] = "real_plus_synth"

    # Synthesis probabilities (active when ablation_mode == "real_plus_synth")
    p_copy_paste_winter_bg: float = 0.35   # Pastes roof onto snowy street/tree background (class 0) -> kills 00007 bleed
    p_synth_thin_frost_c2: float = 0.35    # Synthesizes <3.5cm visible-seam frost (class 2) on bare roofs
    p_synth_heavy_snow_c3: float = 0.30    # Synthesizes >=5cm matte snow dome / eave drift (class 3) on bare roofs
    p_synth_wet_glare_or_workers: float = 0.22  # Wet sky-glare metal (class 1) & worker-occluded snowbanks (class 3)
    p_winter_cctv_haze: float = 0.45       # Hostmatch-style low-contrast winter CCTV haze & blur

    # Optimization & loss weights
    seed: int = 42
    batch_size: int = 12
    num_workers: int = 2
    epochs: int = 8
    lr_head: float = 1.2e-4
    lr_backbone: float = 1.0e-5
    weight_decay: float = 1e-2
    eave_loss_boost: float = 2.5           # Extra pixel weight along outer/lower roof eave rim
    dice_boundary_weight: float = 0.45
    eave_aux_weight: float = 0.15
    mil_loss_weight: float = 0.30
    bg_anchor_weight: float = 0.20
    gate_loss_weight: float = 0.20
    roof_type_loss_weight: float = 0.10

    # Calibration & OpenVINO export
    beta_cal_c: float = 0.50
    int8_calib_samples: int = 256
    cpu_threads: int = 4

    # Optional paths (resolved at runtime in Colab or local CLI)
    baseline_dataset_dir: Path | None = None
    warm_start_ckpt: Path | None = None
    output_dir: Path = Path("out/phase2")
