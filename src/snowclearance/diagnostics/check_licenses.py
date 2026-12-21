"""Commercial license compliance guard for training & inference pipelines."""
from __future__ import annotations

from pathlib import Path

BANNED_PATTERNS: tuple[tuple[str, str], ...] = (
    ("moge-2", "MoGe-2 pretrained weights were updated by Microsoft to CC BY-NC-SA 4.0 (non-commercial)."),
    ("moge_2", "MoGe-2 pretrained weights are CC BY-NC-SA 4.0 (non-commercial)."),
    ("ultralytics", "Ultralytics YOLO is AGPL-3.0 (commercial copyleft ban)."),
    ("segformer", "SegFormer weights/code carry NVIDIA non-commercial license restrictions."),
    ("dinov3", "DINOv3 carries custom research/commercial restrictions banned by project rules."),
    ("dsine", "DSINE carries Imperial College non-commercial restriction."),
    ("superpoint", "SuperPoint carries Magic Leap non-commercial restriction."),
    ("trufor", "TruFor/Noiseprint carries non-profit-only restriction."),
    ("depth-anything-v2-base", "DA-V2 Base/Large weights are CC BY-NC 4.0 (only DA-V2-Small is Apache-2.0)."),
    ("depth-anything-v2-large", "DA-V2 Base/Large weights are CC BY-NC 4.0 (only DA-V2-Small is Apache-2.0)."),
    ("_obj365", "Objects365-pretrained checkpoints carry non-commercial dataset restrictions; use pure COCO weights."),
    ("_obj2coco", "Objects365-pretrained checkpoints carry non-commercial dataset restrictions; use pure COCO weights."),
    ("albumentationsx", "AlbumentationsX is AGPL-3.0; use torchvision.transforms.v2 (BSD) or OpenCV (Apache-2.0)."),
    ("blenderproc", "BlenderProc is GPL-3.0; invoke standalone headless blender -b -P script.py instead."),
    ("qwen2.5-vl-3b", "Qwen2.5-VL-3B carries non-commercial Qwen Research license; use Apache-2.0 Qwen3-VL-8B or Qwen2.5-VL-7B."),
    ("paligemma", "PaliGemma carries custom Gemma Terms of Use outside Apache/MIT/BSD."),
    ("unidepth", "UniDepth weights are CC BY-NC 4.0 (non-commercial)."),
    ("metric3d", "Metric3D v2 weights lack an explicit commercial license."),
    ("rf-detr-atto", "RF-DETR Atto/Femto/Pico/XL/2XL detection weights carry PML 1.0 (use Apache-2.0 N/S/M/L or Seg)."),
    ("rf-detr-femto", "RF-DETR Atto/Femto/Pico/XL/2XL detection weights carry PML 1.0 (use Apache-2.0 N/S/M/L or Seg)."),
    ("rf-detr-pico", "RF-DETR Atto/Femto/Pico/XL/2XL detection weights carry PML 1.0 (use Apache-2.0 N/S/M/L or Seg)."),
)

APPROVED_COCO_IMAGE_LICENSES: frozenset[int] = frozenset({4, 7, 8})  # CC BY 2.0, No known restrictions, US Gov


def scan_source_tree(root: Path) -> list[str]:
    """Scan Python/JSON/TOML/Dockerfile files under `root` for banned non-commercial references."""
    violations: list[str] = []
    exts = {".py", ".toml", ".txt", ".yml", ".yaml"}
    this_file = Path(__file__).resolve()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.resolve() == this_file:
            continue
        if any(part.startswith(".") or part in ("venv", ".venv", "__pycache__", "tests") for part in p.parts):
            continue
        if p.suffix.lower() not in exts and p.name != "Dockerfile":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore").lower()
        for pat, reason in BANNED_PATTERNS:
            if pat in text:
                violations.append(f"{p.relative_to(root)}: matched '{pat}' -> {reason}")
    return violations


def is_commercial_safe_coco_license(license_id: int) -> bool:
    """Verify per-image Flickr license ID when sampling COCO/COCO-Stuff images."""
    return int(license_id) in APPROVED_COCO_IMAGE_LICENSES
