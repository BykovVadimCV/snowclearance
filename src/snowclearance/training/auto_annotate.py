"""Phase 2 4-Class Moscow-Code Auto-Annotator & Commercial-Safe Dataset Harvester.

Replaces the legacy 3-class heuristic in `RoofCheck_Stage2_AutoAnnotate_And_Train(1).ipynb`:
  - Supports 4-tier real labels (`0=bare`, `1=thin_frost_<5cm`, `2=borderline`, `3=heavy_snow_>=5cm`).
  - Supervises manager-rejected `hard_neg_cleared/` winter frost roofs as `class 2 (thin_frost)` on bright
    pixels and `class 1 (bare_roof)` on dark exposed metal — never forcing white frost into `class 1`!
  - Uses Sub-Mask Two-Flux Snow Optics (`rel_lum >= 0.76`, `grad <= 8.0`) on `tier_4 == 3` roofs so only
    high-confidence matte snow domes receive `class 3`, leaving thin transition fringes as `255 (ignore)`.
  - Uses our glyph-gated `detect_overlay_mask()` (preserving orange PPE and sunlit snow edges).
  - Enforces strict `dhash` deduplication against frozen holdouts and commercial-safe COCO license filtering.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..diagnostics.check_licenses import is_commercial_safe_coco_license
from ..preprocessing.overlays import detect_overlay_mask
from .config import IGNORE_INDEX

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_jsonl(path: Path | None) -> list[dict]:
    if not path or not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_clean_rgb(path_or_bytes: Path | str | bytes, max_long_edge: int = 1280) -> Image.Image:
    im = (
        Image.open(io.BytesIO(path_or_bytes))
        if isinstance(path_or_bytes, (bytes, bytearray))
        else Image.open(path_or_bytes)
    )
    im = ImageOps.exif_transpose(im)
    if im.mode != "RGB":
        im = im.convert("RGB")
    w, h = im.size
    if max_long_edge and max(w, h) > max_long_edge:
        s = max_long_edge / max(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
    return im


def compute_dhash(im: Image.Image, hash_size: int = 8) -> str:
    gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    val = 0
    for bit in (arr[:, 1:] > arr[:, :-1]).ravel():
        val = (val << 1) | int(bit)
    return f"{val:016x}"


def is_near_holdout(dhash_hex: str, forbidden_hashes: list[int], max_hamming: int = 10) -> bool:
    if not dhash_hex or not forbidden_hashes:
        return False
    h = int(dhash_hex, 16)
    return any((h ^ vh).bit_count() <= max_hamming for vh in forbidden_hashes)


def build_4class_moscow_pseudo_mask(
    rgb_np: np.ndarray,
    teacher_probs_3hw: np.ndarray,
    tier_4: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate 4-class Moscow-Code pseudo-mask `(0=bg, 1=bare, 2=thin_frost, 3=heavy_snow, 255=ignore)`.

    Args:
        rgb_np: RGB image `(H, W, 3)` uint8.
        teacher_probs_3hw: 3-class probabilities `(3, H, W)` from commercially clean `v6_stage2_6` teacher.
        tier_4: 0 (bare roof), 1 (legal <5cm frost / ribs visible), 2 (borderline), or 3 (heavy >=5cm snow).
    """
    h, w = rgb_np.shape[:2]
    ov_mask, _, _ = detect_overlay_mask(rgb_np)
    valid = ~ov_mask

    p_bg, p_clean, p_snow = teacher_probs_3hw[0], teacher_probs_3hw[1], teacher_probs_3hw[2]
    p_roof = p_clean + p_snow
    cond_snow = p_snow / np.maximum(p_roof, 1e-5)

    mask = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    mask[valid & (p_bg >= 0.85)] = 0

    roof_mask = valid & (p_roof >= 0.55)
    roof_frac = float(roof_mask.sum()) / max(int(valid.sum()), 1)

    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    scene_p95 = float(np.percentile(gray[valid] if valid.any() else gray, 95))
    rel_lum = gray / max(scene_p95, 1.0)
    gmag = np.hypot(
        cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16.0,
        cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 16.0,
    )
    hsv = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2HSV)

    if tier_4 == 0:
        # Verified bare roof -> all confident roof pixels are class 1 (bare_roof)
        mask[valid & (p_roof >= 0.62)] = 1
    elif tier_4 == 1 and roof_mask.any():
        # Verified legal <5cm frost / ribs-visible cleared roof (e.g. hard_neg_cleared, 794/795/797):
        # Bright frosty areas -> class 2 (thin_frost); exposed dark metal -> class 1 (bare_roof)
        frost_px = roof_mask & ((p_snow >= 0.45) | ((rel_lum >= 0.68) & (hsv[..., 1] <= 50)))
        dark_metal = roof_mask & (~frost_px) & (rel_lum < 0.66)
        mask[dark_metal] = 1
        mask[frost_px] = 2
    elif tier_4 == 3 and roof_mask.any():
        # Verified >=5cm heavy snow violation:
        # High-confidence matte snow domes -> class 3; exposed dark metal -> class 1; thin fringes stay 255
        matte_dome = (rel_lum >= 0.74) & (gmag <= 8.5) & (hsv[..., 1] <= 48)
        strong_heavy = roof_mask & (p_snow >= 0.62) & (cond_snow >= 0.58) & (matte_dome | (p_snow >= 0.82))
        hazy_rescue = roof_mask & (p_bg <= 0.30) & matte_dome & (cond_snow >= 0.22)
        heavy_u8 = (
            cv2.morphologyEx(
                (strong_heavy | hazy_rescue).astype(np.uint8),
                cv2.MORPH_OPEN,
                np.ones((5, 5), np.uint8),
            )
            > 0
        )
        dark_bare = roof_mask & (p_clean >= 0.78) & (rel_lum <= 0.60) & (~heavy_u8)
        mask[dark_bare] = 1
        mask[heavy_u8] = 3

    mask[ov_mask] = IGNORE_INDEX
    stats = {
        "roof_frac": round(roof_frac, 4),
        "bg_frac": round(float((mask == 0).mean()), 4),
        "bare_frac": round(float((mask == 1).mean()), 4),
        "frost_frac": round(float((mask == 2).mean()), 4),
        "heavy_frac": round(float((mask == 3).mean()), 4),
        "ignore_frac": round(float((mask == IGNORE_INDEX).mean()), 4),
    }
    return mask, roof_mask, stats


def discover_dropin_folders(
    hard_neg_frost_dir: Path | None,
    cvat_hand_masks_dir: Path | None,
    forbidden_hashes: list[int],
) -> tuple[list[dict], list[dict]]:
    """Auto-discover customer drop-in folders (`hard_neg_cleared/` as tier_4=1 & `cvat_hand_masks/` at 5x weight)."""
    frost_rows: list[dict] = []
    if hard_neg_frost_dir and hard_neg_frost_dir.is_dir():
        for p in sorted(hard_neg_frost_dir.rglob("*")):
            if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                continue
            dh = compute_dhash(load_clean_rgb(p, max_long_edge=512))
            if is_near_holdout(dh, forbidden_hashes):
                continue
            frost_rows.append({
                "id": f"hnf_{hashlib.md5(str(p).encode()).hexdigest()[:12]}",
                "image_path": str(p),
                "bucket": "elevated_oblique",
                "building_group_id": f"hnf_{p.stem}",
                "dhash": dh,
                "tier_4": 1,
                "source": "hard_neg_frost_dropin",
                "sample_weight": 4,
            })

    cvat_rows: list[dict] = []
    if cvat_hand_masks_dir and cvat_hand_masks_dir.is_dir():
        for mp in sorted(cvat_hand_masks_dir.glob("*.png")):
            img_p = next((mp.with_suffix(ext) for ext in (".jpg", ".jpeg", ".webp") if mp.with_suffix(ext).is_file()), None)
            if img_p is None:
                continue
            dh = compute_dhash(load_clean_rgb(img_p, max_long_edge=512))
            if is_near_holdout(dh, forbidden_hashes):
                continue
            cvat_rows.append({
                "id": f"cvat_{mp.stem}",
                "image_path": str(img_p),
                "mask_path": str(mp),
                "bucket": "elevated_oblique",
                "building_group_id": f"cvat_{mp.stem}",
                "dhash": dh,
                "tier_4": -1,
                "source": "cvat_hand_mask",
                "sample_weight": 5,
            })
    return frost_rows, cvat_rows


def filter_commercial_safe_coco_records(coco_images: list[dict]) -> list[dict]:
    """Strictly filter COCO image entries to commercial-safe Flickr licenses (`license in {4, 7, 8}`)."""
    return [im for im in coco_images if is_commercial_safe_coco_license(int(im.get("license", -1)))]
