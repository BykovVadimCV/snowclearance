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
    bucket: str = "elevated_oblique",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate 4-class Moscow-Code pseudo-mask `(0=bg, 1=bare, 2=thin_frost, 3=heavy_snow, 255=ignore)`.

    Args:
        rgb_np: RGB image `(H, W, 3)` uint8.
        teacher_probs_3hw: 3-class probabilities `(3, H, W)` from commercially clean `v6_stage2_6` teacher.
        tier_4: 0 (bare roof), 1 (legal <5cm frost / ribs visible), 2 (borderline), or 3 (heavy >=5cm snow).
        bucket: Viewpoint bucket (`on_roof`, `elevated_oblique`, `cctv_overlook`, etc.).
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
        # Verified >=5cm heavy snow violation: strictly require matte low-gradient dome optics
        # (removed `| (p_snow >= 0.82)` bypass so frosted seams & specular wet metal are NOT mislabeled class 3!)
        matte_dome = (rel_lum >= 0.75) & (gmag <= 8.2) & (hsv[..., 1] <= 46)
        strong_heavy = roof_mask & (p_snow >= 0.60) & (cond_snow >= 0.56) & matte_dome
        hazy_rescue = roof_mask & (p_bg <= 0.30) & matte_dome & (cond_snow >= 0.22)
        heavy_u8 = (
            cv2.morphologyEx(
                (strong_heavy | hazy_rescue).astype(np.uint8),
                cv2.MORPH_OPEN,
                np.ones((5, 5), np.uint8),
            )
            > 0
        )
        # Keep high-gradient ribbed snow fringes as legal class 2 rather than polluting class 3
        ribbed_frost = roof_mask & (~heavy_u8) & (p_snow >= 0.45) & (gmag >= 12.0)
        dark_bare = roof_mask & (p_clean >= 0.78) & (rel_lum <= 0.60) & (~heavy_u8) & (~ribbed_frost)
        mask[dark_bare] = 1
        mask[ribbed_frost] = 2
        mask[heavy_u8] = 3

        # On `on_roof` worker scenes, bridge across high-visibility PPE to rescue contiguous upper matte snowbanks
        if bucket == "on_roof":
            ppe = valid & (hsv[..., 0] <= 28) & (hsv[..., 1] >= 105) & (hsv[..., 2] >= 95)
            upper_bank = valid & (~roof_mask) & (~ppe) & (rel_lum >= 0.78) & (gmag <= 5.5) & (hsv[..., 1] <= 38)
            upper_bank[: int(0.22 * h), :] = False
            bridge_anchor = cv2.dilate((roof_mask | ppe).astype(np.uint8), np.ones((73, 73), np.uint8)) > 0
            n_b, lbls_b, stats_b, _ = cv2.connectedComponentsWithStats(upper_bank.astype(np.uint8))
            for bid in range(1, n_b):
                b_area = int(stats_b[bid, cv2.CC_STAT_AREA])
                if b_area < int(0.015 * h * w) or b_area > int(0.45 * h * w):
                    continue
                comp_b = lbls_b == bid
                if int((comp_b & bridge_anchor).sum()) >= 36:
                    mask[comp_b] = 3
            if int(ppe.sum()) >= 24:
                mask[ppe] = 0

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


def build_4class_multiteacher_mask(
    rgb_np: np.ndarray,
    roof_prob_hw: np.ndarray,
    snow_teacher_prob_hw: np.ndarray,
    tier_4: int,
    bucket: str = "elevated_oblique",
    seam_visible: bool = False,
    v82_probs_4c_hw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build 4-class CORN distillation targets from a fused roof verifier + high-recall binary snow teacher.

    Distills:
      - `class 0 (bg)` from `roof_prob <= 0.15` (incorporating Depth Anything V2 + ground-veto roof support),
      - `class 1 (bare_roof)` from confident roof pixels with low snow & low luminance (never forcing white
        `v8.2` frost pixels into class 1),
      - `class 2 (thin_frost)` from snowy or bright neutral roof pixels on verified `tier_4 == 1` or
        Nyquist-confirmed `seam_visible` roofs (plus confident `v8.2` frost on `tier_4 == 2`),
      - `class 3 (heavy_snow)` from confident `snow_teacher >= 0.52` pixels on verified `tier_4 == 3` roofs
        (preserving shadowed, drifted, overcast, and worker-occluded thick snowpacks while keeping
        high-gradient standing-seam ribs in class 2 / ignore).
    """
    h, w = rgb_np.shape[:2]
    ov_mask, _, _ = detect_overlay_mask(rgb_np)
    valid = ~ov_mask

    p_roof = np.clip(roof_prob_hw.astype(np.float32), 0.0, 1.0)
    p_snow = np.clip(snow_teacher_prob_hw.astype(np.float32), 0.0, 1.0)

    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    scene_p95 = float(np.percentile(gray[valid] if valid.any() else gray, 95))
    rel_lum = gray / max(scene_p95, 1.0)
    gmag = np.hypot(
        cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16.0,
        cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 16.0,
    )
    hsv = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2HSV)

    v82_bare = v82_probs_4c_hw[1] if v82_probs_4c_hw is not None else None
    v82_frost = v82_probs_4c_hw[2] if v82_probs_4c_hw is not None else None
    v82_heavy = v82_probs_4c_hw[3] if v82_probs_4c_hw is not None else None

    mask = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    mask[valid & (p_roof <= 0.15)] = 0
    if bucket != "on_roof":
        sky_band = np.zeros((h, w), dtype=bool)
        sky_band[: max(1, int(round(0.20 * h))), :] = True
        mask[valid & sky_band & (p_roof < 0.35) & (gmag <= 10.0)] = 0

    roof_mask = valid & (p_roof >= 0.55)
    roof_frac = float(roof_mask.sum()) / max(int(valid.sum()), 1)

    if tier_4 == 0 and roof_mask.any():
        bare_px = valid & (p_roof >= 0.62) & (p_snow <= 0.40)
        if v82_frost is not None and v82_heavy is not None:
            # Never overwrite strong v8.2 frost pixels with class 1 bare_roof on noisy bare anchors
            bare_px &= ~((v82_frost >= 0.55) & (v82_heavy <= 0.15))
        mask[bare_px] = 1
    elif (tier_4 == 1 or seam_visible) and roof_mask.any():
        # Recover full class-2 frost pixels (combining snow teacher, v8.2 frost, and bright neutral frost optics)
        frost_opt = (rel_lum >= 0.68) & (hsv[..., 1] <= 52)
        frost_px = roof_mask & ((p_snow >= 0.25) | frost_opt)
        if v82_frost is not None:
            frost_px |= roof_mask & (v82_frost >= 0.30)
        bare_px = roof_mask & (~frost_px) & (p_snow <= 0.20) & (rel_lum < 0.64)
        mask[bare_px] = 1
        mask[frost_px] = 2
    elif tier_4 == 2 and roof_mask.any():
        # Borderline / mixed roofs: preserve confident bare & frost pixels without poisoning class 3 heavy
        if v82_bare is not None and v82_frost is not None:
            mask[roof_mask & (v82_bare >= 0.65) & (p_snow <= 0.22)] = 1
            mask[roof_mask & (v82_frost >= 0.45) & (v82_heavy <= 0.20)] = 2
        else:
            mask[roof_mask & (p_snow <= 0.18) & (rel_lum < 0.62)] = 1
    elif tier_4 == 3 and roof_mask.any():
        heavy_px = roof_mask & (p_snow >= 0.52)
        # Keep crisp high-gradient standing-seam ribs in class 2 frost rather than polluting class 3 heavy
        ribbed_frost = roof_mask & (p_snow >= 0.35) & (p_snow < 0.72) & (gmag >= 13.0)
        heavy_px &= ~ribbed_frost
        bare_px = roof_mask & (p_snow <= 0.20) & (~ribbed_frost)
        heavy_u8 = (
            cv2.morphologyEx(
                heavy_px.astype(np.uint8),
                cv2.MORPH_OPEN,
                np.ones((3, 3), np.uint8),
            )
            > 0
        )
        mask[bare_px] = 1
        mask[ribbed_frost] = 2
        mask[heavy_u8] = 3
        if bucket == "on_roof":
            ppe = valid & (hsv[..., 0] <= 28) & (hsv[..., 1] >= 105) & (hsv[..., 2] >= 95)
            if int(ppe.sum()) >= 24:
                mask[ppe] = 0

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


_SKIP_DIR_NAMES = {".ipynb_checkpoints", "__pycache__", "__MACOSX", ".git"}


def infer_bucket_from_subpath(rel_path: Path) -> str:
    """Infer default viewpoint bucket hint from Drive `/dataset/<subfolder>/...` path names."""
    low = "/".join(rel_path.parts[:-1]).lower()
    if any(k in low for k in ("ецхд", "echd", "cctv", "камер")):
        return "cctv_overlook"
    if any(k in low for k in ("кровл", "on_roof", "на кровле", "с кровли")):
        return "on_roof"
    if any(k in low for k in ("снизу", "фасад", "bottom")):
        return "bottom_up_deferred"
    if any(k in low for k in ("высотн", "elevated", "oblique", "сосед")):
        return "elevated_oblique"
    return "elevated_oblique"


def _fast_file_dhash(path: Path, hash_size: int = 8) -> str:
    """Compute 64-bit dHash without full-resolution RGB decode or LANCZOS resize."""
    with Image.open(path) as im:
        try:
            im.draft("L", (64, 64))
        except Exception:
            pass
        im = ImageOps.exif_transpose(im)
        gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.int16)
    val = 0
    for bit in (arr[:, 1:] > arr[:, :-1]).ravel():
        val = (val << 1) | int(bit)
    return f"{val:016x}"


def _fast_scandir_images(root: Path) -> list[Path]:
    """Fast recursive image walk using os.scandir (avoids per-file stat RPCs on Drive FUSE)."""
    import os

    found: list[Path] = []
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    name = entry.name
                    if entry.is_dir(follow_symlinks=False):
                        if not name.startswith(".") and name not in _SKIP_DIR_NAMES:
                            stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        ext = os.path.splitext(name)[1].lower()
                        if ext in IMAGE_EXTS:
                            found.append(Path(entry.path))
        except OSError:
            continue
    found.sort()
    return found


def discover_baseline_dataset_images(
    dataset_dir: Path,
    forbidden_hashes: list[int],
    max_images: int | None = None,
    dedup_hamming: int = 4,
    num_workers: int = 16,
    cache_jsonl: Path | None = None,
    show_progress: bool = True,
) -> list[dict]:
    """Recursively harvest baseline images from Drive root `dataset/` and all its subfolders.

    - Uses `os.scandir` + `ThreadPoolExecutor` + fast draft dHash (10-30x faster on Google Drive FUSE).
    - Supports resumable `cache_jsonl` so re-runs load in <2s without re-reading 5,000+ images from Drive.
    - Excludes any image within `max_hamming=10` of frozen holdouts (`forbidden_hashes`).
    - Deduplicates near-identical copies across subfolders (e.g. `.jpg` + `.webp` duplicates).
    """
    from concurrent.futures import ThreadPoolExecutor

    if not dataset_dir or not dataset_dir.is_dir():
        return []

    # Load previously cached path -> dhash entries so Colab restarts are instant
    cached_by_rel: dict[str, str] = {}
    if cache_jsonl and cache_jsonl.is_file():
        for rec in load_jsonl(cache_jsonl):
            if rec.get("rel_path") and rec.get("dhash"):
                cached_by_rel[str(rec["rel_path"])] = str(rec["dhash"])

    all_paths = _fast_scandir_images(dataset_dir)
    if not all_paths:
        return []

    rel_paths = [str(p.relative_to(dataset_dir)) for p in all_paths]
    to_hash = [(p, rp) for p, rp in zip(all_paths, rel_paths) if rp not in cached_by_rel]

    if to_hash:
        try:
            from tqdm.auto import tqdm
        except Exception:
            tqdm = None  # type: ignore[assignment]

        def _worker(item: tuple[Path, str]) -> tuple[str, str | None]:
            p, rp = item
            try:
                return rp, _fast_file_dhash(p)
            except Exception:
                return rp, None

        cache_fh = None
        if cache_jsonl is not None:
            cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
            cache_fh = cache_jsonl.open("a", encoding="utf-8")

        try:
            with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
                it = pool.map(_worker, to_hash, chunksize=8)
                if show_progress and tqdm is not None:
                    it = tqdm(it, total=len(to_hash), desc="Hashing Drive dataset/", unit="img")
                written = 0
                for rp, dh in it:
                    if dh is not None:
                        cached_by_rel[rp] = dh
                        if cache_fh is not None:
                            cache_fh.write(json.dumps({"rel_path": rp, "dhash": dh}, ensure_ascii=False) + "\n")
                            written += 1
                            if written % 100 == 0:
                                cache_fh.flush()
        finally:
            if cache_fh is not None:
                cache_fh.flush()
                cache_fh.close()

    rows: list[dict] = []
    seen_exact: set[int] = set()
    seen_hashes: list[int] = []
    for p, rp in zip(all_paths, rel_paths):
        dh = cached_by_rel.get(rp)
        if not dh:
            continue
        if is_near_holdout(dh, forbidden_hashes, max_hamming=10):
            continue
        h_int = int(dh, 16)
        if h_int in seen_exact:
            continue
        if dedup_hamming > 0 and any((h_int ^ sh).bit_count() <= dedup_hamming for sh in seen_hashes):
            continue
        seen_exact.add(h_int)
        seen_hashes.append(h_int)

        rel = Path(rp)
        subfolder = rel.parts[0] if len(rel.parts) > 1 else "root"
        bucket_hint = infer_bucket_from_subpath(rel)
        stem_prefix = p.stem.split("_")[0][:12] if "_" in p.stem else p.stem[:12]
        rows.append({
            "id": f"ds_{hashlib.md5(rp.encode('utf-8')).hexdigest()[:12]}",
            "image_path": str(p),
            "rel_path": rp,
            "subfolder": subfolder,
            "bucket": bucket_hint,
            "building_group_id": f"{subfolder}_{stem_prefix}",
            "dhash": dh,
            "tier_4": -1,  # Unlabeled -> inferred by teacher + snow optics during auto-annotation
            "source": f"drive_dataset/{subfolder}",
            "sample_weight": 1,
        })
        if max_images is not None and len(rows) >= max_images:
            break
    return rows


def infer_tier4_from_teacher(rgb_np: np.ndarray, teacher_probs_3hw: np.ndarray) -> int:
    """Infer 4-tier Moscow-Code snow grade (`0=bare, 1=thin_frost, 2=borderline, 3=heavy_snow`) for unlabeled frames."""
    ov_mask, _, _ = detect_overlay_mask(rgb_np)
    valid = ~ov_mask
    p_bg, p_clean, p_snow = teacher_probs_3hw[0], teacher_probs_3hw[1], teacher_probs_3hw[2]
    p_roof = p_clean + p_snow
    roof_mask = valid & (p_roof >= 0.55) & (p_bg <= 0.35)
    roof_px = int(roof_mask.sum())
    if roof_px < 120:
        return 2  # Insufficient roof -> keep neutral / ignore roof interior

    snow_mask = roof_mask & (p_snow >= 0.55)
    snow_frac = float(snow_mask.sum()) / float(roof_px)
    if snow_frac < 0.06:
        return 0  # Bare roof

    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    scene_p95 = float(np.percentile(gray[valid] if valid.any() else gray, 95))
    rel_lum = gray / max(scene_p95, 1.0)
    gmag = np.hypot(
        cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16.0,
        cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 16.0,
    )
    hsv = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2HSV)
    matte_dome = snow_mask & (rel_lum >= 0.74) & (gmag <= 8.5) & (hsv[..., 1] <= 48)
    dome_in_snow = float(matte_dome.sum()) / float(max(int(snow_mask.sum()), 1))
    grad_med = float(np.median(gmag[snow_mask]))
    dark_or_edge_break = float(((rel_lum[snow_mask] < 0.72) | (gmag[snow_mask] > 10.5)).mean())

    # Reject close-up ribbed frost / specular glare roofs from being auto-labeled as heavy snow
    if dark_or_edge_break >= 0.58 and grad_med >= 12.0:
        return 1
    if snow_frac >= 0.22 and dome_in_snow >= 0.34 and dark_or_edge_break < 0.58:
        return 3  # Heavy >=5cm matte snowpack
    if dome_in_snow < 0.22 and grad_med >= 12.0:
        return 1  # Thin <5cm translucent frost / visible metal texture
    return 2      # Borderline -> keep ambiguous roof pixels as IGNORE_INDEX


def _build_v6_pytorch_teacher(ckpt_path: Path, device: str):
    """Load commercially clean Stage 2.6 PyTorch teacher (`dinov2_fpn_stage2_6_best_weights.pt`) on GPU."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    class _ConvBNAct(nn.Module):
        def __init__(self, c_in: int, c_out: int, k: int = 3, p: int = 1):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(c_in, c_out, k, padding=p, bias=False),
                nn.BatchNorm2d(c_out),
                nn.GELU(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)

    class _V6TeacherFPN3Class(nn.Module):
        def __init__(self, backbone_id: str = "facebook/dinov2-small", fpn_dim: int = 128):
            super().__init__()
            self.backbone = AutoModel.from_pretrained(backbone_id)
            self.patch_size = int(self.backbone.config.patch_size)
            self.embed_dim = int(self.backbone.config.hidden_size)
            self.tap_layers = (3, 6, 9, 12)
            self.laterals = nn.ModuleList([_ConvBNAct(self.embed_dim, fpn_dim, k=1, p=0) for _ in self.tap_layers])
            self.fuse = nn.Sequential(
                _ConvBNAct(fpn_dim * len(self.tap_layers), fpn_dim, k=3, p=1),
                nn.Dropout2d(0.1),
                _ConvBNAct(fpn_dim, fpn_dim // 2, k=3, p=1),
                nn.Conv2d(fpn_dim // 2, 3, kernel_size=1),
            )
            self.gate_head = nn.Sequential(
                nn.LayerNorm(self.embed_dim * 2),
                nn.Linear(self.embed_dim * 2, 128),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(128, 5),
            )

        def forward(self, pixel_values: torch.Tensor):
            b, _, h, w = pixel_values.shape
            gh, gw = h // self.patch_size, w // self.patch_size
            out = self.backbone(pixel_values=pixel_values, output_hidden_states=True, return_dict=True)
            hs = out.hidden_states
            last = hs[-1]
            cls_tok = last[:, 0, :]
            gate_logits = self.gate_head(torch.cat([cls_tok, last[:, 1:, :].mean(dim=1)], dim=-1))
            feats = [
                lat(hs[idx][:, 1:, :].transpose(1, 2).reshape(b, self.embed_dim, gh, gw))
                for idx, lat in zip(self.tap_layers, self.laterals)
            ]
            merged = F.interpolate(torch.cat(feats, dim=1), size=(h // 4, w // 4), mode="bilinear", align_corners=False)
            seg_logits = F.interpolate(self.fuse(merged), size=(h, w), mode="bilinear", align_corners=False)
            return seg_logits, gate_logits

    from .models_dpt_corn import remap_dinov2_state_dict

    model = _V6TeacherFPN3Class().to(device).eval()
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = st["model"] if isinstance(st, dict) and "model" in st else st
    sd = remap_dinov2_state_dict(sd, model.state_dict().keys())
    model.load_state_dict(sd, strict=True)
    return model


def auto_annotate_baseline_dataset(
    baseline_rows: list[dict],
    teacher_ov_xml: Path | None,
    out_dir: Path,
    teacher_ckpt: Path | None = None,
    teacher_input_size: int = 518,
    mask_max_long_edge: int = 518,
    batch_size: int = 16,
    threads: int = 4,
    show_progress: bool = True,
) -> Path:
    """Resumably auto-annotate baseline Drive `/dataset/` rows into 4-class PNG masks + JSONL manifest.

    - Uses **batched CUDA FP16 PyTorch** (`dinov2_fpn_stage2_6_best_weights.pt`) when a GPU is available
      (~100-300x faster than CPU OpenVINO on Colab: ~3-6 min for 5,000 images).
    - Processes strictly in bounded chunks of `batch_size` (never queues all 5,000 images in RAM -> zero OOM).
    - Falls back to OpenVINO CPU if no CUDA GPU or PyTorch checkpoint is present.
    """
    import gc
    import os
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from ..inference.engine import BUCKETS, MEAN, STD, parse_ov_outputs, softmax

    out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = out_dir / "masks_4c"
    masks_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "auto_annotated_real_4c.jsonl"

    done_ids = {r["id"] for r in load_jsonl(manifest_path) if r.get("id")}
    pending = [r for r in baseline_rows if r["id"] not in done_ids]
    if not pending:
        return manifest_path

    use_gpu_pt = bool(teacher_ckpt and Path(teacher_ckpt).is_file() and torch.cuda.is_available())
    pt_model = None
    ov_req = None
    if use_gpu_pt:
        pt_model = _build_v6_pytorch_teacher(Path(teacher_ckpt), device="cuda")
        desc = f"4-class auto-annotating (GPU FP16 bs={batch_size})"
    else:
        import openvino as ov

        if not teacher_ov_xml or not Path(teacher_ov_xml).is_file():
            raise FileNotFoundError(f"Neither CUDA teacher_ckpt nor teacher_ov_xml is available: {teacher_ov_xml}")
        eff_threads = max(threads, os.cpu_count() or threads)
        core = ov.Core()
        ov_model = core.read_model(str(teacher_ov_xml))
        ov_model.reshape({ov_model.inputs[0]: [1, 3, teacher_input_size, teacher_input_size]})
        compiled = core.compile_model(
            ov_model, "CPU", {"INFERENCE_NUM_THREADS": eff_threads, "PERFORMANCE_HINT": "LATENCY"}
        )
        ov_req = compiled.create_infer_request()
        batch_size = min(batch_size, 4)
        desc = "4-class auto-annotating (CPU OpenVINO)"

    def _load_one(row: dict):
        img_path = Path(row["image_path"])
        if not img_path.is_file():
            return row, None, None
        try:
            im = load_clean_rgb(img_path, max_long_edge=mask_max_long_edge)
            rgb = np.asarray(im)
            arr = (
                np.asarray(im.resize((teacher_input_size, teacher_input_size), Image.Resampling.BILINEAR), dtype=np.float32)
                / 255.0
            )
            inp = np.transpose((arr - MEAN) / STD, (2, 0, 1))
            return row, rgb, inp
        except Exception:
            return row, None, None

    pbar = None
    if show_progress:
        try:
            from tqdm.auto import tqdm
            pbar = tqdm(total=len(pending), desc=desc, unit="img")
        except Exception:
            pbar = None

    with ThreadPoolExecutor(max_workers=8) as pool, manifest_path.open("a", encoding="utf-8") as mf:
        for b_idx, start in enumerate(range(0, len(pending), batch_size), start=1):
            chunk = pending[start : start + batch_size]
            loaded = [x for x in pool.map(_load_one, chunk) if x[1] is not None]
            if not loaded:
                if pbar is not None:
                    pbar.update(len(chunk))
                continue

            if use_gpu_pt and pt_model is not None:
                batch_in = torch.from_numpy(np.stack([x[2] for x in loaded], axis=0)).to("cuda", non_blocking=True)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                    seg_b, gate_b = pt_model(batch_in)
                    probs_b = torch.softmax(seg_b.float(), dim=1).cpu().numpy()
                    gprobs_b = torch.softmax(gate_b.float(), dim=-1).cpu().numpy()
                del batch_in, seg_b, gate_b
            else:
                probs_list, gprobs_list = [], []
                for _, _, inp in loaded:
                    outs = [
                        np.asarray(v).copy()
                        for v in ov_req.infer({0: inp[None, ...]}, share_inputs=False, share_outputs=False).values()
                    ]
                    seg, gate, *_ = parse_ov_outputs(outs)
                    probs_list.append(softmax(seg, axis=0).astype(np.float32))
                    gprobs_list.append(softmax(gate, axis=-1).astype(np.float32))
                probs_b = np.stack(probs_list, axis=0)
                gprobs_b = np.stack(gprobs_list, axis=0)

            for i, (row, rgb, _) in enumerate(loaded):
                h, w = rgb.shape[:2]
                probs_s = probs_b[i]
                probs = np.stack([cv2.resize(probs_s[c], (w, h), interpolation=cv2.INTER_LINEAR) for c in range(3)], axis=0)
                g_probs = gprobs_b[i]
                vp_pred = BUCKETS[int(np.argmax(g_probs))]

                tier_4 = int(row.get("tier_4", -1))
                if tier_4 < 0:
                    tier_4 = infer_tier4_from_teacher(rgb, probs)

                mask_4c, _, stats = build_4class_moscow_pseudo_mask(
                    rgb, probs, tier_4=tier_4, bucket=vp_pred
                )
                mask_path = masks_dir / f"{row['id']}.png"
                Image.fromarray(mask_4c, mode="L").save(mask_path)

                out_rec = {
                    **row,
                    "bucket": vp_pred if float(g_probs.max()) >= 0.60 else row.get("bucket", vp_pred),
                    "tier_4": tier_4,
                    "mask_path": str(mask_path),
                    "annotation_stats": stats,
                }
                mf.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

            mf.flush()
            del loaded, probs_b, gprobs_b
            if b_idx % 10 == 0:
                gc.collect()
            if pbar is not None:
                pbar.update(len(chunk))

    if pbar is not None:
        pbar.close()
    if pt_model is not None:
        del pt_model
        torch.cuda.empty_cache()
    return manifest_path

