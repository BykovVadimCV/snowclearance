"""Unified Commercial-Safe Apache-2.0 VLM Triage (Snow Coverage + Icicle Phase A) & Audit Pack Builder.

Supports both:
  1) Unified single-pass VLM triage across ~5,000 unlabeled Moscow winter photos using Apache-2.0
     `Qwen/Qwen3-VL-8B-Instruct` (or `Qwen/Qwen2.5-VL-7B-Instruct` fallback) to grade:
       - Pillar 1 (Moscow Code ЖНМ-2005/04 Clause 5.2): Independent rooftop snow coverage,
         4-tier snow severity (`0=bare`, `1=legal_<5cm_thin_frost_seams_visible`,
         `2=partial_borderline_snow`, `3=heavy_>=5cm_snow_or_eave_bank`), snow coverage %,
         eave snow overhangs, and street/ground-only snow OOD traps.
       - Pillar 2 (ЖНМ-2005/04 & ППМ № 1018 Clause 10.13): Image-level icicle, cornice-ice,
         and frozen-drainpipe hazard scores + winter facade hard-negative types (strictly
         image-level triage — NEVER unverified bounding-box pseudo-labels).
  2) Leakage-free building-disjoint CVAT pack builder (`cvat_blind_test_300.zip` locked first,
     then `cvat_train_pack_650.zip` with 7-class polygon/anchor schema) AND independent
     snow-coverage manifest + cross-audit disagreement packs against `auto_annotated_real_4c.jsonl`.
"""
from __future__ import annotations

import csv
import gc
import json
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from .auto_annotate import load_jsonl

APPROVED_VLM_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
)

CVAT_LABEL_SCHEMA: list[dict] = [
    {"name": "hanging_icicle", "color": "#00b4ff", "type": "polygon", "attributes": []},
    {"name": "cornice_ice_curtain", "color": "#0055ff", "type": "polygon", "attributes": []},
    {"name": "frozen_drainpipe", "color": "#8000ff", "type": "polygon", "attributes": []},
    {"name": "eave_cornice_band", "color": "#ffaa00", "type": "rectangle", "attributes": []},
    {"name": "target_facade", "color": "#00cc66", "type": "rectangle", "attributes": []},
    {"name": "drainpipe", "color": "#ff3399", "type": "rectangle", "attributes": []},
    {"name": "window", "color": "#ffff00", "type": "rectangle", "attributes": []},
]

HARD_NEG_TYPES: tuple[str, ...] = (
    "none",
    "clean_gutter",
    "bare_drainpipe",
    "clean_snow_cornice",
    "window_mullions",
    "bright_corner",
)

VIEWPOINT_TYPES: tuple[str, ...] = (
    "on_roof",
    "elevated_oblique",
    "street_upward",
    "cctv_far",
    "close_up",
    "junk_ood",
)

SNOW_TIER_NAMES: dict[int, str] = {
    0: "bare_roof",
    1: "thin_frost_legal_lt5cm",
    2: "partial_or_borderline_snow",
    3: "heavy_snow_violation_ge5cm",
}

TRIAGE_SYSTEM_PROMPT = (
    "You are an expert Moscow municipal building safety inspector (ЖНМ-2005/04, ППМ № 892-ПП, ППМ № 1018). "
    "Independently inspect the photograph of the primary target building for BOTH: "
    "(1) rooftop/eave snow accumulation (distinguishing bare metal/membrane roofs and legal <5 cm thin protective "
    "frost where standing-seam ribs and roof panels remain visible from partial snow slabs and heavy >=5 cm snowpacks, "
    "while never confusing ground/street/courtyard-only snow with roof snow), and "
    "(2) hanging icicles, cornice ice curtains/overhangs, and frozen external drainpipes. "
    "Output ONLY a single valid JSON object with no markdown."
)

UNIFIED_TRIAGE_USER_PROMPT = (
    "Inspect the primary target building in this photograph and return ONLY this JSON object:\n"
    "{\n"
    '  "roof_visible": true or false,\n'
    '  "is_snow_covered": true or false,\n'
    '  "snow_tier_4": integer 0 (bare/dry/wet roof, no snow), 1 (cleared roof with <5cm thin frost/streaks and standing-seam ribs or metal clearly visible), 2 (partial/patchy unshoveled snow bands), or 3 (heavy >=5cm snowpack or dangerous eave snowbank),\n'
    '  "snow_score": float 0.0 to 1.0 (rooftop snow clearance violation likelihood),\n'
    '  "snow_coverage_pct": number 0 to 100 (% of visible target roof covered by snow),\n'
    '  "has_eave_snow_overhang": true or false,\n'
    '  "ground_only_snow_trap": true or false (true if snow appears ONLY on street/ground/trees/cars and NOT on an inspectable target roof),\n'
    '  "has_icicles": true or false,\n'
    '  "icicle_score": float 0.0 to 1.0,\n'
    '  "has_cornice_ice": true or false,\n'
    '  "cornice_ice_score": float 0.0 to 1.0,\n'
    '  "has_frozen_pipe": true or false,\n'
    '  "frozen_pipe_score": float 0.0 to 1.0,\n'
    '  "hard_negative_type": one of ["none", "clean_gutter", "bare_drainpipe", "clean_snow_cornice", "window_mullions", "bright_corner"],\n'
    '  "viewpoint": one of ["on_roof", "elevated_oblique", "street_upward", "cctv_far", "close_up", "junk_ood"],\n'
    '  "confidence": float 0.0 to 1.0,\n'
    '  "brief_note": short <=15 word factual summary of roof snow and eave ice\n'
    "}"
)

# Alias retained for backward compatibility with Phase-A-only callers
TRIAGE_USER_PROMPT = UNIFIED_TRIAGE_USER_PROMPT


def _clamp(val, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(val)))
    except (TypeError, ValueError):
        return default


def _clamp01(val, default: float = 0.0) -> float:
    return _clamp(val, 0.0, 1.0, default)


def _to_bool(val, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in {"true", "yes", "1"}:
            return True
        if s in {"false", "no", "0", ""}:
            return False
    return default


def _extract_json_dict(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    if "<think>" in text:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {}
    candidate = m.group(0)
    try:
        out = json.loads(candidate)
        return out if isinstance(out, dict) else {}
    except Exception:
        # Tolerate trailing comma before closing brace
        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            out = json.loads(cleaned)
            return out if isinstance(out, dict) else {}
        except Exception:
            return {}


def parse_vlm_triage_response(raw_text: str) -> dict:
    """Parse structured unified Snow + Icicle JSON triage response with safe fallbacks."""
    parsed = _extract_json_dict(raw_text)

    vp = str(parsed.get("viewpoint", "elevated_oblique")).strip().lower()
    if vp not in VIEWPOINT_TYPES:
        vp = "elevated_oblique"

    hn = str(parsed.get("hard_negative_type", "none")).strip().lower()
    if hn not in HARD_NEG_TYPES:
        hn = "none"

    # --- Pillar 2: Icicle / Cornice-Ice / Frozen Drainpipe ---
    has_icicles = _to_bool(parsed.get("has_icicles"), False)
    has_cornice = _to_bool(parsed.get("has_cornice_ice"), False)
    has_pipe = _to_bool(parsed.get("has_frozen_pipe"), False)

    icicle_score = _clamp01(parsed.get("icicle_score"), 0.85 if has_icicles else 0.05)
    cornice_score = _clamp01(parsed.get("cornice_ice_score"), 0.80 if has_cornice else 0.05)
    pipe_score = _clamp01(parsed.get("frozen_pipe_score"), 0.80 if has_pipe else 0.05)
    hazard_score = max(icicle_score, cornice_score, pipe_score)

    # --- Pillar 1: Independent Rooftop Snow Coverage (ЖНМ-2005/04) ---
    default_roof_vis = vp not in {"street_upward", "junk_ood"}
    roof_visible = _to_bool(parsed.get("roof_visible"), default_roof_vis if parsed else False)
    ground_trap = _to_bool(parsed.get("ground_only_snow_trap"), False)
    has_eave_overhang = _to_bool(parsed.get("has_eave_snow_overhang"), False)

    raw_snow_cov = _to_bool(parsed.get("is_snow_covered"), False)
    try:
        tier_4 = int(parsed["snow_tier_4"])
        tier_4 = max(0, min(3, tier_4))
    except (KeyError, TypeError, ValueError):
        tier_4 = 3 if raw_snow_cov else 0

    # Guard against street/ground-only snow or invisible-roof frames being marked as roof snow
    if vp == "junk_ood" or (ground_trap and not roof_visible):
        is_snow_covered = False
        tier_4 = 0
    elif not roof_visible and not has_eave_overhang:
        is_snow_covered = False
        tier_4 = 0
    else:
        if tier_4 == 3:
            is_snow_covered = True
        elif tier_4 in (0, 1):
            is_snow_covered = False
        else:
            # tier_4 == 2 (partial/borderline snow slabs)
            is_snow_covered = raw_snow_cov or has_eave_overhang

    tier_default_scores = {0: 0.04, 1: 0.18, 2: 0.62, 3: 0.90}
    snow_score = _clamp01(parsed.get("snow_score"), tier_default_scores[tier_4])
    if not roof_visible and not has_eave_overhang:
        snow_score = min(snow_score, 0.10)

    default_cov_pct = {0: 0.0, 1: 15.0, 2: 45.0, 3: 80.0}[tier_4]
    snow_cov_pct = _clamp(parsed.get("snow_coverage_pct"), 0.0, 100.0, default_cov_pct if parsed else 0.0)
    if not roof_visible and not has_eave_overhang:
        snow_cov_pct = 0.0

    confidence = _clamp01(parsed.get("confidence"), 0.5)

    return {
        # Snow coverage fields
        "roof_visible": roof_visible,
        "is_snow_covered": is_snow_covered,
        "snow_tier_4": tier_4,
        "snow_tier_name": SNOW_TIER_NAMES[tier_4],
        "snow_score": round(snow_score, 4),
        "snow_coverage_pct": round(snow_cov_pct, 1),
        "has_eave_snow_overhang": has_eave_overhang,
        "ground_only_snow_trap": ground_trap,
        # Icicle / cornice-ice fields
        "has_icicles": has_icicles,
        "icicle_score": round(icicle_score, 4),
        "has_cornice_ice": has_cornice,
        "cornice_ice_score": round(cornice_score, 4),
        "has_frozen_pipe": has_pipe,
        "frozen_pipe_score": round(pipe_score, 4),
        "hazard_score": round(hazard_score, 4),
        "hard_negative_type": hn,
        # Shared fields
        "viewpoint": vp,
        "confidence": round(confidence, 4),
        "brief_note": str(parsed.get("brief_note", ""))[:140],
        "parse_ok": bool(parsed),
    }


def _load_resized_pil(path: Path, max_long_edge: int = 1024) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    long_e = max(w, h)
    if long_e > max_long_edge:
        s = max_long_edge / float(long_e)
        im = im.resize((max(32, int(round(w * s))), max(32, int(round(h * s)))), Image.Resampling.BILINEAR)
    return im


def _load_chunk_parallel(
    chunk: list[dict],
    max_long_edge: int,
    io_workers: int = 8,
) -> list[tuple[dict, Image.Image]]:
    """Decode & resize a batch of Drive images concurrently to hide Google Drive FUSE latency."""
    def _one(r: dict) -> tuple[dict, Image.Image] | None:
        p = Path(r["image_path"])
        if not p.is_file():
            return None
        try:
            return r, _load_resized_pil(p, max_long_edge=max_long_edge)
        except Exception:
            return None

    if len(chunk) <= 1 or io_workers <= 1:
        out = [_one(r) for r in chunk]
        return [item for item in out if item is not None]

    with ThreadPoolExecutor(max_workers=min(io_workers, len(chunk))) as pool:
        results = list(pool.map(_one, chunk))
    return [item for item in results if item is not None]


def run_vlm_unified_triage(
    image_rows: list[dict],
    out_dir: Path,
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    manifest_filename: str = "unified_vlm_triage_manifest.jsonl",
    max_long_edge: int = 1024,
    batch_size: int = 6,
    use_4bit: bool = False,
    io_workers: int = 8,
    max_images: int | None = None,
    show_progress: bool = True,
) -> Path:
    """Resumably triage unlabeled Moscow photos for BOTH roof snow coverage and icicles in one GPU pass."""
    if model_id not in APPROVED_VLM_MODELS:
        raise ValueError(
            f"Unapproved VLM model '{model_id}'. Use an Apache-2.0 approved model: {APPROVED_VLM_MODELS}"
        )

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / manifest_filename
    done_ids = {r["id"] for r in load_jsonl(manifest_path) if r.get("id")}
    rows = image_rows[:max_images] if max_images is not None else image_rows
    pending = [r for r in rows if r["id"] not in done_ids]
    if not pending:
        return manifest_path

    has_native_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if (has_native_bf16 and not use_4bit) else torch.float16
    load_kwargs: dict = {
        "device_map": "auto",
    }
    if use_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

    try:
        processor = AutoProcessor.from_pretrained(model_id, max_pixels=max_long_edge * max_long_edge)
    except TypeError:
        processor = AutoProcessor.from_pretrained(model_id)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, **load_kwargs).eval()
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype, **load_kwargs).eval()

    pbar = None
    if show_progress:
        try:
            from tqdm.auto import tqdm

            pbar = tqdm(total=len(pending), desc=f"Unified Snow+Icicle VLM ({Path(model_id).name})", unit="img")
        except Exception:
            pbar = None

    step_size = max(1, int(batch_size))
    # Overlap Drive FUSE reads of batch t+1 with GPU generation of batch t
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    chunks = [pending[i : i + step_size] for i in range(0, len(pending), step_size)]

    try:
        next_future = (
            prefetch_pool.submit(_load_chunk_parallel, chunks[0], max_long_edge, io_workers)
            if chunks
            else None
        )
        with manifest_path.open("a", encoding="utf-8") as mf:
            for c_idx, chunk in enumerate(chunks):
                loaded_pairs = next_future.result() if next_future is not None else []
                if c_idx + 1 < len(chunks):
                    next_future = prefetch_pool.submit(
                        _load_chunk_parallel, chunks[c_idx + 1], max_long_edge, io_workers
                    )
                else:
                    next_future = None

                if not loaded_pairs:
                    if pbar is not None:
                        pbar.update(len(chunk))
                    continue

                loaded_rows: list[dict] = []
                pil_imgs: list[Image.Image] = []
                texts: list[str] = []
                for r, im in loaded_pairs:
                    msgs = [
                        {"role": "system", "content": [{"type": "text", "text": TRIAGE_SYSTEM_PROMPT}]},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": im},
                                {"type": "text", "text": UNIFIED_TRIAGE_USER_PROMPT},
                            ],
                        },
                    ]
                    prompt_str = processor.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                    loaded_rows.append(r)
                    pil_imgs.append(im)
                    texts.append(prompt_str)

                inputs = processor(
                    text=texts, images=pil_imgs, padding=True, return_tensors="pt"
                ).to(model.device)
                with torch.inference_mode():
                    gen_ids = model.generate(**inputs, max_new_tokens=260, do_sample=False)
                in_len = inputs["input_ids"].shape[1]
                decoded = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)

                for r, raw_out in zip(loaded_rows, decoded):
                    triage = parse_vlm_triage_response(raw_out)
                    subfolder = r.get("subfolder") or r.get("source_folder") or ""
                    rec = {
                        "id": r["id"],
                        "image_path": r["image_path"],
                        "rel_path": r.get("rel_path", ""),
                        "building_group_id": r.get("building_group_id") or r["id"],
                        "dhash": r.get("dhash", ""),
                        "source_folder": subfolder,
                        "triage_model": model_id,
                        **triage,
                    }
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

                mf.flush()
                del inputs, gen_ids, pil_imgs, loaded_pairs
                if c_idx % 20 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                if pbar is not None:
                    pbar.update(len(chunk))
    finally:
        prefetch_pool.shutdown(wait=True)
        if pbar is not None:
            pbar.close()

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manifest_path


def run_vlm_icicle_triage(
    image_rows: list[dict],
    out_dir: Path,
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    max_long_edge: int = 1024,
    batch_size: int = 4,
    use_4bit: bool = False,
    max_images: int | None = None,
    show_progress: bool = True,
) -> Path:
    """Backward-compatible entry point writing `vlm_triage_manifest.jsonl` with unified Snow + Icicle scores."""
    return run_vlm_unified_triage(
        image_rows=image_rows,
        out_dir=out_dir,
        model_id=model_id,
        manifest_filename="vlm_triage_manifest.jsonl",
        max_long_edge=max_long_edge,
        batch_size=batch_size,
        use_4bit=use_4bit,
        max_images=max_images,
        show_progress=show_progress,
    )


def _select_group_disjoint(
    candidates: list[dict],
    target_count: int,
    used_groups: set[str],
    max_per_group: int = 2,
) -> list[dict]:
    """Greedily pick top-ranked rows with building-group caps and viewpoint stratification."""
    selected: list[dict] = []
    group_counts: Counter[str] = Counter()
    picked_ids: set[str] = set()

    by_vp: dict[str, list[dict]] = defaultdict(list)
    for r in candidates:
        by_vp[r.get("viewpoint", "elevated_oblique")].append(r)

    vp_keys = sorted(by_vp.keys())
    vp_ptrs = {k: 0 for k in vp_keys}
    progressed = True
    while len(selected) < target_count and progressed:
        progressed = False
        for k in vp_keys:
            if len(selected) >= target_count:
                break
            bucket = by_vp[k]
            while vp_ptrs[k] < len(bucket):
                r = bucket[vp_ptrs[k]]
                vp_ptrs[k] += 1
                gid = str(r.get("building_group_id") or r["id"])
                if gid in used_groups or group_counts[gid] >= max_per_group or r["id"] in picked_ids:
                    continue
                selected.append(r)
                picked_ids.add(r["id"])
                group_counts[gid] += 1
                progressed = True
                break

    for r in selected:
        used_groups.add(str(r.get("building_group_id") or r["id"]))
    return selected


def _write_cvat_zip(rows: list[dict], zip_path: Path, pack_name: str, include_schema: bool = True) -> dict:
    """Package selected images (+ optional CVAT 7-class label schema JSON) + manifest into a zip."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        if include_schema:
            zf.writestr(f"{pack_name}/cvat_labels_schema.json", json.dumps(CVAT_LABEL_SCHEMA, indent=2) + "\n")
        manifest_lines = []
        for idx, r in enumerate(rows, start=1):
            p = Path(r["image_path"])
            if not p.is_file():
                continue
            arc_name = f"{pack_name}/images/{idx:04d}_{r['id']}{p.suffix.lower()}"
            zf.write(p, arcname=arc_name)
            manifest_lines.append(json.dumps({**r, "pack_image": arc_name}, ensure_ascii=False))
            written += 1
        zf.writestr(f"{pack_name}/manifest.jsonl", "\n".join(manifest_lines) + ("\n" if manifest_lines else ""))
    return {"zip_path": str(zip_path), "images_written": written}


def build_cvat_triage_packs(
    triage_manifest_path: Path,
    out_dir: Path,
    blind_pos: int = 150,
    blind_neg: int = 150,
    train_pos: int = 450,
    train_neg: int = 200,
    pos_score_thresh: float = 0.45,
    neg_score_max: float = 0.15,
    write_zips: bool = True,
) -> dict:
    """Lock leakage-free building-disjoint blind test set (300) first, then build CVAT training pack (~650)."""
    rows = [
        r
        for r in load_jsonl(triage_manifest_path)
        if r.get("parse_ok", True) and r.get("viewpoint") != "junk_ood"
    ]
    out_dir.mkdir(parents=True, exist_ok=True)

    positives = sorted(
        [
            r
            for r in rows
            if float(r.get("hazard_score", 0.0)) >= pos_score_thresh
            or r.get("has_icicles")
            or r.get("has_cornice_ice")
            or r.get("has_frozen_pipe")
        ],
        key=lambda r: (float(r.get("hazard_score", 0.0)) * 0.75 + float(r.get("confidence", 0.5)) * 0.25),
        reverse=True,
    )
    hard_negatives = sorted(
        [
            r
            for r in rows
            if float(r.get("hazard_score", 0.0)) <= neg_score_max
            and not (r.get("has_icicles") or r.get("has_cornice_ice") or r.get("has_frozen_pipe"))
        ],
        key=lambda r: (
            1 if r.get("hard_negative_type", "none") != "none" else 0,
            float(r.get("confidence", 0.5)),
        ),
        reverse=True,
    )

    locked_groups: set[str] = set()
    # 1) Lock blind holdout test set FIRST (guaranteed zero group leakage into train)
    blind_pos_rows = _select_group_disjoint(positives, blind_pos, locked_groups, max_per_group=2)
    blind_neg_rows = _select_group_disjoint(hard_negatives, blind_neg, locked_groups, max_per_group=2)
    blind_all = [{**r, "split": "blind_test", "triage_bucket": "positive"} for r in blind_pos_rows] + [
        {**r, "split": "blind_test", "triage_bucket": "hard_negative"} for r in blind_neg_rows
    ]

    # 2) Build CVAT training pack strictly from remaining building groups
    train_groups = set(locked_groups)
    train_pos_rows = _select_group_disjoint(positives, train_pos, train_groups, max_per_group=3)
    train_neg_rows = _select_group_disjoint(hard_negatives, train_neg, train_groups, max_per_group=3)
    train_all = [{**r, "split": "train_cvat", "triage_bucket": "positive"} for r in train_pos_rows] + [
        {**r, "split": "train_cvat", "triage_bucket": "hard_negative"} for r in train_neg_rows
    ]

    blind_jsonl = out_dir / "blind_test_300_manifest.jsonl"
    train_jsonl = out_dir / "train_cvat_pack_manifest.jsonl"
    schema_json = out_dir / "cvat_labels_schema.json"
    blind_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in blind_all) + "\n", encoding="utf-8")
    train_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_all) + "\n", encoding="utf-8")
    schema_json.write_text(json.dumps(CVAT_LABEL_SCHEMA, indent=2) + "\n", encoding="utf-8")

    summary: dict = {
        "total_triaged": len(rows),
        "blind_test_pos": len(blind_pos_rows),
        "blind_test_neg": len(blind_neg_rows),
        "train_cvat_pos": len(train_pos_rows),
        "train_cvat_neg": len(train_neg_rows),
        "blind_groups": len({str(r.get("building_group_id") or r["id"]) for r in blind_all}),
        "train_groups": len({str(r.get("building_group_id") or r["id"]) for r in train_all}),
        "group_overlap": len(
            {str(r.get("building_group_id") or r["id"]) for r in blind_all}
            & {str(r.get("building_group_id") or r["id"]) for r in train_all}
        ),
        "blind_manifest": str(blind_jsonl),
        "train_manifest": str(train_jsonl),
        "cvat_schema_json": str(schema_json),
    }

    if write_zips:
        summary["blind_zip"] = _write_cvat_zip(blind_all, out_dir / "cvat_blind_test_300.zip", "cvat_blind_test_300")
        summary["train_zip"] = _write_cvat_zip(train_all, out_dir / "cvat_train_pack_650.zip", "cvat_train_pack_650")

    return summary


def _classify_snow_disagreement(vlm_row: dict, auto_tier_4: int | None) -> str:
    """Compare independent VLM snow classification against existing teacher `tier_4` label."""
    if auto_tier_4 is None or auto_tier_4 < 0:
        return "unlabeled_in_auto"

    vlm_t4 = int(vlm_row.get("snow_tier_4", 0))
    vlm_snow = bool(vlm_row.get("is_snow_covered", False))
    roof_vis = bool(vlm_row.get("roof_visible", False))

    if auto_tier_4 == 2 and (vlm_t4 == 3 or (vlm_snow and float(vlm_row.get("snow_score", 0.0)) >= 0.55)):
        return "rescued_snow_from_borderline"
    if auto_tier_4 in (0, 1) and (vlm_t4 == 3 or (vlm_snow and float(vlm_row.get("snow_score", 0.0)) >= 0.60)):
        return "missed_snow_marked_clean"
    if auto_tier_4 == 3 and (not roof_vis or bool(vlm_row.get("ground_only_snow_trap")) or vlm_t4 in (0, 1)):
        return "false_heavy_actually_frost_or_ood"
    if auto_tier_4 == 2 and roof_vis and vlm_t4 == 1:
        return "rescued_thin_frost_from_borderline"
    return "aligned"


def build_independent_snow_audit_packs(
    triage_manifest_path: Path,
    out_dir: Path,
    existing_auto_manifest_path: Path | None = None,
    snow_score_thresh: float = 0.50,
    max_zip_images: int = 400,
    write_zips: bool = True,
) -> dict:
    """Produce independent snow-covered manifests, CSV spreadsheets, and teacher-disagreement review packs."""
    rows = [r for r in load_jsonl(triage_manifest_path) if r.get("parse_ok", True)]
    out_dir.mkdir(parents=True, exist_ok=True)

    auto_by_id: dict[str, dict] = {}
    auto_by_dhash: dict[str, dict] = {}
    if existing_auto_manifest_path and existing_auto_manifest_path.is_file():
        for ar in load_jsonl(existing_auto_manifest_path):
            if ar.get("id"):
                auto_by_id[str(ar["id"])] = ar
            if ar.get("dhash"):
                auto_by_dhash[str(ar["dhash"])] = ar

    enriched: list[dict] = []
    for r in rows:
        ar = auto_by_id.get(str(r.get("id", ""))) or auto_by_dhash.get(str(r.get("dhash", "")))
        auto_t4 = int(ar["tier_4"]) if (ar is not None and ar.get("tier_4") is not None) else None
        disagreement = _classify_snow_disagreement(r, auto_t4)
        enriched.append(
            {
                **r,
                "existing_auto_tier_4": auto_t4,
                "disagreement_type": disagreement,
            }
        )

    snow_covered = sorted(
        [
            r
            for r in enriched
            if r.get("viewpoint") != "junk_ood"
            and (bool(r.get("roof_visible")) or bool(r.get("has_eave_snow_overhang")))
            and not bool(r.get("ground_only_snow_trap"))
            and (
                bool(r.get("is_snow_covered"))
                or int(r.get("snow_tier_4", 0)) == 3
                or (int(r.get("snow_tier_4", 0)) == 2 and float(r.get("snow_score", 0.0)) >= snow_score_thresh)
            )
        ],
        key=lambda r: (
            int(r.get("snow_tier_4", 0)),
            float(r.get("snow_score", 0.0)) * 0.75 + float(r.get("confidence", 0.5)) * 0.25,
            float(r.get("snow_coverage_pct", 0.0)),
        ),
        reverse=True,
    )

    thin_frost_legal = sorted(
        [
            r
            for r in enriched
            if r.get("viewpoint") != "junk_ood"
            and bool(r.get("roof_visible"))
            and int(r.get("snow_tier_4", 0)) == 1
        ],
        key=lambda r: float(r.get("confidence", 0.5)),
        reverse=True,
    )

    disagreements = sorted(
        [
            r
            for r in enriched
            if r["disagreement_type"]
            in {
                "missed_snow_marked_clean",
                "false_heavy_actually_frost_or_ood",
                "rescued_snow_from_borderline",
                "rescued_thin_frost_from_borderline",
            }
        ],
        key=lambda r: (
            2 if r["disagreement_type"] in {"missed_snow_marked_clean", "false_heavy_actually_frost_or_ood"} else 1,
            float(r.get("confidence", 0.5)),
            float(r.get("snow_score", 0.0)),
        ),
        reverse=True,
    )

    snow_jsonl = out_dir / "independent_snow_covered_manifest.jsonl"
    frost_jsonl = out_dir / "independent_thin_frost_legal_manifest.jsonl"
    disagree_jsonl = out_dir / "snow_audit_disagreements.jsonl"
    full_csv = out_dir / "unified_snow_icicle_triage_table.csv"
    summary_json = out_dir / "snow_audit_summary.json"

    snow_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in snow_covered) + ("\n" if snow_covered else ""),
        encoding="utf-8",
    )
    frost_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in thin_frost_legal) + ("\n" if thin_frost_legal else ""),
        encoding="utf-8",
    )
    disagree_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in disagreements) + ("\n" if disagreements else ""),
        encoding="utf-8",
    )

    csv_columns = [
        "id",
        "rel_path",
        "source_folder",
        "building_group_id",
        "viewpoint",
        "roof_visible",
        "is_snow_covered",
        "snow_tier_4",
        "snow_tier_name",
        "snow_score",
        "snow_coverage_pct",
        "has_eave_snow_overhang",
        "ground_only_snow_trap",
        "existing_auto_tier_4",
        "disagreement_type",
        "has_icicles",
        "has_cornice_ice",
        "has_frozen_pipe",
        "hazard_score",
        "hard_negative_type",
        "confidence",
        "brief_note",
        "image_path",
    ]
    with full_csv.open("w", encoding="utf-8", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=csv_columns, extrasaction="ignore")
        writer.writeheader()
        for r in enriched:
            writer.writerow(r)

    tier_counts = Counter(int(r.get("snow_tier_4", 0)) for r in enriched)
    vp_counts = Counter(str(r.get("viewpoint", "elevated_oblique")) for r in enriched)
    disagree_counts = Counter(str(r["disagreement_type"]) for r in enriched)
    folder_snow_counts = Counter(str(r.get("source_folder") or "root") for r in snow_covered)

    summary: dict = {
        "total_triaged": len(enriched),
        "roof_visible_count": sum(1 for r in enriched if r.get("roof_visible")),
        "snow_covered_total": len(snow_covered),
        "heavy_snow_tier3_count": sum(1 for r in snow_covered if int(r.get("snow_tier_4", 0)) == 3),
        "partial_snow_tier2_count": sum(1 for r in snow_covered if int(r.get("snow_tier_4", 0)) == 2),
        "thin_frost_legal_tier1_count": len(thin_frost_legal),
        "ground_only_snow_traps_caught": sum(1 for r in enriched if r.get("ground_only_snow_trap")),
        "eave_snow_overhang_count": sum(1 for r in enriched if r.get("has_eave_snow_overhang")),
        "snow_tier_4_distribution": {SNOW_TIER_NAMES[k]: tier_counts.get(k, 0) for k in sorted(SNOW_TIER_NAMES)},
        "viewpoint_distribution": dict(vp_counts),
        "snow_covered_by_folder": dict(folder_snow_counts),
        "disagreement_counts": dict(disagree_counts),
        "snow_covered_manifest": str(snow_jsonl),
        "thin_frost_manifest": str(frost_jsonl),
        "disagreements_manifest": str(disagree_jsonl),
        "full_csv_table": str(full_csv),
        "summary_json": str(summary_json),
    }

    if write_zips:
        summary["snow_covered_zip"] = _write_cvat_zip(
            snow_covered[:max_zip_images],
            out_dir / "independent_snow_covered_pack.zip",
            "independent_snow_covered_pack",
            include_schema=False,
        )
        if disagreements:
            summary["disagreements_zip"] = _write_cvat_zip(
                disagreements[:max_zip_images],
                out_dir / "snow_disagreement_audit_pack.zip",
                "snow_disagreement_audit_pack",
                include_schema=False,
            )

    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
