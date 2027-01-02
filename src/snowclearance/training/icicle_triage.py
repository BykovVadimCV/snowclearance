"""Phase A: Commercial-safe Apache-2.0 VLM image-level triage & leakage-free CVAT pack builder.

Implements Phase A of the decoupled icicle & cornice-ice detection blueprint:
  1) Runs Apache-2.0 Qwen3-VL-8B-Instruct (or Qwen2.5-VL-7B-Instruct fallback) strictly as an
     image-level triage filter across unlabeled Moscow winter photos — NEVER for unverified
     bounding-box pseudo-labels.
  2) Groups all images by building/camera cluster (`building_group_id` + dHash clustering) before
     splitting so zero buildings leak between train and blind evaluation.
  3) Locks a 300-image blind test set (150 positive + 150 hard-negative winter facades across
     street-level, oblique, and CCTV viewpoints) first, then builds a ~650-image CVAT polygon
     annotation pack (450 positive + 200 hard-negative) with the 7-class schema JSON ready
     for direct import into MIT-licensed CVAT Community.
"""
from __future__ import annotations

import gc
import json
import re
import zipfile
from collections import Counter, defaultdict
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
    "street_upward",
    "elevated_oblique",
    "cctv_far",
    "close_up",
)

TRIAGE_SYSTEM_PROMPT = (
    "You are an expert Moscow municipal building safety inspector (ЖНМ-2005/04, ППМ № 1018). "
    "Analyze the winter roof/facade photograph for hanging icicles, cornice ice curtains/overhangs, "
    "and frozen/iced-over external drainpipes. Output ONLY a single valid JSON object with no markdown."
)

TRIAGE_USER_PROMPT = (
    "Inspect this photograph and return ONLY this JSON object:\n"
    "{\n"
    '  "has_icicles": true or false,\n'
    '  "icicle_score": float 0.0 to 1.0,\n'
    '  "has_cornice_ice": true or false,\n'
    '  "cornice_ice_score": float 0.0 to 1.0,\n'
    '  "has_frozen_pipe": true or false,\n'
    '  "frozen_pipe_score": float 0.0 to 1.0,\n'
    '  "hard_negative_type": one of ["none", "clean_gutter", "bare_drainpipe", "clean_snow_cornice", "window_mullions", "bright_corner"],\n'
    '  "viewpoint": one of ["street_upward", "elevated_oblique", "cctv_far", "close_up"],\n'
    '  "confidence": float 0.0 to 1.0,\n'
    '  "brief_note": short <=12 word description\n'
    "}"
)


def _clamp01(val, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(val)))
    except (TypeError, ValueError):
        return default


def parse_vlm_triage_response(raw_text: str) -> dict:
    """Parse structured JSON triage response from VLM text output with safe fallbacks."""
    text = (raw_text or "").strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    parsed: dict = {}
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            parsed = {}

    has_icicles = bool(parsed.get("has_icicles", False))
    has_cornice = bool(parsed.get("has_cornice_ice", False))
    has_pipe = bool(parsed.get("has_frozen_pipe", False))

    icicle_score = _clamp01(parsed.get("icicle_score"), 0.85 if has_icicles else 0.05)
    cornice_score = _clamp01(parsed.get("cornice_ice_score"), 0.80 if has_cornice else 0.05)
    pipe_score = _clamp01(parsed.get("frozen_pipe_score"), 0.80 if has_pipe else 0.05)
    hazard_score = max(icicle_score, cornice_score, pipe_score)
    confidence = _clamp01(parsed.get("confidence"), 0.5)

    hn = str(parsed.get("hard_negative_type", "none")).strip().lower()
    if hn not in HARD_NEG_TYPES:
        hn = "none"
    vp = str(parsed.get("viewpoint", "elevated_oblique")).strip().lower()
    if vp not in VIEWPOINT_TYPES:
        vp = "elevated_oblique"

    return {
        "has_icicles": has_icicles,
        "icicle_score": round(icicle_score, 4),
        "has_cornice_ice": has_cornice,
        "cornice_ice_score": round(cornice_score, 4),
        "has_frozen_pipe": has_pipe,
        "frozen_pipe_score": round(pipe_score, 4),
        "hazard_score": round(hazard_score, 4),
        "hard_negative_type": hn,
        "viewpoint": vp,
        "confidence": round(confidence, 4),
        "brief_note": str(parsed.get("brief_note", ""))[:120],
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
    """Resumably triage unlabeled Moscow winter photos with an Apache-2.0 VLM (image-level scores only)."""
    if model_id not in APPROVED_VLM_MODELS:
        raise ValueError(
            f"Unapproved VLM model '{model_id}'. Use an Apache-2.0 approved model: {APPROVED_VLM_MODELS}"
        )

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "vlm_triage_manifest.jsonl"
    done_ids = {r["id"] for r in load_jsonl(manifest_path) if r.get("id")}
    rows = image_rows[:max_images] if max_images is not None else image_rows
    pending = [r for r in rows if r["id"] not in done_ids]
    if not pending:
        return manifest_path

    load_kwargs: dict = {
        "device_map": "auto",
        "torch_dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    }
    if use_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

    processor = AutoProcessor.from_pretrained(model_id, max_pixels=max_long_edge * max_long_edge)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs).eval()

    pbar = None
    if show_progress:
        try:
            from tqdm.auto import tqdm

            pbar = tqdm(total=len(pending), desc=f"VLM Triage ({Path(model_id).name})", unit="img")
        except Exception:
            pbar = None

    with manifest_path.open("a", encoding="utf-8") as mf:
        for start in range(0, len(pending), max(1, batch_size)):
            chunk = pending[start : start + max(1, batch_size)]
            loaded_rows: list[dict] = []
            pil_imgs: list[Image.Image] = []
            texts: list[str] = []

            for r in chunk:
                p = Path(r["image_path"])
                if not p.is_file():
                    continue
                try:
                    im = _load_resized_pil(p, max_long_edge=max_long_edge)
                except Exception:
                    continue
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": TRIAGE_SYSTEM_PROMPT}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": im},
                            {"type": "text", "text": TRIAGE_USER_PROMPT},
                        ],
                    },
                ]
                prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                loaded_rows.append(r)
                pil_imgs.append(im)
                texts.append(prompt_str)

            if not loaded_rows:
                if pbar is not None:
                    pbar.update(len(chunk))
                continue

            inputs = processor(text=texts, images=pil_imgs, padding=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen_ids = model.generate(**inputs, max_new_tokens=160, do_sample=False)
            in_len = inputs["input_ids"].shape[1]
            decoded = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)

            for r, raw_out in zip(loaded_rows, decoded):
                triage = parse_vlm_triage_response(raw_out)
                rec = {
                    "id": r["id"],
                    "image_path": r["image_path"],
                    "building_group_id": r.get("building_group_id") or r["id"],
                    "dhash": r.get("dhash", ""),
                    "source_folder": r.get("source_folder", ""),
                    "triage_model": model_id,
                    **triage,
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            mf.flush()
            del inputs, gen_ids, pil_imgs
            if (start // max(1, batch_size)) % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if pbar is not None:
                pbar.update(len(chunk))

    if pbar is not None:
        pbar.close()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manifest_path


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

    # Pass 1: round-robin across viewpoints so street_upward, oblique, and cctv_far are all represented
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


def _write_cvat_zip(rows: list[dict], zip_path: Path, pack_name: str) -> dict:
    """Package selected images + CVAT 7-class label schema JSON + manifest into a ready-to-import zip."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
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
    rows = [r for r in load_jsonl(triage_manifest_path) if r.get("parse_ok", True)]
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


SNOW_TIER_NAMES: dict[int, str] = {
    0: "bare_cleared",
    1: "thin_frost_legal",
    2: "partial_snow_review",
    3: "heavy_snow_violation",
}

UNIFIED_TRIAGE_SYSTEM_PROMPT = (
    "You are an expert Moscow municipal roof safety inspector (ЖНМ-2005/04, ППМ № 1018). "
    "Analyze the winter roof/facade photo for BOTH rooftop snow clearance (<5 cm thin frost with visible seams = legal tier 1; "
    ">=5 cm snowbank or buried eave = violation tier 3; ground/yard snow only = not roof snow) AND hanging icicles, "
    "cornice ice overhangs, or frozen drainpipes. Output ONLY a single valid JSON object with no markdown."
)

UNIFIED_TRIAGE_USER_PROMPT = (
    "Return ONLY compact JSON on one line (no markdown, no explanation):\n"
    '{"rv":0|1,"t4":0|1|2|3,"sm":0|1,"gt":0|1,"ic":0|1,"ci":0|1,"fp":0|1,"hn":"none"|"gutter"|"pipe"|"cornice"|"mullion"|"corner","vp":"street"|"oblique"|"cctv"|"close"}\n'
    "Keys: rv=roof_visible, t4=snow_tier(0=bare,1=frost<5cm,2=partial,3=heavy>=5cm), sm=standing_seams_visible, "
    "gt=ground_only_snow_trap, ic=hanging_icicles, ci=cornice_ice_curtain, fp=frozen_drainpipe, hn=hard_negative_type, vp=viewpoint."
)

_COMPACT_HN_MAP: dict[str, str] = {
    "none": "none",
    "gutter": "clean_gutter",
    "clean_gutter": "clean_gutter",
    "pipe": "bare_drainpipe",
    "bare_drainpipe": "bare_drainpipe",
    "cornice": "clean_snow_cornice",
    "clean_snow_cornice": "clean_snow_cornice",
    "mullion": "window_mullions",
    "window_mullions": "window_mullions",
    "corner": "bright_corner",
    "bright_corner": "bright_corner",
}

_COMPACT_VP_MAP: dict[str, str] = {
    "street": "street_upward",
    "street_upward": "street_upward",
    "oblique": "elevated_oblique",
    "elevated_oblique": "elevated_oblique",
    "cctv": "cctv_far",
    "cctv_far": "cctv_far",
    "close": "close_up",
    "close_up": "close_up",
}


def parse_unified_vlm_triage_response(raw_text: str) -> dict:
    """Parse combined snow + icicle JSON (supports both compact fast keys and full legacy keys)."""
    text = (raw_text or "").strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    parsed: dict = {}
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            parsed = {}

    def _b(key_full: str, key_short: str, default: bool = False) -> bool:
        val = parsed.get(key_full, parsed.get(key_short, default))
        if isinstance(val, str):
            return val.strip().lower() in {"1", "true", "yes"}
        return bool(val)

    roof_visible = _b("roof_visible", "rv", True)
    ground_trap = _b("ground_only_snow_trap", "gt", False)
    raw_t4 = parsed.get("snow_tier_4", parsed.get("t4", 0))
    try:
        t4 = int(raw_t4)
    except (TypeError, ValueError):
        t4 = 0
    t4 = max(0, min(3, t4))
    if ground_trap or not roof_visible:
        t4 = 0

    has_icicles = _b("has_icicles", "ic", False)
    has_cornice = _b("has_cornice_ice", "ci", False)
    has_pipe = _b("has_frozen_pipe", "fp", False)
    icicle_score = _clamp01(parsed.get("icicle_score"), 0.88 if has_icicles else 0.04)
    cornice_score = _clamp01(parsed.get("cornice_ice_score"), 0.85 if has_cornice else 0.04)
    pipe_score = _clamp01(parsed.get("frozen_pipe_score"), 0.85 if has_pipe else 0.04)
    hazard_score = max(icicle_score, cornice_score, pipe_score)

    hn_raw = str(parsed.get("hard_negative_type", parsed.get("hn", "none"))).strip().lower()
    hn = _COMPACT_HN_MAP.get(hn_raw, "none")
    vp_raw = str(parsed.get("viewpoint", parsed.get("vp", "elevated_oblique"))).strip().lower()
    vp = _COMPACT_VP_MAP.get(vp_raw, "elevated_oblique")

    snow_score = _clamp01(parsed.get("snow_score"), {0: 0.05, 1: 0.25, 2: 0.55, 3: 0.90}[t4])
    try:
        cov_pct = max(0.0, min(100.0, float(parsed.get("snow_coverage_pct", {0: 0.0, 1: 20.0, 2: 50.0, 3: 85.0}[t4]))))
    except (TypeError, ValueError):
        cov_pct = 0.0
    is_snow = _b("is_snow_covered", "is_snow_covered", t4 >= 2) and roof_visible and (not ground_trap)
    has_eave_ov = _b("has_eave_snow_overhang", "has_eave_snow_overhang", t4 == 3) and roof_visible
    seam_vis = _b("seam_visible", "sm", t4 == 1)
    confidence = _clamp01(parsed.get("confidence"), 0.80 if parsed else 0.0)

    return {
        "has_icicles": has_icicles,
        "icicle_score": round(icicle_score, 4),
        "has_cornice_ice": has_cornice,
        "cornice_ice_score": round(cornice_score, 4),
        "has_frozen_pipe": has_pipe,
        "frozen_pipe_score": round(pipe_score, 4),
        "hazard_score": round(hazard_score, 4),
        "hard_negative_type": hn,
        "viewpoint": vp,
        "confidence": round(confidence, 4),
        "brief_note": str(parsed.get("brief_note", ""))[:120],
        "parse_ok": bool(parsed),
        "roof_visible": roof_visible,
        "is_snow_covered": is_snow,
        "snow_tier_4": t4,
        "tier_4": t4,
        "snow_tier_name": SNOW_TIER_NAMES.get(t4, "bare_cleared"),
        "snow_score": round(snow_score, 4),
        "snow_coverage_pct": round(cov_pct, 2),
        "has_eave_snow_overhang": has_eave_ov,
        "ground_only_snow_trap": ground_trap,
        "seam_visible": seam_vis,
    }


def run_unified_vlm_triage(
    image_rows: list[dict],
    out_dir: Path,
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    max_long_edge: int = 640,
    batch_size: int = 4,
    use_4bit: bool = False,
    max_images: int | None = None,
    show_progress: bool = True,
) -> Path:
    """Fast, resumable GPU-pinned Apache-2.0 VLM triage for BOTH snow clearance and icicles in one pass."""
    if model_id not in APPROVED_VLM_MODELS:
        raise ValueError(
            f"Unapproved VLM model '{model_id}'. Use an Apache-2.0 approved model: {APPROVED_VLM_MODELS}"
        )

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "unified_vlm_triage_manifest.jsonl"
    done_ids = {r["id"] for r in load_jsonl(manifest_path) if r.get("id")}
    rows = image_rows[:max_images] if max_images is not None else image_rows
    pending = [r for r in rows if r["id"] not in done_ids]
    if not pending:
        return manifest_path

    # Pin strictly to GPU 0 (never device_map="auto" which can silently spill layers to CPU and crawl at 40s/img)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    load_kwargs: dict = {
        "device_map": {"": 0} if torch.cuda.is_available() else "cpu",
        "dtype": dtype,
        "attn_implementation": "sdpa",
    }
    if use_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    max_px = int(max_long_edge * max_long_edge)
    try:
        processor = AutoProcessor.from_pretrained(model_id, size={"longest_edge": max_px, "shortest_edge": 256 * 256})
    except TypeError:
        processor = AutoProcessor.from_pretrained(model_id, max_pixels=max_px)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"

    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs).eval()
    except TypeError:
        load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        load_kwargs.pop("attn_implementation", None)
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs).eval()

    pbar = None
    if show_progress:
        try:
            from tqdm.auto import tqdm

            pbar = tqdm(total=len(pending), desc=f"Fast Unified VLM ({Path(model_id).name})", unit="img")
        except Exception:
            pbar = None

    with manifest_path.open("a", encoding="utf-8") as mf:
        for start in range(0, len(pending), max(1, batch_size)):
            chunk = pending[start : start + max(1, batch_size)]
            loaded_rows: list[dict] = []
            pil_imgs: list[Image.Image] = []
            texts: list[str] = []

            for r in chunk:
                p = Path(r["image_path"])
                if not p.is_file():
                    continue
                try:
                    im = _load_resized_pil(p, max_long_edge=max_long_edge)
                except Exception:
                    continue
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": UNIFIED_TRIAGE_SYSTEM_PROMPT}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": im},
                            {"type": "text", "text": UNIFIED_TRIAGE_USER_PROMPT},
                        ],
                    },
                ]
                prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                loaded_rows.append(r)
                pil_imgs.append(im)
                texts.append(prompt_str)

            if not loaded_rows:
                if pbar is not None:
                    pbar.update(len(chunk))
                continue

            inputs = processor(text=texts, images=pil_imgs, padding=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False, use_cache=True)
            in_len = inputs["input_ids"].shape[1]
            decoded = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)

            for r, raw_out in zip(loaded_rows, decoded):
                triage = parse_unified_vlm_triage_response(raw_out)
                rec = {
                    "id": r["id"],
                    "image_path": r["image_path"],
                    "rel_path": r.get("rel_path", ""),
                    "building_group_id": r.get("building_group_id") or r["id"],
                    "dhash": r.get("dhash", ""),
                    "source_folder": r.get("source_folder", ""),
                    "triage_model": model_id,
                    **triage,
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            mf.flush()
            del inputs, gen_ids, pil_imgs
            if (start // max(1, batch_size)) % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if pbar is not None:
                pbar.update(len(chunk))

    if pbar is not None:
        pbar.close()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manifest_path

