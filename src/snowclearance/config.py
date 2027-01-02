"""Typed configuration for SnowClearance Phase 1 OpenVINO CPU engine."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_path(env_name: str, container_path: str, local_rel: str) -> Path:
    raw = os.getenv(env_name)
    if raw:
        return Path(raw)
    cp = Path(container_path)
    if cp.is_file():
        return cp
    return _repo_root() / local_rel


def _optional_default_path(env_name: str, container_path: str, local_rel: str) -> Path | None:
    raw = os.getenv(env_name)
    if raw:
        return Path(raw)
    cp = Path(container_path)
    if cp.is_file():
        return cp
    lp = _repo_root() / local_rel
    return lp if lp.is_file() else None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _default_model_path() -> Path:
    raw = os.getenv("ROOFCHECK_MODEL_XML")
    if raw:
        return Path(raw)
    for rel in (
        "snowclearance_v9_corn392.xml",
        "snowclearance_v8_2_final_corn392.xml",
        "snowclearance_v8_1_phase2_corn392.xml",
        "snowclearance_v8_corn_392.xml",
        "roof_dinov2_fpn_stage2_6_4out.xml",
    ):
        cp = Path("/models") / rel
        if cp.is_file():
            return cp
        lp = _repo_root() / "models" / rel
        if lp.is_file():
            return lp
    return _repo_root() / "models/snowclearance_v8_2_final_corn392.xml"


def _default_stacked_judge_path() -> Path | None:
    raw = os.getenv("ROOFCHECK_STACKED_JUDGE_JSON")
    if raw:
        return Path(raw)
    for rel in ("phase2_stacked_judge.json", "phase1_stacked_judge.json"):
        cp = Path("/app/configs") / rel
        if cp.is_file():
            return cp
        lp = _repo_root() / "configs" / rel
        if lp.is_file():
            return lp
    return _repo_root() / "configs/phase1_stacked_judge.json"


def _default_icicle_model_path() -> Path | None:
    raw = os.getenv("ROOFCHECK_ICICLE_MODEL_XML")
    if raw:
        return Path(raw)
    for rel in ("icicle_eave_v3_int8.xml", "icicle_eave_v3.xml", "icicle_eave_v1_int8.xml"):
        cp = Path("/models") / rel
        if cp.is_file():
            return cp
        lp = _repo_root() / "models" / rel
        if lp.is_file():
            return lp
    return None


@dataclass(frozen=True)
class Config:
    # Model & Calibration Artifacts (supports 6-output v8/v8.1/v8.2/v9 4-class CORN IRs OR legacy 2..4-output v6 IRs)
    model_xml: Path = _default_model_path()
    icicle_model_xml: Path | None = _default_icicle_model_path()
    depth_model_path: Path | None = _optional_default_path(
        "ROOFCHECK_DEPTH_MODEL_PATH",
        "/models/depth_anything_v2_small.onnx",
        "models/depth_anything_v2_small.onnx",
    )
    roof_verifier_interior_npz: Path | None = _optional_default_path(
        "ROOFCHECK_ROOF_VERIFIER_INTERIOR_NPZ",
        "/models/roof_verifier_interior.npz",
        "models/roof_verifier_interior.npz",
    )
    roof_verifier_edge_npz: Path | None = _optional_default_path(
        "ROOFCHECK_ROOF_VERIFIER_EDGE_NPZ",
        "/models/roof_verifier_edge.npz",
        "models/roof_verifier_edge.npz",
    )
    roof_verifier_fusion_npy: Path | None = _optional_default_path(
        "ROOFCHECK_ROOF_VERIFIER_FUSION_NPY",
        "/models/roof_verifier_fusion.npy",
        "models/roof_verifier_fusion.npy",
    )
    ground_veto_xml: Path | None = _optional_default_path(
        "ROOFCHECK_GROUND_VETO_XML",
        "/models/ground_token_veto.xml",
        "models/ground_token_veto.xml",
    )
    enable_roof_verifier: bool = _env_bool("ROOFCHECK_ENABLE_ROOF_VERIFIER", True)
    enable_ground_veto: bool = _env_bool("ROOFCHECK_ENABLE_GROUND_VETO", True)
    ground_veto_thresh: float = float(os.getenv("ROOFCHECK_GROUND_VETO_THRESH", "0.92"))
    cal_json: Path | None = _default_path(
        "ROOFCHECK_CAL_JSON",
        "/app/configs/calibration_v8_2_final.json",
        "configs/calibration_v8_2_final.json",
    )
    stacked_judge_json: Path | None = _default_stacked_judge_path()
    phase2_snow_min_prob: float = float(os.getenv("ROOFCHECK_PHASE2_SNOW_MIN_PROB", "0.50"))
    bundle_manifest_json: Path | None = _default_path(
        "ROOFCHECK_BUNDLE_MANIFEST_JSON",
        "/app/configs/bundle_manifest.sha256.json",
        "configs/bundle_manifest.sha256.json",
    )
    camera_rois_json: Path | None = (
        Path(os.environ["ROOFCHECK_CAMERA_ROIS_JSON"])
        if os.getenv("ROOFCHECK_CAMERA_ROIS_JSON")
        else None
    )
    model_version: str = os.getenv(
        "ROOFCHECK_MODEL_VERSION",
        "snowclearance_v9_v4c_corn392_int8"
        if "v9" in _default_model_path().name
        else "snowclearance_v8_2_final_corn392_int8",
    )
    verify_bundle_hashes: bool = _env_bool("ROOFCHECK_VERIFY_HASHES", False)

    # Verdict Mode:
    #   strict_binary=True  (binary gate mode, default): maps every photo strictly to violation_* vs cleared
    #   strict_binary=False (triage mode): may emit `needs_human_review` / `rejected_ood`
    strict_binary: bool = _env_bool("ROOFCHECK_STRICT_BINARY", True)

    # CPU Pinning, Static Shape & Memory-Leak Hygiene (Contract Section 8)
    threads: int = int(os.getenv("ROOFCHECK_THREADS", "4"))
    pcore_only: bool = _env_bool("ROOFCHECK_PCORE_ONLY", True)
    enable_cpu_pinning: bool = _env_bool("ROOFCHECK_CPU_PINNING", True)
    cpu_cache_capacity: int = int(os.getenv("ROOFCHECK_CPU_CACHE_CAPACITY", "16"))
    input_size: int = int(os.getenv("ROOFCHECK_INPUT_SIZE", "518"))
    max_long_edge: int = int(os.getenv("ROOFCHECK_MAX_LONG_EDGE", "1280"))
    max_queue: int = int(os.getenv("ROOFCHECK_MAX_QUEUE", "16"))
    max_upload_mb: int = int(os.getenv("ROOFCHECK_MAX_UPLOAD_MB", "25"))
    malloc_trim_every: int = int(os.getenv("ROOFCHECK_MALLOC_TRIM_EVERY", "150"))
    release_memory_idle_s: float = float(os.getenv("ROOFCHECK_RELEASE_MEMORY_IDLE_S", "300.0"))

    # Semantic Mask Extraction
    max_roof_bg_prob: float = float(os.getenv("ROOFCHECK_MAX_ROOF_BG_PROB", "0.25"))
    pixel_snow_thresh: float = float(os.getenv("ROOFCHECK_PIXEL_SNOW_THRESH", "0.55"))
    corn_heavy_pixel_thresh: float = float(os.getenv("ROOFCHECK_CORN_HEAVY_PIXEL_THRESH", "0.48"))
    corn_z2_shift: float = float(os.getenv("ROOFCHECK_CORN_Z2_SHIFT", "0.0"))
    corn_z2_seam_damp: float = float(os.getenv("ROOFCHECK_CORN_Z2_SEAM_DAMP", "0.85"))
    enable_conditional_zoom: bool = _env_bool("ROOFCHECK_ENABLE_CONDITIONAL_ZOOM", True)
    zoom_model_xml: Path | None = (
        _optional_default_path(
            "ROOFCHECK_ZOOM_MODEL_XML",
            "/models/snowclearance_v9_v4c_corn252.xml",
            "models/snowclearance_v9_v4c_corn252.xml",
        )
        or _optional_default_path(
            "ROOFCHECK_ZOOM_MODEL_XML",
            "/models/snowclearance_v9_corn252.xml",
            "models/snowclearance_v9_corn252.xml",
        )
    )
    zoom_min_roof_frac: float = float(os.getenv("ROOFCHECK_ZOOM_MIN_ROOF_FRAC", "0.002"))
    zoom_max_roof_frac: float = float(os.getenv("ROOFCHECK_ZOOM_MAX_ROOF_FRAC", "0.035"))
    zoom_beta_max: float = float(os.getenv("ROOFCHECK_ZOOM_BETA_MAX", "0.80"))
    max_viol_bg_prob: float = float(os.getenv("ROOFCHECK_MAX_VIOL_BG_PROB", "0.22"))
    min_roof_comp_frame_frac: float = float(os.getenv("ROOFCHECK_MIN_ROOF_COMP_FRAC", "0.015"))

    # Domain & Target Roof Thresholds (removed unsafe 25% CLS-OOD street-snow bypass!)
    min_roof_frac: float = float(os.getenv("ROOFCHECK_MIN_ROOF_FRAC", "0.018"))
    roof_area_gate_override_pct: float = float(os.getenv("ROOFCHECK_ROOF_GATE_OVERRIDE_PCT", "5.0"))

    # Snowbank, Panel-Bridged & Eave-Edge Thresholds (ЖНМ-2005/04)
    min_per_roof_fill: float = float(os.getenv("ROOFCHECK_MIN_PER_ROOF_FILL", "0.12"))
    min_bridged_roof_fill: float = float(os.getenv("ROOFCHECK_MIN_BRIDGED_ROOF_FILL", "0.16"))
    min_bank_frame_frac: float = float(os.getenv("ROOFCHECK_MIN_BANK_FRAME_FRAC", "0.025"))
    min_eave_rim_snow_fill: float = float(os.getenv("ROOFCHECK_MIN_EAVE_RIM_FILL", "0.20"))

    # Sub-Mask Photometric Physics & Wide-Band Oriented Seam Guard (<5cm visible-seam frost filter)
    seam_min_roof_scale_px: float = float(os.getenv("ROOFCHECK_SEAM_MIN_ROOF_SCALE_PX", "110.0"))
    seam_radon_hp_thresh: float = float(os.getenv("ROOFCHECK_SEAM_RADON_HP_THRESH", "0.38"))
    seam_r_global_thresh: float = float(os.getenv("ROOFCHECK_SEAM_R_GLOBAL_THRESH", "0.48"))
    seam_algn_blk_thresh: float = float(os.getenv("ROOFCHECK_SEAM_ALGN_BLK_THRESH", "0.45"))
    seam_fft_dir_thresh: float = float(os.getenv("ROOFCHECK_SEAM_FFT_DIR_THRESH", "0.58"))
    max_blob_green_excess: float = float(os.getenv("ROOFCHECK_MAX_BLOB_GREEN_EXCESS", "8.0"))

    # Photometric matte-dome vs blotchy frost/bare-metal breakthrough thresholds
    frost_max_matte_core_frac: float = float(os.getenv("ROOFCHECK_FROST_MAX_MATTE_FRAC", "0.22"))
    frost_min_dark_edge_break: float = float(os.getenv("ROOFCHECK_FROST_MIN_DARK_BREAK", "0.62"))
    frost_min_median_grad: float = float(os.getenv("ROOFCHECK_FROST_MIN_MED_GRAD", "11.5"))

    soft_eave_frac: float = float(os.getenv("ROOFCHECK_SOFT_EAVE_FRAC", "0.05"))
    default_use_auto_roi: bool = _env_bool("ROOFCHECK_DEFAULT_AUTO_ROI", True)

    audit_log_dir: Path | None = (
        Path(os.environ["ROOFCHECK_AUDIT_LOG_DIR"])
        if os.getenv("ROOFCHECK_AUDIT_LOG_DIR")
        else None
    )
