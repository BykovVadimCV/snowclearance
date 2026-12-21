"""Unit tests for Phase A Apache-2.0 VLM icicle triage, license guards, and leakage-free CVAT packs."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from snowclearance.diagnostics.check_licenses import scan_source_tree
from snowclearance.training.icicle_triage import (
    CVAT_LABEL_SCHEMA,
    build_cvat_triage_packs,
    parse_vlm_triage_response,
    run_vlm_icicle_triage,
)


def test_source_tree_passes_expanded_icicle_license_scan() -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    assert scan_source_tree(repo_src) == []


def test_parse_vlm_triage_response_handles_clean_markdown_and_malformed() -> None:
    raw_ok = (
        '```json\n{"has_icicles": true, "icicle_score": 0.91, "has_cornice_ice": false, '
        '"cornice_ice_score": 0.1, "has_frozen_pipe": true, "frozen_pipe_score": 0.77, '
        '"hard_negative_type": "none", "viewpoint": "street_upward", "confidence": 0.88, '
        '"brief_note": "Large icicles hanging along eave and frozen drainpipe"}\n```'
    )
    out = parse_vlm_triage_response(raw_ok)
    assert out["parse_ok"] is True
    assert out["has_icicles"] is True
    assert out["hazard_score"] == pytest.approx(0.91)
    assert out["viewpoint"] == "street_upward"
    assert out["hard_negative_type"] == "none"

    bad = parse_vlm_triage_response("not valid json at all")
    assert bad["parse_ok"] is False
    assert bad["has_icicles"] is False
    assert bad["hazard_score"] == pytest.approx(0.05)


def test_run_vlm_icicle_triage_blocks_unapproved_models(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unapproved VLM model"):
        run_vlm_icicle_triage(
            image_rows=[],
            out_dir=tmp_path,
            model_id="unapproved/research-only-vlm",
        )


def test_build_cvat_triage_packs_is_building_disjoint_and_valid_zip(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    manifest = tmp_path / "vlm_triage_manifest.jsonl"

    lines = []
    viewpoints = ("street_upward", "elevated_oblique", "cctv_far")
    # 30 positive buildings + 30 hard-negative buildings (2 photos per building)
    for b_idx in range(30):
        vp = viewpoints[b_idx % len(viewpoints)]
        for k in range(2):
            p = img_dir / f"pos_{b_idx}_{k}.jpg"
            Image.fromarray(np.full((32, 32, 3), 180, dtype=np.uint8)).save(p)
            lines.append(
                json.dumps(
                    {
                        "id": f"pos_{b_idx}_{k}",
                        "image_path": str(p),
                        "building_group_id": f"bldg_pos_{b_idx}",
                        "has_icicles": True,
                        "icicle_score": round(0.95 - 0.01 * b_idx, 3),
                        "has_cornice_ice": False,
                        "cornice_ice_score": 0.1,
                        "has_frozen_pipe": False,
                        "frozen_pipe_score": 0.05,
                        "hazard_score": round(0.95 - 0.01 * b_idx, 3),
                        "hard_negative_type": "none",
                        "viewpoint": vp,
                        "confidence": 0.9,
                        "parse_ok": True,
                    }
                )
            )
    for b_idx in range(30):
        vp = viewpoints[b_idx % len(viewpoints)]
        for k in range(2):
            p = img_dir / f"neg_{b_idx}_{k}.jpg"
            Image.fromarray(np.full((32, 32, 3), 90, dtype=np.uint8)).save(p)
            lines.append(
                json.dumps(
                    {
                        "id": f"neg_{b_idx}_{k}",
                        "image_path": str(p),
                        "building_group_id": f"bldg_neg_{b_idx}",
                        "has_icicles": False,
                        "icicle_score": 0.02,
                        "has_cornice_ice": False,
                        "cornice_ice_score": 0.01,
                        "has_frozen_pipe": False,
                        "frozen_pipe_score": 0.02,
                        "hazard_score": 0.02,
                        "hard_negative_type": "bare_drainpipe",
                        "viewpoint": vp,
                        "confidence": 0.92,
                        "parse_ok": True,
                    }
                )
            )
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = build_cvat_triage_packs(
        triage_manifest_path=manifest,
        out_dir=tmp_path / "packs",
        blind_pos=10,
        blind_neg=10,
        train_pos=18,
        train_neg=18,
        write_zips=True,
    )
    assert summary["group_overlap"] == 0
    assert summary["blind_test_pos"] == 10
    assert summary["blind_test_neg"] == 10
    assert summary["train_cvat_pos"] == 18
    assert summary["train_cvat_neg"] == 18

    blind_zip = Path(summary["blind_zip"]["zip_path"])
    assert blind_zip.is_file()
    with zipfile.ZipFile(blind_zip) as zf:
        names = set(zf.namelist())
        assert "cvat_blind_test_300/cvat_labels_schema.json" in names
        assert "cvat_blind_test_300/manifest.jsonl" in names
        schema = json.loads(zf.read("cvat_blind_test_300/cvat_labels_schema.json"))
        assert len(schema) == len(CVAT_LABEL_SCHEMA)
