"""Unit tests for unified Snow + Icicle Apache-2.0 VLM triage, license guards, snow cross-audit, and CVAT packs."""
from __future__ import annotations

import ast
import csv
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
    build_independent_snow_audit_packs,
    parse_vlm_triage_response,
    run_vlm_icicle_triage,
    run_vlm_unified_triage,
)


def test_source_tree_passes_expanded_icicle_license_scan() -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    assert scan_source_tree(repo_src) == []


def test_parse_vlm_triage_response_handles_unified_snow_icicle_and_malformed() -> None:
    raw_ok = (
        '```json\n{"roof_visible": true, "is_snow_covered": true, "snow_tier_4": 3, '
        '"snow_score": 0.94, "snow_coverage_pct": 82.5, "has_eave_snow_overhang": true, '
        '"ground_only_snow_trap": false, "has_icicles": true, "icicle_score": 0.91, '
        '"has_cornice_ice": false, "cornice_ice_score": 0.1, "has_frozen_pipe": true, '
        '"frozen_pipe_score": 0.77, "hard_negative_type": "none", "viewpoint": "elevated_oblique", '
        '"confidence": 0.88, "brief_note": "Heavy snowpack on roof with hanging icicles and frozen pipe"}\n```'
    )
    out = parse_vlm_triage_response(raw_ok)
    assert out["parse_ok"] is True
    assert out["roof_visible"] is True
    assert out["is_snow_covered"] is True
    assert out["snow_tier_4"] == 3
    assert out["snow_score"] == pytest.approx(0.94)
    assert out["snow_coverage_pct"] == pytest.approx(82.5)
    assert out["has_eave_snow_overhang"] is True
    assert out["has_icicles"] is True
    assert out["hazard_score"] == pytest.approx(0.91)
    assert out["viewpoint"] == "elevated_oblique"
    assert out["hard_negative_type"] == "none"

    # Ground-only snow trap with no visible roof must never be flagged as a snow-covered roof
    trap_raw = (
        '<think>Snow on street cars only, camera faces ground</think>'
        '{"roof_visible": false, "is_snow_covered": true, "snow_tier_4": 3, '
        '"ground_only_snow_trap": true, "viewpoint": "street_upward", "confidence": 0.90,}'
    )
    trap = parse_vlm_triage_response(trap_raw)
    assert trap["parse_ok"] is True
    assert trap["is_snow_covered"] is False
    assert trap["snow_tier_4"] == 0
    assert trap["snow_coverage_pct"] == pytest.approx(0.0)

    # Thin legal <5cm frost with visible standing seams (tier_4 == 1) is compliant, not snow-covered
    frost_raw = '{"roof_visible": true, "is_snow_covered": false, "snow_tier_4": 1, "snow_score": 0.16}'
    frost = parse_vlm_triage_response(frost_raw)
    assert frost["is_snow_covered"] is False
    assert frost["snow_tier_4"] == 1

    bad = parse_vlm_triage_response("not valid json at all")
    assert bad["parse_ok"] is False
    assert bad["is_snow_covered"] is False
    assert bad["has_icicles"] is False
    assert bad["hazard_score"] == pytest.approx(0.05)


def test_run_vlm_triage_blocks_unapproved_models(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unapproved VLM model"):
        run_vlm_icicle_triage(
            image_rows=[],
            out_dir=tmp_path,
            model_id="unapproved/research-only-vlm",
        )
    with pytest.raises(ValueError, match="Unapproved VLM model"):
        run_vlm_unified_triage(
            image_rows=[],
            out_dir=tmp_path,
            model_id="unapproved/research-only-vlm",
        )


def test_build_cvat_triage_packs_is_building_disjoint_and_excludes_junk_ood(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    manifest = tmp_path / "unified_vlm_triage_manifest.jsonl"

    lines = []
    viewpoints = ("street_upward", "elevated_oblique", "cctv_far")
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
    # Add a junk_ood frame that must never enter CVAT building packs
    p_junk = img_dir / "junk_0.jpg"
    Image.fromarray(np.full((32, 32, 3), 40, dtype=np.uint8)).save(p_junk)
    lines.append(
        json.dumps(
            {
                "id": "junk_0",
                "image_path": str(p_junk),
                "building_group_id": "bldg_junk_0",
                "has_icicles": True,
                "hazard_score": 0.99,
                "viewpoint": "junk_ood",
                "confidence": 0.99,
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
    assert summary["total_triaged"] == 120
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
        assert all("junk_0" not in n for n in names)


def test_build_independent_snow_audit_packs_detects_disagreements_and_writes_csv(tmp_path: Path) -> None:
    img_dir = tmp_path / "snow_imgs"
    img_dir.mkdir()
    triage_manifest = tmp_path / "unified_vlm_triage_manifest.jsonl"
    auto_manifest = tmp_path / "auto_annotated_real_4c.jsonl"

    samples = [
        # 1) Rescued snow from auto tier_4=2 borderline
        {
            "id": "ds_rescue_1",
            "dhash": "1111111111111111",
            "source_folder": "С высотных зданий",
            "viewpoint": "elevated_oblique",
            "roof_visible": True,
            "is_snow_covered": True,
            "snow_tier_4": 3,
            "snow_tier_name": "heavy_snow_violation_ge5cm",
            "snow_score": 0.93,
            "snow_coverage_pct": 85.0,
            "has_eave_snow_overhang": True,
            "ground_only_snow_trap": False,
            "confidence": 0.91,
            "auto_tier_4": 2,
        },
        # 2) Missed snow marked bare (auto tier_4=0)
        {
            "id": "ds_missed_2",
            "dhash": "2222222222222222",
            "source_folder": "ЕЦХД",
            "viewpoint": "cctv_far",
            "roof_visible": True,
            "is_snow_covered": True,
            "snow_tier_4": 2,
            "snow_tier_name": "partial_or_borderline_snow",
            "snow_score": 0.68,
            "snow_coverage_pct": 48.0,
            "has_eave_snow_overhang": False,
            "ground_only_snow_trap": False,
            "confidence": 0.84,
            "auto_tier_4": 0,
        },
        # 3) False heavy in auto (tier_4=3) that is actually legal <5cm thin frost (tier_4=1)
        {
            "id": "ds_frost_3",
            "dhash": "3333333333333333",
            "source_folder": "По ракурсам",
            "viewpoint": "on_roof",
            "roof_visible": True,
            "is_snow_covered": False,
            "snow_tier_4": 1,
            "snow_tier_name": "thin_frost_legal_lt5cm",
            "snow_score": 0.14,
            "snow_coverage_pct": 12.0,
            "has_eave_snow_overhang": False,
            "ground_only_snow_trap": False,
            "confidence": 0.95,
            "auto_tier_4": 3,
        },
        # 4) Aligned bare roof
        {
            "id": "ds_bare_4",
            "dhash": "4444444444444444",
            "source_folder": "По ракурсам",
            "viewpoint": "on_roof",
            "roof_visible": True,
            "is_snow_covered": False,
            "snow_tier_4": 0,
            "snow_tier_name": "bare_roof",
            "snow_score": 0.02,
            "snow_coverage_pct": 0.0,
            "has_eave_snow_overhang": False,
            "ground_only_snow_trap": False,
            "confidence": 0.96,
            "auto_tier_4": 0,
        },
    ]

    t_lines, a_lines = [], []
    for s in samples:
        p = img_dir / f"{s['id']}.jpg"
        Image.fromarray(np.full((32, 32, 3), 200, dtype=np.uint8)).save(p)
        auto_t4 = s.pop("auto_tier_4")
        rec = {
            **s,
            "image_path": str(p),
            "rel_path": f"{s['source_folder']}/{p.name}",
            "building_group_id": f"grp_{s['id']}",
            "has_icicles": False,
            "has_cornice_ice": False,
            "has_frozen_pipe": False,
            "hazard_score": 0.05,
            "hard_negative_type": "none",
            "brief_note": "test note",
            "parse_ok": True,
        }
        t_lines.append(json.dumps(rec, ensure_ascii=False))
        a_lines.append(json.dumps({"id": s["id"], "dhash": s["dhash"], "tier_4": auto_t4}))

    triage_manifest.write_text("\n".join(t_lines) + "\n", encoding="utf-8")
    auto_manifest.write_text("\n".join(a_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "snow_audit"
    summary = build_independent_snow_audit_packs(
        triage_manifest_path=triage_manifest,
        out_dir=out_dir,
        existing_auto_manifest_path=auto_manifest,
        write_zips=True,
    )

    assert summary["total_triaged"] == 4
    assert summary["snow_covered_total"] == 2
    assert summary["heavy_snow_tier3_count"] == 1
    assert summary["partial_snow_tier2_count"] == 1
    assert summary["thin_frost_legal_tier1_count"] == 1
    assert summary["disagreement_counts"]["rescued_snow_from_borderline"] == 1
    assert summary["disagreement_counts"]["missed_snow_marked_clean"] == 1
    assert summary["disagreement_counts"]["false_heavy_actually_frost_or_ood"] == 1
    assert summary["disagreement_counts"]["aligned"] == 1

    csv_path = Path(summary["full_csv_table"])
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as cf:
        rows = list(csv.DictReader(cf))
    assert len(rows) == 4

    assert Path(summary["snow_covered_zip"]["zip_path"]).is_file()
    assert summary["snow_covered_zip"]["images_written"] == 2
    assert Path(summary["disagreements_zip"]["zip_path"]).is_file()
    assert summary["disagreements_zip"]["images_written"] == 3


def test_unified_colab_notebook_is_valid_json_and_compilable_python() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "RoofCheck_Unified_Snow_And_Icicle_VLM_Triage.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"{nb_path.name}#cell_{idx}")
