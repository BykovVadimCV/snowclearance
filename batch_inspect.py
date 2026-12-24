"""Batch folder inspection CLI producing results.csv, details.jsonl, and annotated evidence JPEGs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from snowclearance.config import Config
from snowclearance.inference.engine import RoofCheckEngine

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-inspect a folder of roof/facade photos under ЖНМ-2005/04")
    parser.add_argument("input_dir", type=Path, help="Folder containing input photos")
    parser.add_argument("--out-dir", type=Path, default=Path("inspection_out"), help="Output directory")
    parser.add_argument("--model-xml", type=Path, default=None, help="Optional override path to OpenVINO .xml or .pt")
    parser.add_argument("--no-auto-roi", action="store_true", help="Disable colored outline & callout auto-routing")
    parser.add_argument("--no-evidence", action="store_true", help="Skip writing annotated evidence JPEGs")
    parser.add_argument("--strict-binary", action="store_true", default=True, help="Force binary verdict codes (default: enabled)")
    parser.add_argument("--allow-ood", action="store_true", help="Allow needs_human_review / rejected_ood verdicts")
    args = parser.parse_args()

    cfg_kwargs: dict = {"strict_binary": False if args.allow_ood else args.strict_binary}
    if args.model_xml is not None:
        cfg_kwargs["model_xml"] = args.model_xml
    engine = RoofCheckEngine(Config(**cfg_kwargs))

    images = sorted(p for p in args.input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"No images found under {args.input_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ev_dir = args.out_dir / "evidence"
    if not args.no_evidence:
        ev_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    jsonl_path = args.out_dir / "details.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as jf:
        for idx, img_path in enumerate(images, start=1):
            verdict, jpeg = engine.inspect(
                img_path.read_bytes(),
                use_auto_roi=not args.no_auto_roi,
                return_visual=not args.no_evidence,
            )
            rel = str(img_path.relative_to(args.input_dir))
            rec = {"index": idx, "file": rel, **verdict}
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rows.append(
                {
                    "index": idx,
                    "file": rel,
                    "verdict_code": verdict["verdict_code"],
                    "decision_confidence": verdict.get("decision_confidence"),
                    "roof_area_pct": verdict.get("roof_area_pct"),
                    "snow_area_on_roof_pct": verdict.get("snow_area_on_roof_pct"),
                    "frost_area_on_roof_pct": verdict.get("thin_frost_on_roof_pct", 0.0),
                    "icicle_count": len(verdict.get("icicle_boxes_xyxy") or []),
                    "callout_count": len(verdict.get("inspector_callout_boxes_xyxy") or []),
                    "viewpoint_bucket": verdict.get("viewpoint"),
                    "roof_verifier_active": verdict.get("roof_verifier_active", False),
                    "ground_veto_removed_pct": verdict.get("ground_veto_removed_pct", 0.0),
                }
            )
            if jpeg and not args.no_evidence:
                (ev_dir / f"{idx:05d}_{img_path.stem}.jpg").write_bytes(jpeg)
            print(f"[{idx}/{len(images)}] {rel} -> {verdict['verdict_code']} (roof={verdict.get('roof_area_pct', 0):.1f}%, snow={verdict.get('snow_area_on_roof_pct', 0):.1f}%)")

    csv_path = args.out_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done: {len(rows)} images -> {csv_path} & {jsonl_path}")


if __name__ == "__main__":
    main()
