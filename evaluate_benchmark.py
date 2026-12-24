"""CLI for strict-binary RoofCheck benchmark evaluation (`good/` cleared vs. `bad/` violation)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from snowclearance.config import Config
from snowclearance.diagnostics.benchmark import evaluate_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SnowClearance on a good/bad benchmark folder or ZIP")
    parser.add_argument("benchmark", type=Path, help="Path to benchmark directory or benchmark.zip")
    parser.add_argument("--out-dir", type=Path, default=Path("eval_out/benchmark"), help="Output directory")
    parser.add_argument("--model-xml", type=Path, default=None, help="Override path to OpenVINO XML or .pt")
    parser.add_argument("--no-auto-roi", action="store_true", help="Disable colored outline / callout auto-ROI")
    parser.add_argument("--no-error-evidence", action="store_true", help="Skip rendering JPEG evidence for errors")
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap for quick smoke runs")
    args = parser.parse_args()

    cfg_kwargs: dict = {"strict_binary": True}
    if args.model_xml is not None:
        cfg_kwargs["model_xml"] = args.model_xml

    report = evaluate_benchmark(
        source=args.benchmark,
        out_dir=args.out_dir,
        cfg=Config(**cfg_kwargs),
        use_auto_roi=not args.no_auto_roi,
        save_error_evidence=not args.no_error_evidence,
        max_items=args.max_items,
    )
    m = report["metrics"]
    print(json.dumps(m, indent=2))
    print(f"Saved report -> {args.out_dir / 'benchmark_report.json'}")
    print(f"Saved predictions -> {args.out_dir / 'benchmark_predictions.csv'}")


if __name__ == "__main__":
    main()
