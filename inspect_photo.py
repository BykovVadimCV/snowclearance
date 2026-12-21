"""Run single-image Moscow-Code snow & icicle inspection from the command line."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from snowclearance.config import Config
from snowclearance.inference.engine import RoofCheckEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a roof/facade photo under Moscow Code ЖНМ-2005/04")
    parser.add_argument("photo", type=Path, help="Input JPG/PNG/WebP image path")
    parser.add_argument("--evidence", type=Path, default=None, help="Optional output annotated Russian JPEG path")
    parser.add_argument("--no-auto-roi", action="store_true", help="Disable colored outline & callout auto-routing")
    parser.add_argument("--roof-type", choices=("hard", "soft"), default="hard", help="Roof coating type")
    parser.add_argument("--strict-binary", action="store_true", default=True, help="Force binary verdict codes (default: enabled)")
    parser.add_argument("--allow-ood", action="store_true", help="Allow needs_human_review / rejected_ood verdicts")
    args = parser.parse_args()

    cfg = Config(strict_binary=False if args.allow_ood else args.strict_binary)
    engine = RoofCheckEngine(cfg)
    verdict, jpeg = engine.inspect(
        args.photo.read_bytes(),
        roof_type=args.roof_type,
        use_auto_roi=not args.no_auto_roi,
        return_visual=bool(args.evidence),
    )
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    if jpeg and args.evidence:
        args.evidence.write_bytes(jpeg)


if __name__ == "__main__":
    main()
