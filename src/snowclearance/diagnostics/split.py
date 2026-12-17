"""Train / val / test split by building/object ID (never by individual photo)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SHARES = {"test": 0.2, "val": 0.1}


def bucket(object_id: str) -> float:
    h = hashlib.sha256(object_id.encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def assign(object_id: str, frozen_test: set[str] | None = None) -> str:
    if frozen_test is not None:
        if object_id in frozen_test:
            return "test"
        b = bucket(object_id)
        return "val" if b < SHARES["val"] / (1.0 - SHARES["test"]) else "train"
    b = bucket(object_id)
    if b < SHARES["test"]:
        return "test"
    if b < SHARES["test"] + SHARES["val"]:
        return "val"
    return "train"


def build_splits(objects_dir: Path, frozen: Path | None = None) -> dict[str, list[str]]:
    frozen_test = set(json.loads(frozen.read_text(encoding="utf-8"))) if frozen and frozen.exists() else None
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for od in sorted(p for p in objects_dir.iterdir() if p.is_dir()):
        out[assign(od.name, frozen_test)].append(od.name)
    return out
