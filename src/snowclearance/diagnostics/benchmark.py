"""Strict-binary benchmark evaluator for RoofCheck / SnowClearance (`good/` cleared vs. `bad/` violation)."""
from __future__ import annotations

import csv
import json
import math
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np

from ..config import Config
from ..inference.engine import RoofCheckEngine

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def discover_benchmark_items(source: Path) -> list[dict]:
    """Load `(id, label, split_dir, bytes_loader)` from a directory or `.zip` containing `good/` and `bad/`.

    Conventions:
      - `good/` -> `y = 0` (cleared / compliant roof)
      - `bad/`  -> `y = 1` (violation: heavy snow and/or icicles)
    Ignores macOS `__MACOSX/` metadata folders and `._*` AppleDouble files.
    """
    source = Path(source)
    items: list[dict] = []

    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as z:
            for member in sorted(z.namelist()):
                if member.endswith("/"):
                    continue
                parts = [p for p in Path(member).parts if p]
                if any(p == "__MACOSX" or p.startswith(".") for p in parts):
                    continue
                if Path(member).suffix.lower() not in IMAGE_EXTS:
                    continue
                lower_parts = [p.lower() for p in parts[:-1]]
                if "good" in lower_parts:
                    label, grp = 0, "good"
                elif "bad" in lower_parts:
                    label, grp = 1, "bad"
                else:
                    continue
                items.append(
                    {
                        "id": Path(member).name,
                        "rel_path": member,
                        "group": grp,
                        "label": label,
                        "source_zip": str(source),
                    }
                )
        return items

    if not source.is_dir():
        raise FileNotFoundError(f"Benchmark path not found: {source}")

    for p in sorted(source.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(source)
        if any(part == "__MACOSX" or part.startswith(".") for part in rel.parts):
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        lower_parts = [part.lower() for part in rel.parts[:-1]]
        if "good" in lower_parts:
            label, grp = 0, "good"
        elif "bad" in lower_parts:
            label, grp = 1, "bad"
        else:
            continue
        items.append(
            {
                "id": p.name,
                "rel_path": rel.as_posix(),
                "group": grp,
                "label": label,
                "file_path": str(p),
            }
        )
    return items


def _read_item_bytes(item: dict, zf: zipfile.ZipFile | None) -> bytes:
    if zf is not None:
        return zf.read(item["rel_path"])
    return Path(item["file_path"]).read_bytes()


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[pos].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return None
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / float(n_pos)
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def _ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    if len(y_true) == 0:
        return 0.0
    bins = np.minimum((np.clip(y_prob, 0.0, 1.0) * n_bins).astype(int), n_bins - 1)
    total = float(len(y_true))
    err = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            err += abs(float(y_prob[mask].mean()) - float(y_true[mask].mean())) * (float(mask.sum()) / total)
    return float(err)


def compute_binary_metrics(rows: Iterable[dict]) -> dict:
    """Compute strict-binary classification and calibration metrics from evaluated rows."""
    rows_list = list(rows)
    if not rows_list:
        raise ValueError("No benchmark rows to score.")

    y_true = np.asarray([int(r["label"]) for r in rows_list], dtype=np.int32)
    y_pred = np.asarray([1 if r["is_violation"] else 0 for r in rows_list], dtype=np.int32)
    y_prob = np.asarray([float(np.clip(r["violation_prob"], 0.0, 1.0)) for r in rows_list], dtype=np.float64)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    n = len(rows_list)

    accuracy = (tp + tn) / max(n, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-12)
    balanced_acc = 0.5 * (recall + specificity)
    brier = float(np.mean((y_prob - y_true) ** 2))
    ece = _ece(y_true, y_prob, n_bins=10)
    roc = _roc_auc(y_true, y_prob)
    pr = _pr_auc(y_true, y_prob)

    # Sharpness diagnostics: confidence on correct vs wrong decisions
    conf = np.where(y_pred == 1, y_prob, 1.0 - y_prob)
    correct = y_pred == y_true
    mean_conf_correct = float(conf[correct].mean()) if correct.any() else 0.0
    mean_conf_wrong = float(conf[~correct].mean()) if (~correct).any() else 0.0

    # Breakdown by verdict code and failure reasons
    verdict_counts: dict[str, int] = {}
    for r in rows_list:
        vc = str(r["verdict_code"])
        verdict_counts[vc] = verdict_counts.get(vc, 0) + 1

    return {
        "n_total": n,
        "n_good_cleared": int((y_true == 0).sum()),
        "n_bad_violation": int((y_true == 1).sum()),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "violation_precision": round(precision, 4),
        "violation_recall": round(recall, 4),
        "cleared_specificity": round(specificity, 4),
        "false_violation_rate": round(1.0 - specificity, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc, 4) if roc is not None else None,
        "pr_auc": round(pr, 4) if pr is not None else None,
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "mean_conf_correct": round(mean_conf_correct, 4),
        "mean_conf_wrong": round(mean_conf_wrong, 4),
        "verdict_counts": verdict_counts,
        "mean_total_ms": round(float(np.mean([float(r.get("total_ms", 0.0)) for r in rows_list])), 1),
    }


def evaluate_benchmark(
    source: Path,
    out_dir: Path,
    cfg: Config | None = None,
    engine: RoofCheckEngine | None = None,
    use_auto_roi: bool = True,
    save_error_evidence: bool = True,
    max_items: int | None = None,
) -> dict:
    """Run strict-binary evaluation over a `good/` + `bad/` benchmark archive or directory."""
    items = discover_benchmark_items(source)
    if max_items is not None:
        items = items[:max_items]
    if not items:
        raise ValueError(f"No good/ or bad/ images discovered in {source}")

    if engine is None:
        cfg = cfg or Config(strict_binary=True)
        engine = RoofCheckEngine(cfg)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    err_dir = out_dir / "errors"
    if save_error_evidence:
        (err_dir / "fp_good_called_bad").mkdir(parents=True, exist_ok=True)
        (err_dir / "fn_bad_called_good").mkdir(parents=True, exist_ok=True)

    zf = zipfile.ZipFile(source) if (Path(source).is_file() and Path(source).suffix.lower() == ".zip") else None
    rows: list[dict] = []
    try:
        for idx, item in enumerate(items, start=1):
            raw_bytes = _read_item_bytes(item, zf)
            verdict, vis_bytes = engine.inspect(
                raw_bytes=raw_bytes,
                use_auto_roi=use_auto_roi,
                return_visual=save_error_evidence,
            )
            is_viol = bool(verdict["is_violation"])
            # Consistent calibrated violation probability in [0, 1] for AUC/Brier/ECE
            if verdict["verdict_code"] == "violation_icicle":
                viol_prob = float(verdict["decision_confidence"])
            else:
                viol_prob = float(verdict["calibrated_snow_prob"])
                if is_viol and viol_prob < 0.5:
                    viol_prob = float(verdict["decision_confidence"])
                elif (not is_viol) and viol_prob >= 0.5:
                    viol_prob = float(1.0 - verdict["decision_confidence"])

            sm = verdict.get("shape_metrics") or {}
            diag = verdict.get("judge_diagnostics") or {}
            row = {
                "index": idx,
                "id": item["id"],
                "rel_path": item["rel_path"],
                "group": item["group"],
                "label": item["label"],
                "pred_label": 1 if is_viol else 0,
                "correct": int((1 if is_viol else 0) == item["label"]),
                "is_violation": is_viol,
                "verdict_code": verdict["verdict_code"],
                "violation_prob": round(float(np.clip(viol_prob, 0.0, 1.0)), 4),
                "decision_confidence": verdict["decision_confidence"],
                "raw_snow_score": verdict["raw_snow_score"],
                "roof_area_pct": verdict["roof_area_pct"],
                "snow_area_on_roof_pct": verdict["snow_area_on_roof_pct"],
                "thin_frost_on_roof_pct": verdict.get("thin_frost_on_roof_pct", 0.0),
                "bridged_panel_snow_pct": verdict.get("bridged_panel_snow_pct", 0.0),
                "largest_snow_patch_pct": verdict.get("largest_snow_patch_pct", 0.0),
                "matte_dome_in_snow": sm.get("matte_dome_in_snow", 0.0),
                "dark_or_edge_break": sm.get("dark_or_edge_break", 0.0),
                "snow_grad_med": sm.get("snow_grad_med", 0.0),
                "eave_matte_fill": sm.get("eave_matte_fill", 0.0),
                "icicles_detected": verdict["icicles_detected"],
                "viewpoint": verdict["viewpoint"],
                "roi_source": verdict["roi_source"],
                "roof_verifier_active": verdict.get("roof_verifier_active", False),
                "ground_veto_removed_pct": verdict.get("ground_veto_removed_pct", 0.0),
                "fails": ";".join(diag.get("fails") or []),
                "total_ms": (verdict.get("timing_ms") or {}).get("total_ms", 0.0),
            }
            rows.append(row)

            if save_error_evidence and vis_bytes and row["correct"] == 0:
                sub = "fp_good_called_bad" if item["label"] == 0 else "fn_bad_called_good"
                (err_dir / sub / f"{Path(item['id']).stem}.jpg").write_bytes(vis_bytes)
    finally:
        if zf is not None:
            zf.close()

    metrics = compute_binary_metrics(rows)
    fps = sorted([r for r in rows if r["label"] == 0 and r["pred_label"] == 1], key=lambda x: -x["violation_prob"])
    fns = sorted([r for r in rows if r["label"] == 1 and r["pred_label"] == 0], key=lambda x: x["violation_prob"])

    report = {
        "benchmark_source": str(source),
        "model_version": engine.cfg.model_version,
        "model_xml": str(engine.cfg.model_xml.name),
        "strict_binary": bool(engine.cfg.strict_binary),
        "roof_verifier_loaded": bool(getattr(engine, "roof_verifier", None) is not None),
        "ground_filter_loaded": bool(getattr(engine, "ground_filter", None) is not None),
        "metrics": metrics,
        "top_false_positives": [
            {k: r[k] for k in ("id", "verdict_code", "violation_prob", "roof_area_pct", "snow_area_on_roof_pct", "thin_frost_on_roof_pct", "matte_dome_in_snow", "icicles_detected", "fails")}
            for r in fps[:15]
        ],
        "top_false_negatives": [
            {k: r[k] for k in ("id", "verdict_code", "violation_prob", "roof_area_pct", "snow_area_on_roof_pct", "thin_frost_on_roof_pct", "matte_dome_in_snow", "icicles_detected", "fails")}
            for r in fns[:15]
        ],
    }

    csv_path = out_dir / "benchmark_predictions.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    (out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
