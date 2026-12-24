"""Selective Mixed-Precision NNCF INT8 OpenVINO Export, Beta Calibration, and SHA-256 Bundle Packaging."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .models_dpt_corn import DINOv2SmallDPTCORNWithHeads

NAMED_OUTPUTS = (
    "seg_probs_4c",
    "gate_logits",
    "cls_emb",
    "patch_tokens",
    "eave_logits",
    "roof_type_logit",
)

SELECTIVE_INT8_FP32_OPS = (
    "ScaledDotProductAttention",
    "Softmax",
    "MVN",
    "Gelu",
    "Sigmoid",
    "Subtract",
    "Multiply",
    "Divide",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_beta_calibration_kull2017(
    raw_scores: np.ndarray,
    y_binary: np.ndarray,
    c_reg: float = 0.50,
    eps: float = 1e-4,
) -> dict:
    """Fit regularized Beta Calibration (Kull et al., 2017) replacing step-function Isotonic Regression."""
    from sklearn.linear_model import LogisticRegression

    s = np.clip(np.asarray(raw_scores, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_binary, dtype=np.int32)
    X = np.stack([np.log(s), -np.log(1.0 - s)], axis=1)
    clf = LogisticRegression(C=c_reg, solver="lbfgs", max_iter=500)
    clf.fit(X, y)
    a, b = float(clf.coef_[0, 0]), float(clf.coef_[0, 1])
    c = float(clf.intercept_[0])

    def _pred(v: float) -> float:
        vc = min(max(v, eps), 1.0 - eps)
        z = a * math.log(vc) - b * math.log(1.0 - vc) + c
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))

    return {
        "type": "beta_calibration_kull2017",
        "eps": eps,
        "C": c_reg,
        "a_log_s": round(a, 6),
        "b_neg_log_1_minus_s": round(b, 6),
        "c_intercept": round(c, 6),
        "n_fit": int(len(y)),
        "p_at_005_020_050": [round(_pred(v), 4) for v in (0.05, 0.20, 0.50)],
    }


def export_selective_int8_bundle(
    model: DINOv2SmallDPTCORNWithHeads,
    calib_inputs: list[np.ndarray],
    out_dir: Path,
    input_size: int = 392,
    model_stem: str = "snowclearance_dpt_corn_392",
) -> dict:
    """Export named FP16 + Selective Mixed-Precision NNCF INT8 OpenVINO IRs and SHA-256 manifest."""
    import nncf
    import openvino as ov
    import torch

    from .models_dpt_corn import ExportableDPTCORNWrapper

    out_dir.mkdir(parents=True, exist_ok=True)
    fp16_xml = out_dir / "fp16" / f"{model_stem}.xml"
    int8_xml = out_dir / "int8" / f"{model_stem}.xml"
    fp16_xml.parent.mkdir(parents=True, exist_ok=True)
    int8_xml.parent.mkdir(parents=True, exist_ok=True)

    wrapper = ExportableDPTCORNWrapper(model.cpu().eval()).eval()
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    if hasattr(torch.jit, "trace"):
        ov_model = ov.convert_model(
            wrapper,
            example_input=dummy,
            input=[ov.PartialShape([1, 3, input_size, input_size])],
        )
    else:
        ep = torch.export.export(wrapper, (dummy,))
        ov_model = ov.convert_model(ep, input=[ov.PartialShape([1, 3, input_size, input_size])])
    ov_model.inputs[0].set_names({"pixel_values"})
    for idx, name in enumerate(NAMED_OUTPUTS):
        if idx < len(ov_model.outputs):
            ov_model.outputs[idx].set_names({name})

    ov.save_model(ov_model, str(fp16_xml), compress_to_fp16=True)

    # Dynamic NNCF IgnoredScope: protect sensitive transformer ops AND final output heads from INT8 clipping
    present_types = {op.get_type_name() for op in ov_model.get_ops()}
    keep_fp32_types = [t for t in SELECTIVE_INT8_FP32_OPS if t in present_types]
    head_op_names = [
        op.get_friendly_name()
        for op in ov_model.get_ops()
        if any(tok in op.get_friendly_name().lower() for tok in ("corn_head", "eave_head", "gate_head", "roof_type_head"))
    ]
    ignored_scope = (
        nncf.IgnoredScope(types=keep_fp32_types, names=head_op_names)
        if (keep_fp32_types or head_op_names)
        else None
    )

    cal_ds = nncf.Dataset(calib_inputs, lambda x: x)
    mt = getattr(nncf.ModelType, "TRANSFORMER", getattr(nncf.ModelType, "Transformer", None))
    q_kwargs = dict(
        model_type=mt,
        target_device=nncf.TargetDevice.CPU,
        subset_size=len(calib_inputs),
        fast_bias_correction=True,
    )
    if ignored_scope is not None:
        q_kwargs["ignored_scope"] = ignored_scope
    quantized = nncf.quantize(ov_model, cal_ds, **q_kwargs)
    ov.save_model(quantized, str(int8_xml))

    int8_bin = int8_xml.with_suffix(".bin")
    manifest = {
        "bundle_version": model_stem,
        "input_size": input_size,
        "named_outputs": list(NAMED_OUTPUTS),
        "fp32_protected_ops": keep_fp32_types,
        "artifacts": {
            "model_xml": {"filename": int8_xml.name, "sha256": _sha256(int8_xml)},
            "model_bin": {"filename": int8_bin.name, "sha256": _sha256(int8_bin)},
        },
    }
    manifest_path = out_dir / "bundle_manifest.sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"fp16_xml": str(fp16_xml), "int8_xml": str(int8_xml), "manifest": str(manifest_path)}


def measure_corn_int8_fp16_drift(
    fp16_xml: Path | str,
    int8_xml: Path | str,
    sample_inputs: list[np.ndarray],
) -> dict:
    """Measure per-class argmax IoU agreement and max prob L1 drift between FP16 and INT8 CORN models."""
    import openvino as ov

    core = ov.Core()
    req_fp16 = core.compile_model(core.read_model(str(fp16_xml)), "CPU").create_infer_request()
    req_int8 = core.compile_model(core.read_model(str(int8_xml)), "CPU").create_infer_request()

    inter = np.zeros(4, dtype=np.float64)
    union = np.zeros(4, dtype=np.float64)
    abs_diffs: list[float] = []
    for x in sample_inputs:
        out_f = list(req_fp16.infer({0: x}, share_inputs=False, share_outputs=False).values())[0]
        out_q = list(req_int8.infer({0: x}, share_inputs=False, share_outputs=False).values())[0]
        pf = np.asarray(out_f, dtype=np.float32)[0]
        pq = np.asarray(out_q, dtype=np.float32)[0]
        abs_diffs.append(float(np.abs(pf - pq).mean()))
        af = pf.argmax(axis=0)
        aq = pq.argmax(axis=0)
        for c in range(4):
            inter[c] += float(((af == c) & (aq == c)).sum())
            union[c] += float(((af == c) | (aq == c)).sum())

    names = ("bg", "bare", "frost", "heavy")
    ious = {
        names[c]: (round(float(inter[c] / union[c]), 4) if union[c] > 0 else 1.0)
        for c in range(4)
    }
    frost_heavy_min_iou = min(ious["frost"], ious["heavy"])
    return {
        "n_samples": len(sample_inputs),
        "class_iou_agreement": ious,
        "frost_heavy_min_iou": frost_heavy_min_iou,
        "frost_heavy_max_drift": round(1.0 - frost_heavy_min_iou, 4),
        "mean_prob_l1": round(float(np.mean(abs_diffs)) if abs_diffs else 0.0, 5),
    }
