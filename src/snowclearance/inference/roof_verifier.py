"""Geometry-aware fused roof verifier (DINOv2 tokens + Depth Anything V2 Small) & token ground veto.

Ports the private research branch's roof verifier (`fusion.py` / `pipeline.py`) and zero-extra-backbone
DINOv2 patch-token ground filter (`token_filter.py`) into the main `snowclearance` CPU inference stack:
  1) `DepthAnythingV2Runner`: runs Apache-2.0 `Depth Anything V2 Small` (`294x294`) on CPU (ONNX Runtime
     or OpenVINO) to produce normalized relative inverse depth in `[0, 1]`.
  2) `FusedRoofVerifier`: fuses `v8.2` CORN roof logit (`1 - p_bg`) with two linear verifiers over frozen
     `28x28` DINOv2 patch tokens + 11 inverse-depth/planarity/RGB features (`interior` & boundary `edge`)
     via constrained logistic regression with a mutual-background veto.
  3) `TokenGroundFilter`: runs a lightweight OpenVINO CPU ground/parking-lot veto head on `28x28` DINOv2
     patch tokens (auto-supporting both legacy `1152-D` `[tok, local_9x9, global_mean]` and upgraded
     `775-D` / `1159-D` depth-augmented heads exported by Retraining Notebook 01).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEPTH_FEAT_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x.astype(np.float32), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float32), 1e-3, 1.0 - 1e-3)
    return np.log(pc / (1.0 - pc))


def _blur(a: np.ndarray, k: int) -> np.ndarray:
    return cv2.blur(a, (k, k))


def extract_depth_rgb_features(
    rgb_392: np.ndarray,
    depth_map: np.ndarray,
    seg_probs_4c: np.ndarray,
    patch_tokens: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(tokens_28x28x384, dense_feats_392x392x13)` matching private `pipeline.py::features`."""
    d = cv2.resize(depth_map.astype(np.float32), (392, 392), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(rgb_392, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Resize seg_probs_4c to 392x392 if needed
    if seg_probs_4c.shape[1:] != (392, 392):
        s = np.stack(
            [cv2.resize(seg_probs_4c[c].astype(np.float32), (392, 392), interpolation=cv2.INTER_LINEAR) for c in range(4)],
            axis=0,
        )
    else:
        s = seg_probs_4c.astype(np.float32)

    tok = np.moveaxis(patch_tokens.astype(np.float32), 0, 2)  # (Gh, Gw, 384)
    if tok.shape[:2] != (28, 28):
        tok = cv2.resize(tok, (28, 28), interpolation=cv2.INTER_LINEAR)
    tok = tok / np.maximum(np.linalg.norm(tok, axis=-1, keepdims=True), 1e-5)

    d_below = np.vstack([d[25:], np.repeat(d[-1:], 25, axis=0)])
    geom = [
        d,
        d - _blur(d, 51),
        np.abs(d - _blur(d, 17)),
        _blur(d, 15) - _blur(d, 85),
        np.gradient(_blur(d, 17), axis=0).astype(np.float32) * 40.0,
        np.abs(np.gradient(d, axis=1)).astype(np.float32) * 40.0,
        d - d_below,
        gray,
        _blur(gray, 17),
        _blur(np.abs(gray - _blur(gray, 7)), 19),
        np.ptp(rgb_392, axis=2).astype(np.float32) / 255.0,
    ]
    roof = 1.0 - s[0]
    snow = s[2] + s[3]
    dense = np.stack(geom + [snow, roof], axis=-1).astype(np.float32)  # (392, 392, 13)
    return tok, dense


def load_linear_heads_npz(path: Path) -> dict[str, tuple[np.ndarray, float]]:
    """Load `pipeline.py` saved `.npz` linear heads `{name: (weight_vec, bias_scalar)}`."""
    with np.load(path) as z:
        out: dict[str, tuple[np.ndarray, float]] = {}
        for k in z.files:
            if k.endswith("0"):
                stem = k[:-1]
                b_key = f"{stem}1"
                if b_key in z.files:
                    out[stem] = (np.asarray(z[k], dtype=np.float32), float(np.asarray(z[b_key]).item()))
        return out


class DepthAnythingV2Runner:
    """CPU runner for Apache-2.0 Depth Anything V2 Small (`294x294` ONNX or OpenVINO IR)."""

    def __init__(self, model_path: Path, threads: int = 3, input_size: int = 294):
        self.model_path = Path(model_path)
        self.input_size = int(input_size)
        self.backend = "none"
        self._ort_session = None
        self._ov_req = None

        if not self.model_path.is_file():
            raise FileNotFoundError(f"Depth model not found: {self.model_path}")

        if self.model_path.suffix.lower() == ".onnx":
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = max(1, int(threads))
                self._ort_session = ort.InferenceSession(
                    str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._input_name = self._ort_session.get_inputs()[0].name
                self.backend = "onnxruntime"
                return
            except Exception:
                pass

        import openvino as ov

        core = ov.Core()
        ov_model = core.read_model(str(self.model_path))
        ov_model.reshape({ov_model.inputs[0]: [1, 3, self.input_size, self.input_size]})
        compiled = core.compile_model(
            ov_model,
            "CPU",
            {"INFERENCE_NUM_THREADS": max(1, int(threads)), "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": "1"},
        )
        self._ov_req = compiled.create_infer_request()
        self.backend = "openvino"

    def predict(self, rgb_pil: Image.Image) -> np.ndarray:
        """Return `[0, 1]` percentile-normalized relative inverse depth `(H_d, W_d)` float32."""
        arr = (
            np.asarray(
                rgb_pil.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
        inp = np.transpose((arr - MEAN) / STD, (2, 0, 1))[None, ...].copy()
        if self.backend == "onnxruntime" and self._ort_session is not None:
            raw = self._ort_session.run(None, {self._input_name: inp})[0][0]
        else:
            raw = next(iter(self._ov_req.infer({0: inp}, share_inputs=False, share_outputs=False).values()))[0]
        if raw.ndim == 3:
            raw = raw[0]
        lo, hi = np.percentile(raw, [2.0, 98.0])
        return np.clip((raw - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0).astype(np.float32)


class FusedRoofVerifier:
    """Fuses `v8.2` roof logit + frozen DINOv2 patch tokens + Depth Anything V2 Small cues."""

    def __init__(
        self,
        interior_npz: Path,
        edge_npz: Path,
        fusion_npy: Path,
        depth_runner: DepthAnythingV2Runner | None = None,
    ):
        self.interior = load_linear_heads_npz(Path(interior_npz))
        self.edge = load_linear_heads_npz(Path(edge_npz))
        self.fusion_w = np.asarray(np.load(Path(fusion_npy)), dtype=np.float32).reshape(-1)
        if self.fusion_w.size != 4:
            raise ValueError(f"Expected 4 fusion weights [w_v82, w_int, w_edge, bias], got {self.fusion_w.shape}")
        self.depth_runner = depth_runner

    def _eval_depth_head(
        self,
        heads: dict[str, tuple[np.ndarray, float]],
        tok: np.ndarray,
        dense: np.ndarray,
    ) -> np.ndarray:
        w, b = heads["depth"]
        tok_part = cv2.resize(tok @ w[:384], (392, 392), interpolation=cv2.INTER_LINEAR)
        feat_part = dense[:, :, list(DEPTH_FEAT_INDICES)] @ w[384:]
        return _sigmoid(tok_part + feat_part + b)

    def predict_roof_prob(
        self,
        rgb_392: np.ndarray,
        depth_map: np.ndarray,
        seg_probs_4c: np.ndarray,
        patch_tokens: np.ndarray,
    ) -> np.ndarray:
        """Compute fused roof probability `(392, 392)` float32 with mutual-background veto."""
        tok, dense = extract_depth_rgb_features(rgb_392, depth_map, seg_probs_4c, patch_tokens)
        p_v82 = np.clip(dense[:, :, 12], 0.0, 1.0)
        p_int = self._eval_depth_head(self.interior, tok, dense)
        p_edge = self._eval_depth_head(self.edge, tok, dense)

        z = np.stack([_logit(p_v82), _logit(p_int), _logit(p_edge)], axis=-1)  # (392, 392, 3)
        q = _sigmoid(z @ self.fusion_w[:3] + float(self.fusion_w[3]))
        # Mutual-background veto: never expand roof where BOTH v8.2 and parking-aware edge vote background
        fused = np.where((z[:, :, 0] < 0.0) & (z[:, :, 2] < 0.0), np.minimum(q, 0.49), q)
        return fused.astype(np.float32)


class TokenGroundFilter:
    """OpenVINO CPU ground/parking-lot veto operating on `28x28` DINOv2 patch tokens (+ optional depth)."""

    def __init__(self, model_xml: Path, threads: int = 2):
        import openvino as ov

        self.model_xml = Path(model_xml)
        if not self.model_xml.is_file():
            raise FileNotFoundError(f"Ground veto OpenVINO XML not found: {self.model_xml}")

        core = ov.Core()
        ov_model = core.read_model(str(self.model_xml))
        pshape = ov_model.inputs[0].partial_shape
        self.feature_dim = int(pshape[-1].get_length()) if pshape[-1].is_static else 1152
        self.compiled = core.compile_model(
            ov_model,
            "CPU",
            {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": max(1, int(threads))},
        )
        self.req = self.compiled.create_infer_request()

    @staticmethod
    def build_token_features(
        patch_tokens: np.ndarray,
        feature_dim: int,
        depth_map: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build `(784, D)` patch features matching either legacy `1152-D` or depth-aware `776-D` heads."""
        x = patch_tokens.astype(np.float32).transpose(1, 2, 0).copy()  # (Gh, Gw, 384)
        if x.shape[:2] != (28, 28):
            x = cv2.resize(x, (28, 28), interpolation=cv2.INTER_LINEAR)
        x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
        ctx = np.concatenate([cv2.blur(t, (9, 9)) for t in np.split(x, 4, axis=2)], axis=2)

        if feature_dim == 1152:
            # Legacy token_filter.py contract: [token (384), 9x9 local context (384), global frame mean (384)]
            gmean = np.broadcast_to(x.mean(axis=(0, 1)), x.shape)
            return np.concatenate([x, ctx, gmean], axis=2).reshape(784, 1152).astype(np.float32)

        # Upgraded domain-robust contract (Retraining Notebook 01):
        # drops global frame mean (which caused COCO->Moscow shift) and appends 8 normalized spatial/depth cues
        yy, xx = np.mgrid[0:28, 0:28].astype(np.float32) / 27.0
        if depth_map is not None:
            d28 = cv2.resize(depth_map.astype(np.float32), (28, 28), interpolation=cv2.INTER_AREA)
            d_loc = d28 - cv2.blur(d28, (5, 5))
            d_broad = d28 - cv2.blur(d28, (11, 11))
            d_gy = np.gradient(d28, axis=0).astype(np.float32)
            d_gx = np.abs(np.gradient(d28, axis=1)).astype(np.float32)
            d_below = d28 - np.vstack([d28[2:], np.repeat(d28[-1:], 2, axis=0)])
            d_above = d28 - np.vstack([np.repeat(d28[:1], 2, axis=0), d28[:-2]])
        else:
            d28 = d_loc = d_broad = d_gy = d_gx = d_below = d_above = np.zeros((28, 28), dtype=np.float32)

        geom8 = np.stack([d28, d_loc, d_broad, d_gy, d_gx, d_below, d_above, yy], axis=-1).astype(np.float32)
        if feature_dim == 776:
            return np.concatenate([x, ctx, geom8], axis=2).reshape(784, 776).astype(np.float32)
        if feature_dim == 768:
            return np.concatenate([x, ctx], axis=2).reshape(784, 768).astype(np.float32)
        if feature_dim == 1160:
            gmean = np.broadcast_to(x.mean(axis=(0, 1)), x.shape)
            return np.concatenate([x, ctx, gmean, geom8], axis=2).reshape(784, 1160).astype(np.float32)
        raise ValueError(f"Unsupported ground veto feature_dim={feature_dim}")

    def predict_ground_prob(
        self,
        patch_tokens: np.ndarray,
        depth_map: np.ndarray | None = None,
        out_wh: tuple[int, int] = (392, 392),
    ) -> np.ndarray:
        """Return `(H, W)` float32 ground/parking-lot probability map in `[0, 1]`."""
        feats = self.build_token_features(patch_tokens, self.feature_dim, depth_map=depth_map)
        out = next(iter(self.req.infer({0: feats}, share_inputs=False, share_outputs=False).values()))
        grid = np.asarray(out, dtype=np.float32).reshape(28, 28)
        return cv2.resize(grid, out_wh, interpolation=cv2.INTER_LINEAR).astype(np.float32)


def refine_4class_probs_with_roof_and_ground(
    probs_4c: np.ndarray,
    fused_roof_prob: np.ndarray | None = None,
    ground_prob: np.ndarray | None = None,
    ground_veto_thresh: float = 0.85,
) -> tuple[np.ndarray, float]:
    """Re-project `(4, H, W)` probabilities onto refined roof support & apply ground veto.

    Preserves the conditional on-roof `[bare, frost, heavy]` ratios while replacing `P(roof) = 1 - p_bg`
    with `fused_roof_prob` and suppressing off-roof ground/parking snow where `ground_prob >= ground_veto_thresh`.
    Returns `(refined_probs_4c, removed_visible_snow_frame_frac)`.
    """
    h, w = probs_4c.shape[1:]
    p_bg = probs_4c[0].astype(np.float32)
    p_roof_orig = np.clip(1.0 - p_bg, 0.0, 1.0)
    denom = np.maximum(p_roof_orig, 1e-6)
    c_bare = np.clip(probs_4c[1] / denom, 0.0, 1.0)
    c_frost = np.clip(probs_4c[2] / denom, 0.0, 1.0)
    c_heavy = np.clip(probs_4c[3] / denom, 0.0, 1.0)
    c_sum = np.maximum(c_bare + c_frost + c_heavy, 1e-6)
    c_bare, c_frost, c_heavy = c_bare / c_sum, c_frost / c_sum, c_heavy / c_sum

    if fused_roof_prob is not None:
        p_roof = (
            cv2.resize(fused_roof_prob.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            if fused_roof_prob.shape != (h, w)
            else fused_roof_prob.astype(np.float32)
        )
        p_roof = np.clip(p_roof, 0.0, 1.0)
    else:
        p_roof = p_roof_orig.copy()

    removed_frac = 0.0
    if ground_prob is not None:
        gp = (
            cv2.resize(ground_prob.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            if ground_prob.shape != (h, w)
            else ground_prob.astype(np.float32)
        )
        # Never veto confident bare-metal / black-bitumen roof sheets (c_bare >= 0.48), which share
        # planar dark-surface tokens with wet asphalt but can never trigger a false snow violation.
        veto = (gp >= float(ground_veto_thresh)) & (c_bare < 0.48)
        if veto.any():
            vis_snow_before = (p_roof * (c_frost + c_heavy)) >= 0.5
            removed_frac = float((veto & vis_snow_before).mean())
            p_roof = np.where(veto, np.minimum(p_roof, 0.02), p_roof)

    out = np.stack(
        [
            np.clip(1.0 - p_roof, 0.0, 1.0),
            p_roof * c_bare,
            p_roof * c_frost,
            p_roof * c_heavy,
        ],
        axis=0,
    ).astype(np.float32)
    out /= np.maximum(out.sum(axis=0, keepdims=True), 1e-6)
    return out, removed_frac
