"""Thread-safe OpenVINO CPU inference engine for SnowClearance Phase 1."""
from __future__ import annotations

import ctypes
import gc
import hashlib
import io
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..config import Config
from ..geometry.eave_features import extract_roof_and_eave_features
from ..geometry.roi_router import resolve_roi_and_callouts
from ..preprocessing.overlays import detect_overlay_mask
from .evidence_renderer import render_evidence_jpeg
from .icicle_detector import (
    NeuralEaveIcicleDetector,
    detect_icicles,
    filter_callouts_to_target_building,
)
from .roof_verifier import (
    DepthAnythingV2Runner,
    FusedRoofVerifier,
    TokenGroundFilter,
    refine_4class_probs_with_roof_and_ground,
)
from .stacked_judge import Calibrator, Phase1StackedJudge, decide_moscow_code_verdict

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

BUCKETS = [
    "on_roof",
    "cctv_overlook",
    "elevated_oblique",
    "bottom_up_deferred",
    "junk_ood",
]
NUM_GATE_CLASSES = len(BUCKETS)

BUCKET_RU = {
    "on_roof": "С кровли",
    "cctv_overlook": "Камера CCTV",
    "elevated_oblique": "С соседнего здания",
    "bottom_up_deferred": "Снизу (фасад/свесы)",
    "junk_ood": "Нерелевантный кадр",
}

try:
    _MALLOC_TRIM = ctypes.CDLL("libc.so.6").malloc_trim
except Exception:
    _MALLOC_TRIM = None


def trim_rss() -> None:
    gc.collect()
    if _MALLOC_TRIM is not None:
        try:
            _MALLOC_TRIM(0)
        except Exception:
            pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def parse_ov_outputs(
    outs: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, float | None]:
    """Disambiguate 2-, 3-, 4-output Phase 1 IRs and 6-output Phase 2 4-class CORN IRs by tensor shapes."""
    seg = next(a for a in outs if a.ndim == 4 and a.shape[1] <= 8)[0]
    gate = next(a for a in outs if a.ndim == 2 and a.shape[-1] == NUM_GATE_CLASSES)[0]
    cls_emb = next((a[0] for a in outs if a.ndim == 2 and a.shape[-1] > NUM_GATE_CLASSES), None)
    patch_tokens = next((a[0] for a in outs if a.ndim == 4 and a.shape[1] > 16), None)
    eave_logits = next((a[0] for a in outs if a.ndim == 3), None)
    rt_arr = next((a for a in outs if a.ndim == 1 and a.size == 1), None)
    roof_type_logit = float(rt_arr.ravel()[0]) if rt_arr is not None else None
    return seg, gate, cls_emb, patch_tokens, eave_logits, roof_type_logit


def _seg_to_probs_and_frost(
    seg: np.ndarray,
    w: int,
    h: int,
    fused_roof_prob: np.ndarray | None = None,
    ground_prob: np.ndarray | None = None,
    ground_veto_thresh: float = 0.85,
) -> tuple[np.ndarray, np.ndarray | None, bool, float]:
    """Convert 3-class logits OR 4-class CORN probs `(C, Hs, Ws)` -> `(probs_3hw, frost_prob_hw, is_4class, removed_frac)`."""
    if seg.shape[0] == 4:
        # ExportableDPTCORNWrapper emits normalized 4-class probabilities `[p_bg, p_bare, p_frost, p_heavy]`
        s_min, s_max = float(seg.min()), float(seg.max())
        s_sum = float(seg.sum(axis=0).mean())
        if s_min >= -1e-3 and s_max <= 1.0 + 1e-3 and abs(s_sum - 1.0) < 0.05:
            probs_4s = np.clip(seg, 0.0, 1.0).astype(np.float32)
        else:
            probs_4s = softmax(seg, axis=0).astype(np.float32)

        removed_frac = 0.0
        if fused_roof_prob is not None or ground_prob is not None:
            probs_4s, removed_frac = refine_4class_probs_with_roof_and_ground(
                probs_4s,
                fused_roof_prob=fused_roof_prob,
                ground_prob=ground_prob,
                ground_veto_thresh=ground_veto_thresh,
            )

        p_bg = cv2.resize(probs_4s[0], (w, h), interpolation=cv2.INTER_LINEAR)
        p_bare = cv2.resize(probs_4s[1], (w, h), interpolation=cv2.INTER_LINEAR)
        p_frost = cv2.resize(probs_4s[2], (w, h), interpolation=cv2.INTER_LINEAR)
        p_heavy = cv2.resize(probs_4s[3], (w, h), interpolation=cv2.INTER_LINEAR)
        # Collapse legal bare + legal <5cm frost into `p_clean_eff` so downstream roof/snow metrics grade heavy snow
        probs_3 = np.stack([p_bg, np.clip(p_bare + p_frost, 0.0, 1.0), p_heavy], axis=0)
        return probs_3, p_frost, True, removed_frac

    probs_s = softmax(seg, axis=0).astype(np.float32)
    probs_3 = np.stack(
        [cv2.resize(probs_s[c], (w, h), interpolation=cv2.INTER_LINEAR) for c in range(3)],
        axis=0,
    )
    return probs_3, None, False, 0.0


def load_rgb_bytes(raw_bytes: bytes, max_long_edge: int = 1280) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes)))
    if im.mode != "RGB":
        im = im.convert("RGB")
    w, h = im.size
    if max_long_edge and max(w, h) > max_long_edge:
        s = max_long_edge / max(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
    return im


class RoofCheckEngine:
    def __init__(self, cfg: Config | None = None, infer_request=None):
        self.cfg = cfg or Config()
        self._infer_lock = threading.Lock()
        self.calibrator = Calibrator(
            self.cfg.cal_json, default_override_pct=self.cfg.roof_area_gate_override_pct
        )
        self.stacked_judge = Phase1StackedJudge(self.cfg.stacked_judge_json)
        self.camera_rois: dict[str, list[list[float]]] = {}
        self.camera_bare_luma: dict[str, float] = {}
        if self.cfg.camera_rois_json and self.cfg.camera_rois_json.is_file():
            raw_cams = json.loads(self.cfg.camera_rois_json.read_text(encoding="utf-8"))
            if isinstance(raw_cams, dict):
                for cam_k, cam_v in raw_cams.items():
                    if isinstance(cam_v, list):
                        self.camera_rois[str(cam_k)] = cam_v
                    elif isinstance(cam_v, dict):
                        poly = cam_v.get("polygon")
                        if isinstance(poly, list) and len(poly) >= 3:
                            self.camera_rois[str(cam_k)] = poly
                        luma_ref = cam_v.get("bare_roof_luma_p50")
                        if luma_ref is not None:
                            self.camera_bare_luma[str(cam_k)] = float(luma_ref)

        self.requests_served = 0
        self.last_request_ts = time.time()
        self.pcore_mode = "mock"
        self.model_sha256 = "mock"
        self.xml_sha256 = "mock"
        self.bundle_verified = False
        self.model_bin_mb = 0.0
        self.ir_outputs = 0
        self.compiled = None
        self.runtime_input_size = int(self.cfg.input_size)
        self.backend = "openvino"
        self._pt_model = None
        self._pt_device = "cpu"
        self.icicle_detector_net = (
            NeuralEaveIcicleDetector(self.cfg.icicle_model_xml, threads=self.cfg.threads)
            if self.cfg.icicle_model_xml and Path(self.cfg.icicle_model_xml).is_file()
            else None
        )
        self.depth_runner: DepthAnythingV2Runner | None = None
        self.roof_verifier: FusedRoofVerifier | None = None
        self.ground_filter: TokenGroundFilter | None = None
        if infer_request is None:
            if (
                (self.cfg.enable_roof_verifier or self.cfg.enable_ground_veto)
                and self.cfg.depth_model_path
                and Path(self.cfg.depth_model_path).is_file()
            ):
                self.depth_runner = DepthAnythingV2Runner(
                    Path(self.cfg.depth_model_path),
                    threads=min(self.cfg.threads, 3),
                )
            if (
                self.cfg.enable_roof_verifier
                and self.depth_runner is not None
                and self.cfg.roof_verifier_interior_npz
                and Path(self.cfg.roof_verifier_interior_npz).is_file()
                and self.cfg.roof_verifier_edge_npz
                and Path(self.cfg.roof_verifier_edge_npz).is_file()
                and self.cfg.roof_verifier_fusion_npy
                and Path(self.cfg.roof_verifier_fusion_npy).is_file()
            ):
                self.roof_verifier = FusedRoofVerifier(
                    interior_npz=Path(self.cfg.roof_verifier_interior_npz),
                    edge_npz=Path(self.cfg.roof_verifier_edge_npz),
                    fusion_npy=Path(self.cfg.roof_verifier_fusion_npy),
                    depth_runner=self.depth_runner,
                )
            if (
                self.cfg.enable_ground_veto
                and self.cfg.ground_veto_xml
                and Path(self.cfg.ground_veto_xml).is_file()
            ):
                self.ground_filter = TokenGroundFilter(
                    Path(self.cfg.ground_veto_xml),
                    threads=min(self.cfg.threads, 2),
                )

        if infer_request is not None:
            self.req = infer_request
            return

        if not self.cfg.model_xml.is_file():
            raise FileNotFoundError(f"Model file not found: {self.cfg.model_xml}")

        # Direct PyTorch Phase 2 4-class CORN checkpoint support (`.pt` / `.pth`)
        if self.cfg.model_xml.suffix.lower() in {".pt", ".pth"}:
            import torch
            from ..training.models_dpt_corn import DINOv2SmallDPTCORNWithHeads, remap_dinov2_state_dict

            self.backend = "pytorch_corn"
            self.xml_sha256 = file_sha256(self.cfg.model_xml)
            self.model_sha256 = self.xml_sha256
            self.model_bin_mb = round(self.cfg.model_xml.stat().st_size / 1048576.0, 2)
            st = torch.load(self.cfg.model_xml, map_location="cpu", weights_only=False)
            saved_cfg = st.get("cfg") if isinstance(st, dict) else {}
            self.runtime_input_size = int(saved_cfg.get("input_size", 392)) if isinstance(saved_cfg, dict) else 392
            fpn_dim = int(saved_cfg.get("fpn_dim", 96)) if isinstance(saved_cfg, dict) else 96
            rgb_skip_dim = int(saved_cfg.get("rgb_skip_dim", 32)) if isinstance(saved_cfg, dict) else 32
            backbone_id = str(saved_cfg.get("backbone_id", "facebook/dinov2-small")) if isinstance(saved_cfg, dict) else "facebook/dinov2-small"

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self._pt_device = dev
            model = DINOv2SmallDPTCORNWithHeads(
                backbone_id=backbone_id,
                fpn_dim=fpn_dim,
                rgb_skip_dim=rgb_skip_dim,
                unfreeze_last_n_blocks=0,
            ).eval()
            sd = st["model"] if isinstance(st, dict) and "model" in st else st
            sd = remap_dinov2_state_dict(sd, model.state_dict().keys())
            model.load_state_dict(sd, strict=True)
            self._pt_model = model.to(dev)
            self.ir_outputs = 6
            self.pcore_mode = f"PYTORCH_{dev.upper()}"
            self.req = None
            return

        bin_path = self.cfg.model_xml.with_suffix(".bin")
        self.xml_sha256 = file_sha256(self.cfg.model_xml)
        self.model_sha256 = file_sha256(bin_path if bin_path.is_file() else self.cfg.model_xml)
        self.model_bin_mb = round(bin_path.stat().st_size / 1048576.0, 2) if bin_path.is_file() else 0.0
        self._verify_bundle_if_configured()

        import openvino as ov

        core = ov.Core()
        ov_model = core.read_model(str(self.cfg.model_xml))
        # Auto-detect static input resolution (392 for Phase 2 CORN vs 518 for Phase 1)
        for port in (ov_model.inputs[0], ov_model.outputs[0]):
            pshape = port.partial_shape
            if pshape.rank.is_static and len(pshape) == 4 and pshape[2].is_static and pshape[3].is_static:
                ir_h, ir_w = int(pshape[2].get_length()), int(pshape[3].get_length())
                if ir_h == ir_w and ir_h in (392, 518):
                    self.runtime_input_size = ir_h
                    break
        ov_model.reshape({ov_model.inputs[0]: [1, 3, self.runtime_input_size, self.runtime_input_size]})
        self.ir_outputs = len(ov_model.outputs)

        base_props: dict[str, object] = {
            "INFERENCE_NUM_THREADS": self.cfg.threads,
            "PERFORMANCE_HINT": "LATENCY",
            "NUM_STREAMS": "1",
        }
        if self.cfg.enable_cpu_pinning:
            base_props["ENABLE_CPU_PINNING"] = "YES"

        try:
            core.set_property("CPU", {"CPU_RUNTIME_CACHE_CAPACITY": self.cfg.cpu_cache_capacity})
        except Exception:
            pass

        compiled = None
        if self.cfg.pcore_only:
            try:
                pcore_props = {
                    **base_props,
                    "SCHEDULING_CORE_TYPE": "PCORE_ONLY",
                    "ENABLE_HYPER_THREADING": "NO",
                }
                compiled = core.compile_model(ov_model, "CPU", pcore_props)
                self.pcore_mode = "PCORE_ONLY"
            except Exception:
                compiled = None
        if compiled is None:
            compiled = core.compile_model(ov_model, "CPU", base_props)
            self.pcore_mode = "ANY_CORE"

        self.compiled = compiled
        self.req = compiled.create_infer_request()
        dummy = np.zeros((1, 3, self.runtime_input_size, self.runtime_input_size), dtype=np.float32)
        with self._infer_lock:
            for _ in range(2):
                self.req.infer({0: dummy}, share_inputs=False, share_outputs=False)

    def _verify_bundle_if_configured(self) -> None:
        mpath = self.cfg.bundle_manifest_json
        if not mpath or not mpath.is_file():
            return
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        arts = manifest.get("artifacts") or {}
        exp_xml = (arts.get("model_xml") or {}).get("sha256")
        exp_bin = (arts.get("model_bin") or {}).get("sha256")
        ok = (exp_xml == self.xml_sha256) and (exp_bin == self.model_sha256)
        self.bundle_verified = bool(ok)
        if self.cfg.verify_bundle_hashes and not ok:
            raise RuntimeError("OpenVINO XML/BIN SHA-256 mismatch against bundle_manifest.sha256.json")

    def release_idle_memory_if_needed(self) -> None:
        if (
            self.compiled is not None
            and self.cfg.release_memory_idle_s > 0
            and (time.time() - self.last_request_ts) >= self.cfg.release_memory_idle_s
        ):
            with self._infer_lock:
                try:
                    self.compiled.release_memory()
                except Exception:
                    pass
            trim_rss()

    def _run_model(
        self, inp: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, float | None]:
        if self.backend == "pytorch_corn" and self._pt_model is not None:
            import torch
            from ..training.losses import corn_logits_to_probs

            x = torch.from_numpy(inp).to(self._pt_device)
            with self._infer_lock, torch.inference_mode():
                if self._pt_device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out = self._pt_model(x)
                else:
                    out = self._pt_model(x)
                seg_4c = corn_logits_to_probs(out["corn_logits"].float())[0].cpu().numpy()
                gate = out["gate_logits"].float()[0].cpu().numpy()
                cls_emb = out["cls_emb"].float()[0].cpu().numpy()
                patch_tokens = out["patch_tokens"].float()[0].cpu().numpy()
                eave_logits = out["eave_logits"].float()[0].cpu().numpy()
                rt_logit = float(out["roof_type_logit"].float()[0].cpu().item())
            return seg_4c, gate, cls_emb, patch_tokens, eave_logits, rt_logit

        with self._infer_lock:
            outs = [
                np.asarray(v).copy()
                for v in self.req.infer({0: inp}, share_inputs=False, share_outputs=False).values()
            ]
        return parse_ov_outputs(outs)

    def inspect(
        self,
        raw_bytes: bytes,
        task_id: str | None = None,
        roof_type: str = "hard",
        camera_id: str | None = None,
        roi_polygon: list[list[float]] | None = None,
        use_auto_roi: bool | None = None,
        return_visual: bool = False,
    ) -> tuple[dict, bytes | None]:
        t0 = time.perf_counter()
        self.last_request_ts = time.time()
        roof_type = "soft" if (roof_type or "hard").strip().lower() == "soft" else "hard"
        if use_auto_roi is None:
            use_auto_roi = self.cfg.default_use_auto_roi

        im = load_rgb_bytes(raw_bytes, max_long_edge=self.cfg.max_long_edge)
        rgb = np.asarray(im)
        h, w = rgb.shape[:2]

        ov_mask, is_cctv, top_bar_h = detect_overlay_mask(rgb)
        arr = (
            np.asarray(
                im.resize((self.runtime_input_size, self.runtime_input_size), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
        inp = np.transpose((arr - MEAN) / STD, (2, 0, 1))[None, ...]

        t_inf = time.perf_counter()
        seg, gate, cls_emb, patch_tokens, eave_logits, roof_type_logit = self._run_model(inp)
        infer_ms = (time.perf_counter() - t_inf) * 1000.0

        g_probs = softmax(gate, axis=-1)
        g_idx = int(np.argmax(g_probs))
        vp = BUCKETS[g_idx]
        g_conf = float(g_probs[g_idx])
        if is_cctv and vp == "elevated_oblique":
            vp = "cctv_overlook"

        t_depth = time.perf_counter()
        depth_map = None
        fused_roof_prob = None
        ground_prob = None
        if seg.shape[0] == 4 and patch_tokens is not None:
            # Skip ground/parking-lot veto on confident close-up on_roof worker photos where flat
            # roof planes directly in front of the camera share depth-gradient geometry with pavement.
            apply_ground_veto = self.ground_filter is not None and not (vp == "on_roof" and g_conf >= 0.70)
            ground_needs_depth = bool(
                apply_ground_veto and getattr(self.ground_filter, "feature_dim", 1152) in (776, 1160)
            )
            if self.depth_runner is not None and (
                self.roof_verifier is not None or ground_needs_depth or seg.shape[0] == 4
            ):
                depth_map = self.depth_runner.predict(im)
            if self.roof_verifier is not None and depth_map is not None:
                rgb_392 = np.asarray(im.resize((392, 392), Image.Resampling.BILINEAR))
                s_min, s_max = float(seg.min()), float(seg.max())
                s_sum = float(seg.sum(axis=0).mean())
                seg_probs_raw = (
                    np.clip(seg, 0.0, 1.0).astype(np.float32)
                    if (s_min >= -1e-3 and s_max <= 1.0 + 1e-3 and abs(s_sum - 1.0) < 0.05)
                    else softmax(seg, axis=0).astype(np.float32)
                )
                fused_roof_prob = self.roof_verifier.predict_roof_prob(
                    rgb_392=rgb_392,
                    depth_map=depth_map,
                    seg_probs_4c=seg_probs_raw,
                    patch_tokens=patch_tokens,
                )
            if apply_ground_veto and (not ground_needs_depth or depth_map is not None):
                ground_prob = self.ground_filter.predict_ground_prob(
                    patch_tokens=patch_tokens,
                    depth_map=depth_map,
                    out_wh=(392, 392),
                )
        roof_verify_ms = (time.perf_counter() - t_depth) * 1000.0

        probs, frost_prob, is_4class_corn, ground_veto_removed_frac = _seg_to_probs_and_frost(
            seg,
            w,
            h,
            fused_roof_prob=fused_roof_prob,
            ground_prob=ground_prob,
            ground_veto_thresh=self.cfg.ground_veto_thresh,
        )
        eave_prob = (
            cv2.resize(_sigmoid_np(eave_logits.astype(np.float32)), (w, h), interpolation=cv2.INTER_LINEAR)
            if eave_logits is not None
            else None
        )
        pred_roof_type = (
            ("soft" if roof_type_logit >= 0.0 else "hard") if roof_type_logit is not None else None
        )

        # Legacy Phase 1 `calibration.json` CLS-OOD prototypes were computed on v6 518x518 weights;
        # skip them on v8 4-class CORN models unless calibration.json explicitly matches Phase 2.
        cal_is_phase2 = bool(getattr(self.calibrator, "is_phase2_corn", False))
        use_cls_guard = (not is_4class_corn) or cal_is_phase2
        cls_sim = self.calibrator.cls_similarity(cls_emb) if use_cls_guard else None
        active_cls_thresh = self.calibrator.cls_threshold if use_cls_guard else None

        pred_raw = np.argmax(probs, axis=0)
        fpn_roof_quick = (~ov_mask) & ((pred_raw == 1) | (pred_raw == 2)) & (probs[0] <= self.cfg.max_roof_bg_prob)
        cam_poly = self.camera_rois.get(camera_id) if camera_id else None

        roi_res = resolve_roi_and_callouts(
            rgb=rgb,
            fpn_roof_mask=fpn_roof_quick,
            explicit_polygon=roi_polygon,
            camera_roi_polygon=cam_poly,
            use_auto_roi=use_auto_roi,
            roof_type=roof_type,
            input_size=self.runtime_input_size,
            soft_eave_frac=self.cfg.soft_eave_frac,
            top_bar_h=top_bar_h,
            ov_mask=ov_mask,
            allow_arrow_hints=(vp != "on_roof"),
        )

        t_geo = time.perf_counter()
        feats = extract_roof_and_eave_features(
            rgb=rgb,
            probs=probs,
            ov_mask=ov_mask,
            roi_mask=roi_res["roi_mask"],
            ink_rim_mask=roi_res["ink_rim_mask"],
            vp=vp,
            patch_tokens=patch_tokens,
            has_callouts=bool(roi_res["inspector_callout_boxes_xyxy"]),
            cfg=self.cfg,
            frost_prob=frost_prob,
            eave_prob=eave_prob,
            callout_boxes=roi_res["inspector_callout_boxes_xyxy"],
            depth_map=depth_map,
        )
        feats["roof_verifier_active"] = fused_roof_prob is not None
        temporal_luma_delta: float | None = None
        if camera_id and camera_id in self.camera_bare_luma and feats["roof_mask"].any():
            gray_cur = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            cur_p50 = float(np.median(gray_cur[feats["roof_mask"]]))
            temporal_luma_delta = round(cur_p50 - self.camera_bare_luma[camera_id], 2)
        feats["temporal_luma_delta"] = temporal_luma_delta

        tbox = feats.get("target_building_box_xyxy")
        # Track 04: on narrow-eave / street-facade icicle photos (<2.5% visible roof), the tiny roof
        # fragment cannot reliably bound the facade icicle callout; preserve inspector circles/arrows.
        eff_tbox = tbox if feats["roof_frac"] >= 0.025 else None
        target_callouts = filter_callouts_to_target_building(
            roi_res["inspector_callout_boxes_xyxy"],
            eff_tbox,
            img_shape=(rgb.shape[0], rgb.shape[1]),
        )
        if self.icicle_detector_net is not None:
            ice_boxes, ice_region = self.icicle_detector_net.predict(
                rgb=rgb,
                roof=feats["roof_mask"],
                excluded=ov_mask | roi_res["ink_rim_mask"],
                callouts=target_callouts,
                target_building_box=eff_tbox,
                viewpoint=vp,
            )
            icicle_det_name = "neural_eave_seg_280x560_v1"
        else:
            ice_boxes, ice_region = detect_icicles(
                rgb=rgb,
                roof=feats["roof_mask"],
                excluded=ov_mask | roi_res["ink_rim_mask"],
                callouts=target_callouts,
                viewpoint=vp,
                target_building_box=eff_tbox,
            )
            icicle_det_name = "coupled_callout_and_eave_comb_v3"
        geom_seam_ms = (time.perf_counter() - t_geo) * 1000.0

        # Activate stacked judge on Phase 2 CORN models whenever a Phase 2 judge JSON is loaded
        judge_is_phase2 = bool(getattr(self.stacked_judge, "is_phase2_corn", False))
        active_judge = self.stacked_judge if ((not is_4class_corn) or judge_is_phase2) else None
        active_beta_cal = (
            self.calibrator
            if use_cls_guard
            else Calibrator(None, default_override_pct=self.cfg.roof_area_gate_override_pct)
        )

        dec = decide_moscow_code_verdict(
            vp=vp,
            gate_conf=g_conf,
            cls_sim=cls_sim,
            cls_thresh=active_cls_thresh,
            override_roof_pct=self.calibrator.roof_area_gate_override_pct,
            feats=feats,
            beta_cal=active_beta_cal,
            stacked_judge=active_judge,
            icicle_boxes=ice_boxes,
            roof_type=roof_type,
            cfg=self.cfg,
        )

        boxes: list[list[int]] = []
        if dec["code"] == "violation_snow" and feats["viol_mask"].any():
            x, y, bw, bh = cv2.boundingRect(feats["viol_mask"].astype(np.uint8))
            boxes.append([int(x), int(y), int(x + bw), int(y + bh)])

        total_ms = (time.perf_counter() - t0) * 1000.0

        verdict = {
            "task_id": task_id,
            "camera_id": camera_id,
            "model_version": self.cfg.model_version,
            "model_backend": self.backend,
            "is_4class_corn": is_4class_corn,
            "roof_verifier_active": fused_roof_prob is not None,
            "ground_veto_active": ground_prob is not None,
            "ground_veto_removed_pct": round(ground_veto_removed_frac * 100.0, 4),
            "input_size": self.runtime_input_size,
            "model_sha256": self.model_sha256[:16],
            "bundle_verified": self.bundle_verified,
            "verdict_code": dec["code"],
            "verdict_ru": dec["title"],
            "reason_ru": dec["reason"],
            "is_violation": dec["is_violation"],
            "roof_cleared": dec["roof_cleared"],
            "icicles_detected": bool(ice_boxes),
            "icicle_detector": icicle_det_name,
            "icicle_search_region_found": ice_region,
            "icicle_boxes_xyxy": ice_boxes,
            "target_building_box_xyxy": tbox,
            "roof_candidates": feats["n_roof_components"],
            "largest_snow_patch_frame_pct": round(feats["largest_blob_frame_frac"] * 100.0, 4),
            "needs_review": dec["needs_review"],
            "review_reasons": dec["review_reasons"],
            "is_ood": dec["is_ood"],
            "roof_type": roof_type,
            "predicted_roof_type": pred_roof_type,
            "viewpoint": vp,
            "viewpoint_ru": BUCKET_RU[vp],
            "viewpoint_confidence": round(g_conf, 4),
            "cls_similarity": round(cls_sim, 4) if cls_sim is not None else None,
            "roi_source": roi_res["roi_source"],
            "inspector_callout_boxes_xyxy": target_callouts,
            "raw_snow_score": round(feats["raw_score"], 4),
            "calibrated_snow_prob": dec["cal_prob"],
            "decision_confidence": dec["conf"],
            "roof_area_pct": feats["roof_area_pct"],
            "roof_scale_px": feats["roof_scale_px"],
            "snow_area_on_roof_pct": round(feats["snow_frac"] * 100.0, 2),
            "thin_frost_on_roof_pct": round(feats.get("thin_frost_frac", 0.0) * 100.0, 2),
            "neural_eave_snow_pct": round(feats.get("neural_eave_snow_fill", 0.0) * 100.0, 2),
            "bridged_panel_snow_pct": round(feats["bridged_panel_fill"] * 100.0, 2),
            "largest_snow_patch_pct": round(feats["largest_blob_fill"] * 100.0, 2),
            "shape_metrics": {
                "mask_cleanliness_score": feats["mask_cleanliness_score"],
                "matte_dome_in_snow": feats["matte_dome_in_snow"],
                "dark_or_edge_break": feats["dark_or_edge_break"],
                "snow_grad_med": feats["snow_grad_med"],
                "eave_edge_contact": feats["eave_edge_contact"],
                "edge_snow_fill": feats["edge_snow_fill"],
                "eave_matte_fill": feats["eave_matte_fill"],
                "small_frags": feats["small_frags"],
                "p_hull": feats["p_hull"],
                "solidity": feats["solidity"],
                "ragged": feats["ragged"],
                "lum_std": feats["lum_std"],
                "clean_gap_in_hull": feats["clean_gap_in_hull"],
                "granulometry_05": feats["granulometry_05"],
                "core_thickness": feats["core_thickness"],
            },
            "seam_metrics": {
                "observable": feats["seam_observable"],
                "r_global": feats["seam_r_global"],
                "algn_blk": feats["seam_algn_blk"],
                "fft_dir": feats["seam_fft_dir"],
                "radon_hp": feats["seam_radon_hp"],
                "lsd_seam_count": feats["lsd_seam_count"],
                "lsd_seam_norm_len": feats["lsd_seam_norm_len"],
            },
            "depth_diagnostics": {
                "target_roof_depth_med": feats.get("target_roof_depth_med"),
                "eave_depth_drop": feats.get("eave_depth_drop"),
                "depth_isolated_bg_roofs": feats.get("depth_isolated_bg_roofs", 0),
                "temporal_luma_delta": temporal_luma_delta,
            },
            "judge_diagnostics": dec["diag"],
            "bg_purity": round(feats["bg_purity"], 4),
            "violation_boxes_xyxy": boxes,
            "image_size_wh": [w, h],
            "timing_ms": {
                "inference_ms": round(infer_ms, 1),
                "roof_verify_ms": round(roof_verify_ms, 1),
                "geom_seam_ms": round(geom_seam_ms, 1),
                "total_ms": round(total_ms, 1),
            },
        }

        vis_bytes = render_evidence_jpeg(rgb, verdict, feats, roi_res["roi_poly"]) if return_visual else None

        self.requests_served += 1
        if self.cfg.malloc_trim_every > 0 and self.requests_served % self.cfg.malloc_trim_every == 0:
            trim_rss()

        return verdict, vis_bytes
