"""Eave, facade, and neural eave-crop icicle & ice-column detector (Moscow Code Rule 2).

Fixes:
  1) Strictly couples all icicle candidates & inspector callout boxes to the single selected
     target building envelope (`filter_callouts_to_target_building`), preventing split-brain
     verdicts where snow is graded on Building A and icicles on Building B.
  2) Rejects stray non-roof pole/street edge tapers (`00004`) by requiring contiguous roof
     pixels directly above uncalled icicle candidates (`roof_above`).
  3) Catches horizontally merged cornice icicle fringes (`00012`, `00021`, `00035`, `00036`)
     via 1D horizontal comb high-pass contrast inside callouts.
  4) Provides `NeuralEaveIcicleDetector` for Apache-2.0 `280x560` eave-crop neural segmentation
     when an OpenVINO or PyTorch icicle model is configured (`Config.icicle_model_xml`).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def is_small_vertical_icicle_box(
    box: list[int] | tuple[int, int, int, int],
    img_h: int,
    img_w: int,
    max_area_frac: float = 0.075,
    max_aspect: float = 1.05,
    compact_area_frac: float = 0.025,
    compact_max_aspect: float = 1.25,
) -> bool:
    """Return True iff `box` is a small, vertical/near-vertical icicle/drainpipe box (never a wide roof box)."""
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    bw = max(0, x2 - x1)
    bh = max(0, y2 - y1)
    if bw < 6 or bh < 10 or img_h <= 0 or img_w <= 0:
        return False
    area_frac = float(bw * bh) / float(img_h * img_w)
    aspect = float(bw) / float(max(bh, 1))
    # Close-up tall vertical facade/icicle callouts (e.g., 2m hanging icicles in a vertical red box/oval)
    if aspect <= 0.78 and area_frac <= 0.35 and bw <= int(0.48 * img_w) and bh <= int(0.72 * img_h):
        return True
    if area_frac > max_area_frac:
        return False
    if bw > int(0.24 * img_w) or bh > int(0.50 * img_h):
        return False
    if aspect <= max_aspect:
        return True
    return area_frac <= compact_area_frac and aspect <= compact_max_aspect


def filter_callouts_to_target_building(
    callouts: list[list[int]],
    target_building_box: list[int] | None,
    img_shape: tuple[int, int] | None = None,
) -> list[list[int]]:
    """Retain only small, vertical inspector callout boxes belonging to the single target building envelope."""
    if not callouts:
        return []
    kept: list[list[int]] = []
    for box in callouts:
        if img_shape is not None and not is_small_vertical_icicle_box(box, img_shape[0], img_shape[1]):
            continue
        if target_building_box is None:
            kept.append(box)
            continue
        bx0, by0, bx1, by1 = target_building_box
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        cx = 0.5 * float(x1 + x2)
        cy = 0.5 * float(y1 + y2)
        center_in = (bx0 <= cx <= bx1) and (by0 <= cy <= by1)
        ix1, iy1 = max(x1, bx0), max(y1, by0)
        ix2, iy2 = min(x2, bx1), min(y2, by1)
        inter = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
        area = float(max(1, (x2 - x1) * (y2 - y1)))
        if center_in or (inter / area >= 0.25):
            kept.append(box)
    return kept


def _lower_eave_search_band(
    roof: np.ndarray,
    depth: int,
    target_building_box: list[int] | None = None,
) -> np.ndarray:
    """Build a search zone strictly BELOW the bottom outer envelope of `roof` (never inside roof holes)."""
    h, w = roof.shape
    if not roof.any():
        return np.zeros((h, w), dtype=bool)

    padded = cv2.copyMakeBorder(roof.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid_roof = np.zeros((h, w), dtype=np.uint8)
    for c in cnts:
        c_unpad = c - 1
        cv2.drawContours(solid_roof, [c_unpad], -1, 1, thickness=-1)
    solid_b = solid_roof > 0

    below = cv2.dilate(solid_roof, np.ones((depth, 5), np.uint8), anchor=(2, 0)) > 0
    band = below & (~solid_b)
    if target_building_box is not None:
        bx0, by0, bx1, by1 = target_building_box
        tmask = np.zeros((h, w), dtype=bool)
        tmask[max(0, by0) : min(h, by1), max(0, bx0) : min(w, bx1)] = True
        band &= tmask
    return band


def _detect_callout_ice_columns(
    rgb: np.ndarray,
    gray: np.ndarray,
    gx_abs: np.ndarray,
    gy_abs: np.ndarray,
    excluded: np.ndarray,
    callouts: list[list[int]],
) -> list[list[int]]:
    """Detect translucent fluted icicle columns & horizontal cornice ice fringes inside callout boxes."""
    h, w = gray.shape
    found: list[list[int]] = []
    rf = rgb.astype(np.int16)
    cool_neutral = (np.ptp(rf, axis=2) <= 44) & ((rf[..., 0] - rf[..., 2]) <= 16)

    for x1, y1, x2, y2 in callouts:
        x1c, y1c = max(0, int(x1)), max(0, int(y1))
        x2c, y2c = min(w, int(x2)), min(h, int(y2))
        bw, bh = x2c - x1c, y2c - y1c
        if bw < 10 or bh < 14:
            continue

        ix1, iy1 = min(x2c - 1, x1c + 3), min(y2c - 1, y1c + 3)
        ix2, iy2 = max(ix1 + 1, x2c - 3), max(iy1 + 1, y2c - 3)
        sub_g = gray[iy1:iy2, ix1:ix2]
        sub_cn = cool_neutral[iy1:iy2, ix1:ix2] & (~excluded[iy1:iy2, ix1:ix2])
        sub_gx = gx_abs[iy1:iy2, ix1:ix2]
        sub_gy = gy_abs[iy1:iy2, ix1:ix2]
        if sub_g.size < 80 or float(sub_cn.mean()) < 0.15:
            continue

        p90_box = float(np.percentile(sub_g[sub_cn], 90))
        bright_thresh = max(112.0, min(150.0, 0.72 * p90_box))
        vert_ice = sub_cn & (sub_g >= 86) & (sub_gx >= 6.5) & (sub_gx > 1.25 * (sub_gy + 1.5))
        bright_cap = sub_cn & (sub_g >= bright_thresh)

        # Horizontal 1D comb high-pass contrast to catch dense merged cornice icicle fringes
        sub_f = sub_g.astype(np.float32)
        comb_hp = np.abs(sub_f - cv2.GaussianBlur(sub_f, (9, 1), 2.2))
        comb_ice = sub_cn & (sub_g >= 84) & (comb_hp >= 7.5) & (sub_gx > 1.15 * (sub_gy + 1.0))

        cn_px = max(int(sub_cn.sum()), 1)
        vert_frac_box = float(vert_ice.mean())
        vert_frac_cn = float(vert_ice.sum()) / float(cn_px)
        comb_frac_cn = float(comb_ice.sum()) / float(cn_px)
        bright_frac_cn = float(bright_cap.sum()) / float(cn_px)
        gx_gy_ratio = float(sub_gx[sub_cn].mean()) / max(float(sub_gy[sub_cn].mean()), 1.0)

        col_hit = (
            (vert_frac_box >= 0.085 or (vert_frac_cn >= 0.14 and int(vert_ice.sum()) >= 16))
            and gx_gy_ratio >= 1.18
            and bright_frac_cn >= 0.08
        )
        comb_hit = (comb_frac_cn >= 0.12 and int(comb_ice.sum()) >= 16 and bright_frac_cn >= 0.06)

        if col_hit or comb_hit:
            active_ice = vert_ice | bright_cap | (comb_ice if comb_hit else False)
            ys_i, xs_i = np.nonzero(active_ice)
            if len(xs_i) >= 12:
                bx1 = ix1 + int(np.percentile(xs_i, 5))
                by1 = iy1 + int(np.percentile(ys_i, 3))
                bx2 = ix1 + int(np.percentile(xs_i, 95)) + 1
                by2 = iy1 + int(np.percentile(ys_i, 97)) + 1
                ih_box = max(1, iy2 - iy1)
                # Reject uniform-width continuous metal downspout pipes spanning top-to-bottom without taper or comb teeth
                if not comb_hit and (by2 - by1) >= int(0.86 * ih_box):
                    y_lo, y_hi = int(ys_i.min()), int(ys_i.max()) + 1
                    r_widths = active_ice[y_lo:y_hi, :].sum(axis=1).astype(np.float32)
                    if len(r_widths) >= 12:
                        thirds = np.array_split(r_widths, 3)
                        top_m, tip_m = float(thirds[0].mean()), float(thirds[2].mean())
                        cv_w = float(r_widths.std()) / max(float(r_widths.mean()), 1.0)
                        if tip_m > 0.78 * top_m and cv_w < 0.22:
                            continue
                if (bx2 - bx1) >= 4 and (by2 - by1) >= 10:
                    found.append([bx1, by1, bx2, by2])
    return found


def _detect_street_cornice_icicles(
    rgb: np.ndarray,
    excluded: np.ndarray,
) -> list[list[int]]:
    """Detect hanging cornice icicle combs along sky-to-overhang boundaries on upward street views (`roof == 0%`)."""
    h, w = rgb.shape[:2]
    top_h = int(0.62 * h)
    if top_h < 48 or w < 48:
        return []
    gray = cv2.cvtColor(rgb[:top_h], cv2.COLOR_RGB2GRAY)
    excl = excluded[:top_h]
    rf = rgb[:top_h].astype(np.int16)

    grad5 = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    sky = (~excl) & (gray >= 175) & (grad5 <= 12) & ((rf[..., 2] - rf[..., 0]) >= -12)
    n_sk, l_sk, st_sk, _ = cv2.connectedComponentsWithStats(sky.astype(np.uint8))
    sky_top = np.zeros_like(sky)
    for i in range(1, n_sk):
        if st_sk[i, cv2.CC_STAT_TOP] <= int(0.12 * h) and st_sk[i, cv2.CC_STAT_AREA] >= int(0.015 * h * w):
            sky_top |= l_sk == i
    if not sky_top.any():
        return []

    d_h = max(28, int(0.095 * h))
    d_w = max(21, int(0.065 * w)) | 1
    near_sky = cv2.dilate(sky_top.astype(np.uint8), np.ones((d_h, d_w), np.uint8), anchor=(d_w // 2, 4)) > 0
    cornice_band = near_sky & (~sky_top) & (~excl)
    if not cornice_band.any():
        return []

    gx = np.abs(cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16.0)
    gy = np.abs(cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 16.0)
    cool = (np.ptp(rf, axis=2) <= 38) & ((rf[..., 0] - rf[..., 2]) <= 12)
    hp_x = gray.astype(np.float32) - cv2.GaussianBlur(gray.astype(np.float32), (15, 1), 3.2)
    spikes = cornice_band & cool & (gray >= 130) & (hp_x >= 14.0) & (gx >= 9.5) & (gx > 1.35 * (gy + 2.0))
    if int(spikes.sum()) < 42:
        return []

    sky_touch_zone = (
        cv2.dilate(sky_top.astype(np.uint8), np.ones((max(18, h // 28), d_w), np.uint8), anchor=(d_w // 2, 2)) > 0
    )
    grouped = cv2.morphologyEx(spikes.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 15), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(grouped)
    boxes: list[list[int]] = []
    for cid in range(1, n):
        x, y, bw, bh, _ = map(int, stats[cid])
        if bh < max(14, h // 55) or bw < 5:
            continue
        if not sky_touch_zone[y : y + bh, x : x + bw].any():
            continue
        # Require dark cornice/fascia overhang background (blocks overhead power-line gaps against bright sky)
        if float(np.percentile(gray[y : y + bh, x : x + bw], 30)) > 125.0:
            continue
        sp_in = spikes[y : y + bh, x : x + bw]
        if int(sp_in.sum()) < 42:
            continue
        n_sp, _, st_sp, _ = cv2.connectedComponentsWithStats(sp_in.astype(np.uint8))
        tall_teeth = sum(
            1
            for k in range(1, n_sp)
            if st_sp[k, cv2.CC_STAT_HEIGHT] >= max(10, h // 85)
            and st_sp[k, cv2.CC_STAT_HEIGHT] >= 1.8 * max(1, st_sp[k, cv2.CC_STAT_WIDTH])
        )
        if tall_teeth >= 3 or (tall_teeth >= 2 and int(sp_in.sum()) >= 120):
            boxes.append([x, y, x + bw, y + bh])
    return boxes


def extract_target_eave_strip_box(
    h: int,
    w: int,
    roof: np.ndarray,
    target_building_box: list[int] | None,
    callouts: list[list[int]],
    viewpoint: str,
) -> tuple[int, int, int, int] | None:
    """Compute a `[x0, y0, x1, y1]` eave+cornice crop strictly anchored on the single target building."""
    filtered_calls = filter_callouts_to_target_building(callouts, target_building_box)
    if roof.any():
        ys, xs = np.nonzero(roof)
        rx0, ry0, rx1, ry1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        pad_x = max(24, int(0.08 * max(1, rx1 - rx0)))
        sx0 = max(0, rx0 - pad_x)
        sx1 = min(w, rx1 + pad_x)
        sy0 = max(0, ry0 + int(0.45 * max(1, ry1 - ry0)) - 24)
        sy1 = min(h, ry1 + max(48, int(0.30 * h)))
        if target_building_box is not None:
            bx0, by0, bx1, by1 = target_building_box
            sx0 = max(sx0, max(0, bx0))
            sx1 = min(sx1, min(w, bx1))
            sy0 = max(sy0, max(0, by0))
            sy1 = min(sy1, min(h, by1))
        for cx1, cy1, cx2, cy2 in filtered_calls:
            sx0 = min(sx0, max(0, int(cx1) - 16))
            sy0 = min(sy0, max(0, int(cy1) - 16))
            sx1 = max(sx1, min(w, int(cx2) + 16))
            sy1 = max(sy1, min(h, int(cy2) + 16))
    elif filtered_calls:
        sx0 = max(0, min(int(c[0]) for c in filtered_calls) - 32)
        sy0 = max(0, min(int(c[1]) for c in filtered_calls) - 32)
        sx1 = min(w, max(int(c[2]) for c in filtered_calls) + 32)
        sy1 = min(h, max(int(c[3]) for c in filtered_calls) + 32)
    elif viewpoint == "bottom_up_deferred":
        sx0, sy0, sx1, sy1 = int(0.08 * w), 0, int(0.92 * w), int(0.65 * h)
    else:
        return None

    if (sx1 - sx0) < 32 or (sy1 - sy0) < 32:
        return None
    return sx0, sy0, sx1, sy1


def detect_icicles(
    rgb: np.ndarray,
    roof: np.ndarray,
    excluded: np.ndarray,
    callouts: list[list[int]],
    viewpoint: str = "elevated_oblique",
    target_building_box: list[int] | None = None,
) -> tuple[list[list[int]], bool]:
    """Return `(icicle_boxes_xyxy, search_region_found)` coupled to `target_building_box`."""
    h, w = roof.shape
    callouts = filter_callouts_to_target_building(callouts, target_building_box)
    roof_frac = float(roof.mean()) if roof.size else 0.0
    # Close-up on_roof worker photos look across flat/standing-seam roof sheets & vent pipes, not beneath facade eaves.
    if viewpoint == "on_roof" and roof_frac >= 0.15 and not callouts:
        return [], False

    depth = max(14, h // 5)
    below_eave = _lower_eave_search_band(roof, depth=depth, target_building_box=target_building_box)

    facade_cornice = np.zeros((h, w), dtype=bool)
    if viewpoint == "bottom_up_deferred" and roof_frac < 0.005:
        gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        sky_like = (gray_u8 >= 195) & (cv2.morphologyEx(gray_u8, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) <= 8)
        facade_cornice[: int(0.60 * h), :] = ~sky_like[: int(0.60 * h), :]

    search = (below_eave | facade_cornice) & (~excluded)
    for x1, y1, x2, y2 in callouts:
        search[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True
    search &= ~excluded

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx_abs = np.abs(cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16.0)
    gy_abs = np.abs(cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 16.0)

    rf = rgb.astype(np.int16)
    neutral = (np.ptp(rf, axis=2) <= 40) & ((rf[..., 0] - rf[..., 2]) <= 14)

    span = max(15, w // 25) | 1
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((1, span), np.uint8))
    bright = search & neutral & (gray >= 162) & (contrast >= 28)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
    boxes: list[list[int]] = []

    for i in range(1, n):
        x, y, bw, bh, area = map(int, stats[i])
        if bw < 3 or bh < max(14, h // 45) or not (2.8 <= bh / bw <= 18.0):
            continue
        if not (0.25 <= area / float(bw * bh) <= 0.80):
            continue

        in_callout = any(a <= (x + bw // 2) < c and b <= (y + bh // 2) < d for a, b, c, d in callouts)
        if not in_callout and viewpoint != "bottom_up_deferred":
            roof_above = roof[max(0, y - max(10, h // 32)) : y + 2, max(0, x - 2) : min(w, x + bw + 2)]
            # Reject stray non-roof vertical edges (`00004` tree/street clutter) lacking contiguous roof support above
            min_roof_cols = min(max(6, int(0.35 * bw)), max(1, roof_above.shape[1]))
            if not roof_above.any() or int(roof_above.any(axis=0).sum()) < min_roof_cols:
                continue

        patch = labels[y : y + bh, x : x + bw] == i
        widths = patch.sum(axis=1).astype(np.float32)
        if len(widths) < 9:
            continue
        parts = np.array_split(widths, 3)
        top_w, mid_w, tip_w = float(parts[0].mean()), float(parts[1].mean()), float(parts[2].mean())
        if top_w > mid_w > tip_w and tip_w <= 0.50 * top_w and float(widths.std()) >= 0.6:
            boxes.append([x, y, x + bw, y + bh])

    if callouts:
        col_boxes = _detect_callout_ice_columns(rgb, gray, gx_abs, gy_abs, excluded, callouts)
        for cb in col_boxes:
            if not any(
                max(0, min(cb[2], b[2]) - max(cb[0], b[0])) * max(0, min(cb[3], b[3]) - max(cb[1], b[1])) > 0
                for b in boxes
            ):
                boxes.append(cb)

    cornice_searched = False
    if roof_frac < 0.005 and not callouts and viewpoint in ("bottom_up_deferred", "junk_ood"):
        cornice_boxes = _detect_street_cornice_icicles(rgb, excluded)
        cornice_searched = bool(cornice_boxes)
        for cb in cornice_boxes:
            if not any(
                max(0, min(cb[2], b[2]) - max(cb[0], b[0])) * max(0, min(cb[3], b[3]) - max(cb[1], b[1])) > 0
                for b in boxes
            ):
                boxes.append(cb)

    return boxes, bool(search.any() or cornice_searched)


class NeuralEaveIcicleDetector:
    """Commercial-safe `280x560` neural eave-crop icicle segmenter (OpenVINO IR or PyTorch .pt)."""

    def __init__(self, model_path: Path, threads: int = 4, input_wh: tuple[int, int] = (560, 280)):
        self.model_path = Path(model_path)
        self.input_w, self.input_h = int(input_wh[0]), int(input_wh[1])
        self.backend = "openvino"
        self._req = None
        self._pt_model = None
        self._pt_device = "cpu"

        # Auto-load OOF-calibrated thresholds from sidecar `<stem>.cal.json` or sibling `bundle_manifest.sha256.json`
        self.default_prob_thresh: float = 0.50
        self.default_presence_thresh: float = 0.55
        self.default_min_peak_prob: float = 0.62
        self.default_min_box_area: int = 36
        self.calibration_source: str | None = None
        self._load_sidecar_calibration()

        if self.model_path.suffix.lower() in {".pt", ".pth"}:
            import torch
            from ..training.icicle_trainer import EaveIcicleSegNet

            self.backend = "pytorch"
            self._pt_device = "cuda" if torch.cuda.is_available() else "cpu"
            model = EaveIcicleSegNet(unfreeze_last_n_blocks=0).eval()
            st = torch.load(self.model_path, map_location="cpu", weights_only=False)
            sd = st["model"] if isinstance(st, dict) and "model" in st else st
            model.load_state_dict(sd, strict=True)
            self._pt_model = model.to(self._pt_device)
        else:
            import openvino as ov

            core = ov.Core()
            ov_model = core.read_model(str(self.model_path))
            ov_model.reshape({ov_model.inputs[0]: [1, 3, self.input_h, self.input_w]})
            compiled = core.compile_model(
                ov_model,
                "CPU",
                {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": "1"},
            )
            self._req = compiled.create_infer_request()

    def _load_sidecar_calibration(self) -> None:
        candidates = [
            self.model_path.with_name(f"{self.model_path.stem}.cal.json"),
            self.model_path.parent / "bundle_manifest.sha256.json",
            self.model_path.parent.parent / "bundle_manifest.sha256.json",
        ]
        for cp in candidates:
            if not cp.is_file():
                continue
            try:
                raw = json.loads(cp.read_text(encoding="utf-8"))
                cal = raw.get("calibration") if isinstance(raw.get("calibration"), dict) else raw
                if isinstance(cal, dict) and any(k in cal for k in ("presence_thresh", "prob_thresh", "min_peak_prob")):
                    if "prob_thresh" in cal:
                        self.default_prob_thresh = float(cal["prob_thresh"])
                    if "presence_thresh" in cal:
                        self.default_presence_thresh = float(cal["presence_thresh"])
                    if "min_peak_prob" in cal:
                        self.default_min_peak_prob = float(cal["min_peak_prob"])
                    if "min_box_area" in cal:
                        self.default_min_box_area = max(16, int(cal["min_box_area"]))
                    self.calibration_source = str(cp)
                    return
            except Exception:
                continue

    def _infer_crop(self, crop_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        im = Image.fromarray(crop_rgb).resize((self.input_w, self.input_h), Image.Resampling.BILINEAR)
        arr = (np.asarray(im, dtype=np.float32) / 255.0 - _MEAN) / _STD
        inp = np.transpose(arr, (2, 0, 1))[None, ...]

        if self.backend == "pytorch" and self._pt_model is not None:
            import torch

            with torch.inference_mode():
                out = self._pt_model(torch.from_numpy(inp).to(self._pt_device))
                prob_map = torch.sigmoid(out["seg_logits"][0, 0].float()).cpu().numpy()
                pres = float(torch.sigmoid(out["presence_logit"][0].float()).cpu().item())
            return prob_map, pres

        outs = [
            np.asarray(v).copy()
            for v in self._req.infer({0: inp}, share_inputs=False, share_outputs=False).values()
        ]
        seg_arr = next(a for a in outs if a.ndim == 4)[0, 0].astype(np.float32)
        if float(seg_arr.min()) < 0.0 or float(seg_arr.max()) > 1.0:
            seg_arr = 1.0 / (1.0 + np.exp(-np.clip(seg_arr, -40.0, 40.0)))
        pres_arr = next((a for a in outs if a.size == 1), None)
        if pres_arr is not None:
            pv = float(pres_arr.ravel()[0])
            pres = float(1.0 / (1.0 + np.exp(-max(-40.0, min(40.0, pv))))) if (pv < 0.0 or pv > 1.0) else pv
        else:
            pres = float(prob_map.max()) if (prob_map := seg_arr).size else 0.0
        return seg_arr, pres

    def predict(
        self,
        rgb: np.ndarray,
        roof: np.ndarray,
        excluded: np.ndarray,
        callouts: list[list[int]],
        target_building_box: list[int] | None = None,
        viewpoint: str = "elevated_oblique",
        prob_thresh: float | None = None,
        presence_thresh: float | None = None,
        min_peak_prob: float | None = None,
    ) -> tuple[list[list[int]], bool]:
        """Run neural eave-crop icicle segmentation coupled to the target building envelope."""
        eff_prob = float(self.default_prob_thresh if prob_thresh is None else prob_thresh)
        eff_pres = float(self.default_presence_thresh if presence_thresh is None else presence_thresh)
        eff_peak = float(self.default_min_peak_prob if min_peak_prob is None else min_peak_prob)
        eff_area = int(self.default_min_box_area)

        h, w = rgb.shape[:2]
        filtered_calls = filter_callouts_to_target_building(callouts, target_building_box)
        roof_frac = float(roof.mean()) if roof.size else 0.0
        # Close-up on_roof worker photos look across flat/standing-seam roof sheets, not underneath facade eaves.
        if viewpoint == "on_roof" and roof_frac >= 0.15 and not filtered_calls:
            return [], False
        strip = extract_target_eave_strip_box(h, w, roof, target_building_box, filtered_calls, viewpoint)
        if strip is None:
            if roof_frac < 0.005 and not filtered_calls and viewpoint in ("bottom_up_deferred", "junk_ood"):
                cboxes = _detect_street_cornice_icicles(rgb, excluded)
                return cboxes, bool(cboxes)
            return [], False

        sx0, sy0, sx1, sy1 = strip
        crop_rgb = rgb[sy0:sy1, sx0:sx1]
        crop_excl = excluded[sy0:sy1, sx0:sx1]
        prob_s, pres_p = self._infer_crop(crop_rgb)
        cw, ch = sx1 - sx0, sy1 - sy0
        prob = cv2.resize(prob_s, (cw, ch), interpolation=cv2.INTER_LINEAR)

        boxes: list[list[int]] = []
        if pres_p >= eff_pres and (float(prob_s.max()) if prob_s.size else 0.0) >= eff_peak:
            bin_m = ((prob >= eff_prob) & (~crop_excl)).astype(np.uint8)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m)
            min_bh = max(10, h // 55)
            # Scale calibrated 280x560 area threshold smoothly to native crop pixel scale
            area_scale = float(cw * ch) / float(self.input_w * self.input_h)
            min_comp_area = max(24, int(round(eff_area * max(0.5, min(2.0, area_scale)))))
            for cid in range(1, n):
                x, y, bw, bh, area = map(int, stats[cid])
                if bh < min_bh or bw < 4 or area < min_comp_area:
                    continue
                comp_probs = prob[y : y + bh, x : x + bw][labels[y : y + bh, x : x + bw] == cid]
                if comp_probs.size == 0 or float(comp_probs.max()) < eff_peak:
                    continue
                gx1, gy1 = max(0, sx0 + x), max(0, sy0 + y)
                gx2, gy2 = min(w, sx0 + x + bw), min(h, sy0 + y + bh)
                if target_building_box is not None:
                    bx0, by0, bx1, by1 = target_building_box
                    cx, cy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
                    if not (bx0 <= cx <= bx1 and by0 <= cy <= by1):
                        continue
                boxes.append([gx1, gy1, gx2, gy2])

        # Also check confirmed filtered callouts so thin fluted curtains aren't missed
        if filtered_calls:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            gx_abs = np.abs(cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16.0)
            gy_abs = np.abs(cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 16.0)
            for cb in _detect_callout_ice_columns(rgb, gray, gx_abs, gy_abs, excluded, filtered_calls):
                if not any(
                    max(0, min(cb[2], b[2]) - max(cb[0], b[0])) * max(0, min(cb[3], b[3]) - max(cb[1], b[1])) > 0
                    for b in boxes
                ):
                    boxes.append(cb)

        return boxes, True

