"""4-Tier ROI & 5-Signal Customer-ROI vs. Inspector-Callout Disambiguator.

Fixes Defect C-03:
  1) Uses raw chromatic-excess strokes + `cv2.RETR_CCOMP` inner-hole contours WITHOUT `cv2.convexHull`,
     preserving concave L/U-shaped customer roof polygons (`2be7be52`, `6b50c7db`) and blurry CCTV boxes (`68542f72`, `1878ec57`).
  2) Closes viewport-border-clipped outlines (`6b737688` touching PTZ sidebar, `42353c0c` touching frame edge).
  3) Restricts inspector defect callouts strictly to axis-aligned rectangles (`is_axis_box`) while accepting
     non-rectangular customer polygons/lassos even when distant CCTV FPN roof recall is low.
"""
from __future__ import annotations

import cv2
import numpy as np


def apply_soft_eave_ring(roi_mask: np.ndarray, soft_eave_frac: float) -> np.ndarray:
    total_px = int(roi_mask.sum())
    if total_px <= 0:
        return roi_mask
    k = max(5, int(round(min(roi_mask.shape) * soft_eave_frac)))
    inner = cv2.erode(
        roi_mask.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        iterations=1,
    )
    # If customer/inspector already outlined a narrow eave ribbon rather than the whole roof, do not hollow it out
    if int((inner > 0).sum()) < int(0.28 * total_px):
        return roi_mask
    ring = roi_mask & (inner == 0)
    return ring if ring.any() else roi_mask


def _axis_aligned_rect_score(poly_area: float, cnt: np.ndarray, bw: int, bh: int) -> tuple[float, float]:
    bbox_area = float(max(bw * bh, 1))
    rect_ratio = poly_area / bbox_area
    (_, _), (rw, rh), angle = cv2.minAreaRect(cnt)
    min_rect_ratio = poly_area / float(max(rw * rh, 1.0))
    ang_mod = abs(angle) % 90.0
    axis_dev = min(ang_mod, 90.0 - ang_mod)
    return max(rect_ratio, min_rect_ratio if axis_dev <= 4.5 else rect_ratio), axis_dev


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0:
        return 0.0
    area_a = float(max((a[2] - a[0]) * (a[3] - a[1]), 1))
    area_b = float(max((b[2] - b[0]) * (b[3] - b[1]), 1))
    return inter / (area_a + area_b - inter)


def _dedup_boxes(boxes: list[list[int]], iou_thresh: float = 0.50) -> list[list[int]]:
    kept: list[list[int]] = []
    for box in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        if all(_bbox_iou(box, prev) < iou_thresh for prev in kept):
            kept.append(box)
    return kept


def _bridge_viewport_border_contacts(closed_u8: np.ndarray, active_box: tuple[int, int, int, int]) -> np.ndarray:
    """If a single connected stroke touches two points on the same viewport edge, bridge along that edge."""
    vx0, vy0, vx1, vy1 = active_box
    out = closed_u8.copy()
    margin = 6
    n, lbls, stats, _ = cv2.connectedComponentsWithStats(closed_u8)
    h, w = closed_u8.shape
    for cid in range(1, n):
        if int(stats[cid, cv2.CC_STAT_AREA]) < 120:
            continue
        comp = lbls == cid
        # Left viewport edge
        ys_l = np.flatnonzero(comp[:, vx0 : min(w, vx0 + margin)].any(axis=1))
        if len(ys_l) >= 2 and (ys_l[-1] - ys_l[0]) >= 25:
            out[ys_l[0] : ys_l[-1] + 1, vx0 : min(w, vx0 + 2)] = 1
        # Right viewport edge
        ys_r = np.flatnonzero(comp[:, max(0, vx1 - margin) : vx1].any(axis=1))
        if len(ys_r) >= 2 and (ys_r[-1] - ys_r[0]) >= 25:
            out[ys_r[0] : ys_r[-1] + 1, max(0, vx1 - 2) : vx1] = 1
        # Bottom viewport edge
        xs_b = np.flatnonzero(comp[max(0, vy1 - margin) : vy1, :].any(axis=0))
        if len(xs_b) >= 2 and (xs_b[-1] - xs_b[0]) >= 25:
            out[max(0, vy1 - 2) : vy1, xs_b[0] : xs_b[-1] + 1] = 1
        # Top viewport edge
        xs_t = np.flatnonzero(comp[vy0 : min(h, vy0 + margin), :].any(axis=0))
        if len(xs_t) >= 2 and (xs_t[-1] - xs_t[0]) >= 25:
            out[vy0 : min(h, vy0 + 2), xs_t[0] : xs_t[-1] + 1] = 1
    return out


def _detect_red_arrow_hint_boxes(
    red_arrow_ink: np.ndarray,
    existing_boxes: list[list[int]],
    h: int,
    w: int,
    red_color: np.ndarray | None = None,
    zone: np.ndarray | None = None,
) -> list[list[int]]:
    """Detect isolated pure-red inspector pointer arrows (asymmetric arrowheads) and emit icicle boxes at their tips."""
    if red_color is not None:
        active_red = red_color[zone] if (zone is not None and zone.any()) else red_color
        # Red-brick / red-painted facades cover >10% of the viewport, whereas drawn ink strokes cover <3%
        if active_red.size and float(active_red.mean()) > 0.10:
            return []

    img_area = float(max(h * w, 1))
    rem = red_arrow_ink.astype(np.uint8).copy()
    for x1, y1, x2, y2 in existing_boxes:
        rem[max(0, y1 - 4) : min(h, y2 + 4), max(0, x1 - 4) : min(w, x2 + 4)] = 0
    if int(rem.sum()) < 35:
        return []

    # Strip solid painted surfaces (brick walls, roofs, signs) thicker than a drawn stroke
    thick_core = cv2.erode(rem, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    if thick_core.any():
        rem = rem & (1 - cv2.dilate(thick_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))))
    if int(rem.sum()) < 35:
        return []

    conn = cv2.morphologyEx(rem, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lbls, stats, _ = cv2.connectedComponentsWithStats(conn)
    hints: list[list[int]] = []
    for cid in range(1, n):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 35 or area > int(0.012 * img_area):
            continue
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        span = float(np.hypot(bw, bh))
        if span < 26.0 or span > 0.35 * float(max(h, w)):
            continue
        comp = lbls == cid
        if red_color is not None:
            comp_u8 = comp.astype(np.uint8)
            ext_outer = cv2.dilate(comp_u8, np.ones((27, 27), np.uint8)) > 0
            ext_inner = cv2.dilate(comp_u8, np.ones((9, 9), np.uint8)) > 0
            ext_ring = ext_outer & (~ext_inner)
            if zone is not None:
                ext_ring &= zone
            if ext_ring.any() and float(red_color[ext_ring].mean()) > 0.15:
                continue
        ys, xs = np.nonzero(comp)
        if len(xs) < 25:
            continue
        pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
        pts_c = pts - pts.mean(axis=0, keepdims=True)
        cov = (pts_c.T @ pts_c) / float(len(pts))
        eigvals = np.linalg.eigvalsh(cov)
        major = float(np.sqrt(max(eigvals[-1], 1e-6)))
        minor = float(np.sqrt(max(eigvals[0], 1e-6)))
        if (major / minor) < 2.2:
            continue
        _, _, vt = np.linalg.svd(pts_c, full_matrices=False)
        axis = vt[0]
        perp_axis = vt[1]
        proj = pts_c @ axis
        perp = pts_c @ perp_axis
        p_min, p_max = float(proj.min()), float(proj.max())
        cut = 0.28 * (p_max - p_min)
        m_lo = proj <= p_min + cut
        m_hi = proj >= p_max - cut
        n_lo = int(m_lo.sum())
        n_hi = int(m_hi.sum())
        if n_lo < 5 or n_hi < 5:
            continue
        mass_asym = float(max(n_lo, n_hi)) / float(max(min(n_lo, n_hi), 1))
        w_lo = float(np.ptp(perp[m_lo]))
        w_hi = float(np.ptp(perp[m_hi]))
        width_asym = float(max(w_lo, w_hi)) / float(max(min(w_lo, w_hi), 1.0))
        # A real arrow has both wider arrowhead spread and higher pixel mass at its tip vs tail
        if mass_asym < 1.30 or width_asym < 1.80:
            continue
        if w_lo >= w_hi:
            tip_idx = int(np.argmin(proj))
            dir_v = -axis
        else:
            tip_idx = int(np.argmax(proj))
            dir_v = axis
        tx, ty = float(pts[tip_idx, 0]), float(pts[tip_idx, 1])
        cx = int(round(tx + dir_v[0] * max(16.0, 0.35 * span)))
        cy = int(round(ty + dir_v[1] * max(12.0, 0.25 * span)))
        half_w = max(18, min(int(0.08 * w), int(round(0.45 * span))))
        half_h = max(32, min(int(0.18 * h), int(round(0.95 * span))))
        bx1, by1 = max(0, cx - half_w), max(0, cy - half_h)
        bx2, by2 = min(w, cx + half_w), min(h, cy + half_h)
        if (bx2 - bx1) >= 16 and (by2 - by1) >= 24:
            hints.append([bx1, by1, bx2, by2])
    return hints


def _classify_candidates_and_hints(
    candidates: list[dict],
    red_arrow_ink: np.ndarray,
    h: int,
    w: int,
    red_color: np.ndarray | None = None,
    zone: np.ndarray | None = None,
) -> tuple[list[list[int]], list[tuple[float, dict]]]:
    callout_boxes: list[list[int]] = []
    roof_roi_cands: list[tuple[float, dict]] = []

    for c in candidates:
        is_axis_box = (c["rect_ratio"] >= 0.85) and (c["axis_dev"] <= 4.5)
        bw = int(c["bbox"][2] - c["bbox"][0])
        bh = int(c["bbox"][3] - c["bbox"][1])
        is_vertical_sliver = (c["aspect"] <= 1.05) and (c["area_frac"] <= 0.075) and (bw <= int(0.24 * w)) and (bh <= int(0.50 * h))
        is_tall_facade_callout = (
            c["cname"] == "red"
            and (c["aspect"] <= 0.78)
            and (c["area_frac"] <= 0.35)
            and (c["roof_overlap"] < 0.42)
        )
        is_compact_callout = (c["aspect"] <= 1.25) and (c["area_frac"] <= 0.025) and (bw <= int(0.18 * w))
        circularity = (4.0 * float(np.pi) * float(c["poly_area"])) / max(float(c["perim"]) ** 2, 1.0)
        is_compact_circle_callout = (
            c["cname"] == "red"
            and (0.60 <= circularity <= 1.15)
            and (0.55 <= c["aspect"] <= 1.65)
            and (0.002 <= c["area_frac"] <= 0.045)
            and (bw <= int(0.22 * w))
            and (bh <= int(0.32 * h))
            and (c["roof_overlap"] < 0.25)
        )
        is_large_red_oval_callout = (
            c["cname"] == "red"
            and (0.78 <= circularity <= 1.15)
            and (c["rect_ratio"] < 0.85)
            and (0.50 <= c["aspect"] <= 1.65)
            and (0.045 < c["area_frac"] <= 0.28)
            and (c["roof_overlap"] < 0.40)
        )
        captures_roof = (
            (c["roof_overlap"] >= 0.16 and c["roof_frame_frac"] >= 0.008)
            or (c["roof_frame_frac"] >= 0.022)
            or (c["roof_capture_frac"] >= 0.25 and c["roof_frame_frac"] >= 0.006)
        )
        looks_like_roof_box = captures_roof and (c["roof_overlap"] >= 0.42) and (c["aspect"] > 0.85)

        is_callout = (
            (is_axis_box and (is_vertical_sliver or is_compact_callout or is_tall_facade_callout))
            or is_compact_circle_callout
            or is_large_red_oval_callout
        ) and (not looks_like_roof_box)

        if is_callout:
            callout_boxes.append(c["bbox"])
            continue

        is_eave_strip_poly = (
            not is_axis_box
            and c["area_frac"] >= 0.0035
            and (0.08 <= c["aspect"] <= 16.0)
            and c["perim_cov"] >= 0.70
            and (c["roof_in_roi"] >= 16 or (c["cname"] == "green" and c["is_hole"]))
        )
        valid_customer_roi = (
            c["area_frac"] >= 0.013
            and (0.25 <= c["aspect"] <= 7.5)
            and (captures_roof or (not is_axis_box and c["is_hole"] and c["area_frac"] >= 0.013 and c["roof_in_roi"] >= 50))
        ) or is_eave_strip_poly
        if valid_customer_roi:
            poly_bonus = 1.30 if not is_axis_box else 0.90
            hole_bonus = 1.15 if c["is_hole"] else 1.0
            score = (c["roof_in_roi"] + 0.25 * c["poly_area"]) * c["perim_cov"] * poly_bonus * hole_bonus
            roof_roi_cands.append((score, c))

    if not roof_roi_cands:
        arrow_hints = _detect_red_arrow_hint_boxes(
            red_arrow_ink, callout_boxes, h, w, red_color=red_color, zone=zone
        )
        callout_boxes = _dedup_boxes(callout_boxes + arrow_hints)
    return callout_boxes, roof_roi_cands


def resolve_roi_and_callouts(
    rgb: np.ndarray,
    fpn_roof_mask: np.ndarray,
    explicit_polygon: list[list[float]] | None,
    camera_roi_polygon: list[list[float]] | None,
    use_auto_roi: bool,
    roof_type: str,
    input_size: int,
    soft_eave_frac: float,
    top_bar_h: int = 0,
    ov_mask: np.ndarray | None = None,
    allow_arrow_hints: bool = True,
) -> dict:
    h, w = rgb.shape[:2]
    img_area = float(h * w)
    total_fpn_roof = max(int(fpn_roof_mask.sum()), 1)

    for src_tag, poly_in in (
        ("tier1_api_polygon", explicit_polygon),
        ("tier1_camera_registry", camera_roi_polygon),
    ):
        if poly_in and len(poly_in) >= 3:
            poly = np.asarray(poly_in, dtype=np.int32).reshape(-1, 1, 2)
            poly[..., 0] = np.clip(poly[..., 0], 0, w - 1)
            poly[..., 1] = np.clip(poly[..., 1], 0, h - 1)
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m, [poly], 1)
            mask = m > 0
            if mask.any():
                if roof_type == "soft":
                    mask = apply_soft_eave_ring(mask, soft_eave_frac)
                return {
                    "roi_mask": mask,
                    "roi_poly": poly.reshape(-1, 2).tolist(),
                    "roi_source": src_tag,
                    "ink_rim_mask": np.zeros((h, w), dtype=bool),
                    "inspector_callout_boxes_xyxy": [],
                }

    if not use_auto_roi:
        return {
            "roi_mask": None,
            "roi_poly": None,
            "roi_source": "full_frame_fpn",
            "ink_rim_mask": np.zeros((h, w), dtype=bool),
            "inspector_callout_boxes_xyxy": [],
        }

    rf = rgb.astype(np.int16)
    R, G, B = rf[..., 0], rf[..., 1], rf[..., 2]

    zone = np.ones((h, w), dtype=bool)
    if top_bar_h > 0:
        zone[: min(h, top_bar_h + 2), :] = False
    if ov_mask is not None:
        zone &= ~ov_mask
        # Compute active non-sidebar viewport bounding box (handles PTZ UI frames like 6b737688)
        active = ~ov_mask
        ys_a, xs_a = np.nonzero(active)
        active_box = (
            (int(xs_a.min()), int(ys_a.min()), int(xs_a.max()) + 1, int(ys_a.max()) + 1)
            if len(xs_a) > 0
            else (0, top_bar_h, w, h)
        )
    else:
        active_box = (0, top_bar_h, w, h)

    # Pure chromatic excess (no gradient cutoff that shatters blurry 1-2px or flat-interior thick strokes;
    # solid colored objects like shovels/PPE/brick walls are rejected by G-B hue, hollow-core & exterior-ring checks)
    red_color = (R >= 125) & (R - np.maximum(G, B) >= 48) & ((G - B) <= 36) & ((B - G) <= 44)
    mag_color = ((np.minimum(R, B) - G) >= 34) & (R >= 105) & (B >= 105)
    cyan_color = ((np.minimum(G, B) - R) >= 36) & (B >= 110) & (G >= 98)
    green_color = (G >= 140) & ((G - np.maximum(R, B)) >= 45)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    grow_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidates: list[dict] = []

    for cname, raw_col in (
        ("red", red_color),
        ("magenta", mag_color),
        ("cyan", cyan_color),
        ("green", green_color),
    ):
        st = raw_col & zone
        if int(st.sum()) < 45:
            continue
        closed = cv2.morphologyEx(st.astype(np.uint8), cv2.MORPH_CLOSE, close_k)
        bridged = _bridge_viewport_border_contacts(closed, active_box)

        padded = cv2.copyMakeBorder(bridged, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cnts, hier = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            continue

        near = cv2.dilate(bridged, np.ones((11, 11), np.uint8))
        seen_bboxes: list[list[int]] = []

        order = [i for i in range(len(cnts)) if hier[0][i][3] >= 0] + [
            i for i in range(len(cnts)) if hier[0][i][3] < 0
        ]

        for idx in order:
            is_hole = hier[0][idx][3] >= 0
            cnt = cnts[idx] - 1
            cnt[..., 0] = np.clip(cnt[..., 0], 0, w - 1)
            cnt[..., 1] = np.clip(cnt[..., 1], 0, h - 1)

            raw_area = float(cv2.contourArea(cnt))
            if not (0.002 * img_area <= raw_area <= 0.88 * img_area):
                continue

            fill = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(fill, [cnt], -1, 1, thickness=-1)
            if is_hole:
                fill = cv2.dilate(fill, grow_k, iterations=1)
            fill_b = fill > 0
            poly_area = float(fill_b.sum())
            area_frac = poly_area / img_area
            if not (0.002 <= area_frac <= 0.88):
                continue

            c_ext, _ = cv2.findContours(fill, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not c_ext:
                continue
            poly_cnt = max(c_ext, key=cv2.contourArea)
            x, y, bw, bh = cv2.boundingRect(poly_cnt)
            bbox = [int(x), int(y), int(x + bw), int(y + bh)]
            if any(_bbox_iou(bbox, sb) > 0.80 for sb in seen_bboxes):
                continue

            # Hollow-outline verification (blocks solid red shovels, signs, vehicles, brick walls)
            stroke_density = float((st & fill_b).sum()) / max(poly_area, 1.0)
            perim = max(float(cv2.arcLength(poly_cnt, True)), 1.0)
            approx = cv2.approxPolyDP(poly_cnt, 0.012 * perim, True)
            ring_cnt = poly_cnt if is_hole else approx
            ring_u8 = cv2.drawContours(np.zeros((h, w), np.uint8), [ring_cnt], -1, 1, 1)
            perim_cov = float(near[ring_u8 > 0].mean()) if (ring_u8 > 0).any() else 0.0

            min_cov = 0.55 if is_hole else 0.68
            if stroke_density > 0.38 or perim_cov < min_cov:
                continue

            core = cv2.erode(fill, np.ones((15, 15), np.uint8)) > 0
            if core.any() and float(raw_col[core].mean()) > 0.06:
                continue

            # Exterior-ring check: windows, AC units, or downspouts embedded inside a solid painted/brick wall
            # form non-colored holes whose outer surrounding wall is heavily saturated (`>0.22`), unlike thin ink strokes.
            ext_outer = cv2.dilate(fill, np.ones((25, 25), np.uint8)) > 0
            ext_inner = cv2.dilate(fill, np.ones((9, 9), np.uint8)) > 0
            ext_ring = ext_outer & (~ext_inner) & zone
            if ext_ring.any() and float(raw_col[ext_ring].mean()) > 0.22:
                continue

            seen_bboxes.append(bbox)
            aspect = float(bw) / float(max(bh, 1))
            rect_ratio, axis_dev = _axis_aligned_rect_score(poly_area, poly_cnt, bw, bh)
            roof_in_roi = int((fill_b & fpn_roof_mask).sum())
            roof_overlap = float(roof_in_roi) / max(poly_area, 1.0)
            roof_frame_frac = float(roof_in_roi) / img_area
            roof_capture_frac = float(roof_in_roi) / float(total_fpn_roof)

            candidates.append({
                "cname": cname,
                "is_hole": is_hole,
                "approx": approx,
                "fill_b": fill_b,
                "ring_u8": ring_u8,
                "poly_area": poly_area,
                "area_frac": area_frac,
                "perim": perim,
                "perim_cov": perim_cov,
                "bbox": bbox,
                "aspect": aspect,
                "rect_ratio": rect_ratio,
                "axis_dev": axis_dev,
                "roof_in_roi": roof_in_roi,
                "roof_overlap": roof_overlap,
                "roof_frame_frac": roof_frame_frac,
                "roof_capture_frac": roof_capture_frac,
            })

    # Tier 3: Inspector Callouts (axis-aligned vertical boxes, compact red circles, and pure-red pointer arrows)
    red_arrow_ink = (
        ((R >= 165) & ((R - np.maximum(G, B)) >= 75) & ((G - B) <= 18) & ((B - G) <= 28) & zone)
        if allow_arrow_hints
        else np.zeros((h, w), dtype=bool)
    )
    callout_boxes, roof_roi_cands = _classify_candidates_and_hints(
        candidates, red_arrow_ink, h, w, red_color=red_color, zone=zone
    )

    if not roof_roi_cands:
        return {
            "roi_mask": None,
            "roi_poly": None,
            "roi_source": "full_frame_fpn_callouts_ignored" if callout_boxes else "full_frame_fpn",
            "ink_rim_mask": np.zeros((h, w), dtype=bool),
            "inspector_callout_boxes_xyxy": callout_boxes,
        }

    _, best = max(roof_roi_cands, key=lambda pair: pair[0])
    ink_rim = cv2.dilate(best["ring_u8"], np.ones((5, 5), np.uint8)) > 0
    interior = best["fill_b"] & (~ink_rim)
    eff_mask = interior if interior.any() else best["fill_b"]
    if roof_type == "soft":
        eff_mask = apply_soft_eave_ring(eff_mask, soft_eave_frac)
    poly_pts = best["approx"].reshape(-1, 2).astype(int).tolist()

    return {
        "roi_mask": eff_mask,
        "roi_poly": poly_pts,
        "roi_source": f"tier2_customer_{best['cname']}",
        "ink_rim_mask": ink_rim,
        "inspector_callout_boxes_xyxy": callout_boxes,
    }
