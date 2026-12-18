"""Russian evidence JPEG renderer with distinct snow, icicle, review, and OOD banners."""
from __future__ import annotations

import io
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BANNER_RGB = {
    "cleared": (27, 138, 90),
    "violation_snow": (198, 40, 40),
    "violation_icicle": (216, 67, 21),
    "needs_human_review": (202, 118, 12),
    "rejected_ood": (71, 85, 105),
}


def pick_cyrillic_font(size: int, bold: bool = False):
    paths = (
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        )
        if bold
        else (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        )
    )
    for p in paths:
        if os.path.isfile(p):
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def render_evidence_jpeg(
    rgb: np.ndarray,
    verdict: dict,
    feats: dict,
    roi_poly: list[list[int]] | None,
) -> bytes:
    """Render snow violations in red, icicle detections in cyan-blue, and target ROI in emerald."""
    out = rgb.copy()
    h, w = out.shape[:2]
    lw = max(2, round(min(h, w) / 360))
    code = verdict["verdict_code"]

    thin_frost = feats.get("thin_frost_mask")
    if thin_frost is not None and thin_frost.any():
        out[thin_frost] = np.rint(out[thin_frost] * 0.72 + np.array([80, 185, 245], np.float32) * 0.28).astype(np.uint8)

    if code == "violation_snow":
        viol = feats["viol_mask"]
        if viol.any():
            out[viol] = np.rint(out[viol] * 0.52 + np.array([235, 50, 50], np.float32) * 0.48).astype(np.uint8)
            cnts, _ = cv2.findContours(viol.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, (255, 60, 60), lw, cv2.LINE_AA)

    for x1, y1, x2, y2 in verdict["icicle_boxes_xyxy"]:
        cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), (0, 180, 255), max(2, lw + 1))

    if roi_poly:
        poly = np.asarray(roi_poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [poly], True, (52, 211, 153), thickness=max(2, lw), lineType=cv2.LINE_AA)

    banner_key = "rejected_ood" if verdict.get("is_ood") else code
    banner_color = BANNER_RGB.get(banner_key, (71, 85, 105))

    s = max(0.75, min(1.30, w / 960.0))
    hh, fh = int(46 * s), int(34 * s)
    canvas = Image.new("RGB", (w, h + hh + fh), (24, 24, 28))
    canvas.paste(Image.fromarray(out), (0, hh))

    dr = ImageDraw.Draw(canvas)
    dr.rectangle([(0, 0), (w - 1, hh - 1)], fill=banner_color)
    ft = pick_cyrillic_font(max(14, int(19 * s)), bold=True)
    fm = pick_cyrillic_font(max(12, int(14 * s)), bold=False)

    conf_pct = round(verdict["decision_confidence"] * 100)
    dr.text(
        (int(12 * s), int(10 * s)),
        f"{verdict['verdict_ru']} | Уверенность: {conf_pct}%",
        fill=(255, 255, 255),
        font=ft,
    )
    sm = verdict["shape_metrics"]
    frost_part = (
        f"Иней: {verdict.get('thin_frost_on_roof_pct', 0.0):.1f}% • "
        if verdict.get("is_4class_corn")
        else ""
    )
    meta = (
        f"Снег: {verdict['snow_area_on_roof_pct']:.1f}% • "
        f"{frost_part}"
        f"Купол: {sm.get('matte_dome_in_snow', 0.0)*100:.0f}% • "
        f"Край: {sm['eave_edge_contact']:.2f} • "
        f"Сосульки: {'ДА' if verdict['icicles_detected'] else 'нет'} • "
        f"{verdict['viewpoint_ru']} • "
        f"{verdict['timing_ms']['total_ms']:.0f} мс"
    )
    dr.text((int(12 * s), hh + h + int(8 * s)), meta, fill=(230, 232, 236), font=fm)

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=90, subsampling=2)
    return buf.getvalue()
