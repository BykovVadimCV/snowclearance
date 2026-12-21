# SnowClearance (`v4.0-phase1`)

Production CPU-only (`0 MiB` GPU VRAM, OpenVINO INT8) rooftop snow-clearance and facade/eave icicle inspection engine aligned with **Moscow Housing Maintenance Standard ЖНМ-2005/04** (Resolution № 892-ПП):

1. **No heavy snow accumulation or dangerous snowbanks near the roof edge / eaves** — while permitting legal `< 5 cm` protective winter frost/residue where standing-seam ribs and roof metal remain visible (ЖНМ-2005/04 Clause 5.2).
2. **No large icicles or cornice snow overhangs** — evaluating eave search bands, street-level `bottom_up_deferred` facade views, and inspector defect callout boxes (`violation_icicle`).

## Key Phase 1 Upgrades Over `v3.3`

- **Concave-Safe 4-Tier ROI & Callout Router (`snowclearance.geometry.roi_router`):** Uses `cv2.RETR_CCOMP` inner-hole extraction and viewport-border bridging without `cv2.convexHull` distortion, separating non-rectangular customer target-roof outlines (`red`, `magenta`, `cyan`) from axis-aligned rectangular inspector icicle/drainpipe callout boxes while rejecting solid orange PPE vests and red shovels.
- **Multi-Component, Panel-Bridged & Eave-Zone Geometry (`snowclearance.geometry.eave_features`):** Evaluates all credible roof components ranked by area × certainty (eliminating lower-centroid foreground misselection), bridges narrow `2–6 px` standing-seam rib dividers, and explicitly grades outer/lower eave-rim accumulation.
- **Sub-Mask Two-Flux Snow Optics & Wide-Band Seam Triad (`snowclearance.geometry.seam_descriptors`):** Combines Perovich matte snow-dome albedo/gradient smoothness (`rel_lum >= 0.76`, `grad <= 7.5`), multi-patch `256×256` wide-band Radon periodicity (`5..96 px` seam lags), and LSD parallel standing-seam rib detection to clear `< 5 cm` frosty standing-seam roofs without suppressing heavy snow recall.
- **Zero-FLOP 768-D DINOv2 Patch-Token Stacked Judge (`snowclearance.inference.stacked_judge`):** Consumes the 4th OpenVINO output (`[1, 384, 37, 37]` patch tokens) alongside 23 scale-normalized geometry features, removes the unsafe 25% `cls_ood` street-snow bypass, fixes inverted `0%` confidence banners, and promotes confirmed eave/callout icicles to violations.
- **Hardened FastAPI & Memory Hygiene (`snowclearance.service.app`):** Thread-locked OpenVINO inference, `libjemalloc2` preloading, bounded `CPU_RUNTIME_CACHE_CAPACITY`, non-blocking background audit logging, SHA-256 model bundle verification (`configs/bundle_manifest.sha256.json`), and glyph-baseline OSD masking.

## Quickstart

Place `snowclearance_v8_2_final_corn392.xml` and `.bin` (or `snowclearance_v8_1_phase2_corn392.xml` + `.bin`) in `./models/` (kept out of Git per `.gitignore`):

```bash
pip install -r requirements.txt
pip install --no-deps -e .
pytest -v
python inspect_photo.py path/to/photo.jpg --evidence out_evidence.jpg
python batch_inspect.py path/to/folder --out-dir inspection_out
```

Run the production FastAPI service directly or pinned to 4 physical P-cores via Docker:

```bash
uvicorn snowclearance.service.app:app --host 0.0.0.0 --port 8080 --workers 1
# or:
docker compose up --build
```
