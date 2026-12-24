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

- **Depth-Aware Fused Roof Verifier, Depth-Plane Isolation & Ground Veto (`snowclearance.inference.roof_verifier`, `snowclearance.geometry.eave_features`):** Optionally fuses `v8.2`/`v9` roof logits + frozen `28×28` DINOv2 patch tokens + Apache-2.0 `Depth Anything V2 Small` (`294×294`) with a mutual-background veto, OpenVINO patch-token ground/parking-lot veto (`1152-D` legacy or upgraded depth-aware `776-D`), inverse-depth foreground target-building isolation (excluding distant background roofs), depth-verified narrow eave/visor overhang rescue, and optional per-camera `bare_roof_luma_p50` reference anchors in `camera_rois.json`.
- **Icicle & Callout Detection (`snowclearance.geometry.roi_router`, `snowclearance.inference.icicle_detector`):** Detects axis-aligned boxes, compact red circles/ovals, and red pointer arrows as icicle inspection hints (preserving facade/narrow-eave callouts when visible roof `< 2.5%`), paired with either the heuristic eave comb detector or the `EaveIcicleSegNet (280×560)` INT8 OpenVINO model.
- **Strict-Binary Benchmark Harness (`evaluate_benchmark.py` / `snowclearance.diagnostics.benchmark`):** Evaluates `good/` (cleared) vs `bad/` (violation) directories or `.zip` archives with accuracy, balanced accuracy, violation recall, cleared specificity, ROC-AUC, PR-AUC, Brier score, and ECE.

## Quickstart

Place `snowclearance_v9_corn392.xml` + `.bin` (or `snowclearance_v8_2_final_corn392.xml` + `.bin`) and optional verifier/icicle artifacts (`depth_anything_v2_small.onnx`, `roof_verifier_{interior,edge}.npz`, `roof_verifier_fusion.npy`, `ground_token_veto.{xml,bin}`, `icicle_eave_v1_int8.{xml,bin}`) in `./models/` (kept out of Git per `.gitignore`):

```bash
pip install -r requirements.txt
pip install --no-deps -e .
pytest -v
python inspect_photo.py path/to/photo.jpg --evidence out_evidence.jpg
python batch_inspect.py path/to/folder --out-dir inspection_out
python evaluate_benchmark.py path/to/benchmark.zip --out-dir benchmark_eval_out
```

## Parallel Colab GPU Retraining Notebooks

Five independent, resumable Colab GPU notebooks live in `notebooks/` and can run **in parallel** in separate Colab tabs (writing to separate Drive output folders and strictly dHash-excluding `benchmark.zip`):

1. `notebooks/RoofCheck_Retrain_01_Ground_Parking_Veto.ipynb` — Trains the upgraded `776-D` depth-aware ground/parking-lot veto MLP (`ground_token_veto.{xml,bin}`) + refreshed `roof_verifier_edge.npz`.
2. `notebooks/RoofCheck_Retrain_02_Snow_Frost_CORN_Distill.ipynb` — Frost-balanced multi-teacher 4-class CORN distillation (`v9_v3`) combining `unified_vlm_triage`, balanced `client_synth_v2` (`2,499` frames), `616×616` binary snow teacher + `v8.2` KL teacher anchor, and stratified head-protected INT8 export -> `snowclearance_v9_corn392.{xml,bin}`.
3. `notebooks/RoofCheck_Retrain_03_Phase2_Stacked_Judge_And_Calibration.ipynb` — Fits out-of-fold `configs/phase2_stacked_judge.json` (`768-D` ROI DINOv2 tokens + 23 geometry/seam features) + balanced Beta calibration (auto-targeting `v9_v3` when available).
4. `notebooks/RoofCheck_Retrain_04_Icicle_Eave_SegNet.ipynb` — Trains `EaveIcicleSegNet (280×560)` directly on the pre-mined `3,945` eave crops (`icicle_eave_v2_small_vert/icicle_eave_manifest.jsonl`) with precision-balanced sampling and head-protected INT8 export -> `icicle_eave_v1_int8.{xml,bin}`.
5. `notebooks/RoofCheck_Retrain_06_HighRes_Crop_And_Balanced_Judge.ipynb` — Trains a balanced `3,500+`-frame (`unified_vlm_triage` + `client_synth_v2`) out-of-fold Phase-2 stacked judge (`phase2_stacked_judge_v3.json`) targeting `on_roof` residual frost and distant small roofs.

Run the production FastAPI service directly or pinned to 4 physical P-cores via Docker:

```bash
uvicorn snowclearance.service.app:app --host 0.0.0.0 --port 8080 --workers 1
# or:
docker compose up --build
```
