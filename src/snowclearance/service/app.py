"""Production FastAPI service with non-blocking audit logging, Prometheus metrics, and queue backpressure."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import psutil
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from ..config import Config
from ..inference.engine import RoofCheckEngine

REQ_LATENCY = Histogram(
    "roofcheck_request_duration_seconds",
    "End-to-end inspection request duration",
    buckets=(0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
)
INF_LATENCY = Histogram(
    "roofcheck_inference_duration_seconds",
    "OpenVINO model inference duration",
    buckets=(0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
)
SEAM_LATENCY = Histogram(
    "roofcheck_geom_seam_duration_seconds",
    "Scale-aware geometry, snow-optics, icicle & oriented seam duration",
    buckets=(0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.1, 0.2),
)
REQ_TOTAL = Counter("roofcheck_requests_total", "Total inspection requests", ["status"])
ERR_TOTAL = Counter("roofcheck_errors_total", "Total inspection errors", ["reason"])
VERDICT_TOTAL = Counter("roofcheck_verdict_total", "Verdict counts", ["code"])
INFLIGHT = Gauge("roofcheck_inflight_requests", "In-flight requests queued or running")
RSS_BYTES = Gauge("roofcheck_rss_bytes", "Process resident memory in bytes")
VRAM_BYTES = Gauge("roofcheck_vram_bytes", "Process GPU VRAM usage in bytes")

CFG = Config()
PROC = psutil.Process(os.getpid())
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ov-cpu")
LOG_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audit-io")
ENGINE: RoofCheckEngine | None = None
STARTED_AT = time.time()
_INFLIGHT_COUNT = 0
_INFLIGHT_LOCK = asyncio.Lock()


async def _idle_memory_reaper():
    while True:
        await asyncio.sleep(60.0)
        if ENGINE is not None and _INFLIGHT_COUNT == 0:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(EXECUTOR, ENGINE.release_idle_memory_if_needed)
            RSS_BYTES.set(PROC.memory_info().rss)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global ENGINE
    ENGINE = RoofCheckEngine(CFG)
    VRAM_BYTES.set(0)
    RSS_BYTES.set(PROC.memory_info().rss)
    if CFG.audit_log_dir:
        CFG.audit_log_dir.mkdir(parents=True, exist_ok=True)
    reaper = asyncio.create_task(_idle_memory_reaper())
    try:
        yield
    finally:
        reaper.cancel()
        EXECUTOR.shutdown(wait=True)
        LOG_EXECUTOR.shutdown(wait=True)


app = FastAPI(
    title="SnowClearance Inference Service (v4.0 Phase 1 — Moscow Municipal Code ЖНМ-2005/04)",
    version="4.0.0",
    lifespan=lifespan,
)


def _write_audit_log_sync(verdict: dict) -> None:
    if not CFG.audit_log_dir:
        return
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    log_path = CFG.audit_log_dir / f"audit_{day}.jsonl"
    rec = {"ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **verdict}
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _parse_bool(val, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _parse_polygon(raw):
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, list) or len(raw) < 3:
        raise ValueError("roi_polygon must be a list of at least 3 [x, y] points")
    return [[float(pt[0]), float(pt[1])] for pt in raw]


async def _parse_request(request: Request, force_visual: bool = False) -> dict:
    ctype = (request.headers.get("content-type") or "").lower()
    max_bytes = CFG.max_upload_mb * 1024 * 1024

    if "application/json" in ctype:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}")
        b64 = body.get("image_b64") or body.get("image")
        if not b64:
            raise HTTPException(status_code=400, detail="Missing 'image_b64' field")
        if "," in b64 and b64.lstrip().startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(b64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}")
        if len(raw_bytes) > max_bytes:
            raise HTTPException(status_code=413, detail="Image exceeds size limit")
        try:
            roi_poly = _parse_polygon(body.get("roi_polygon"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "raw_bytes": raw_bytes,
            "task_id": body.get("task_id"),
            "camera_id": body.get("camera_id"),
            "roof_type": body.get("roof_type", "hard"),
            "roi_polygon": roi_poly,
            "use_auto_roi": _parse_bool(body.get("use_auto_roi"), CFG.default_use_auto_roi),
            "return_visual": True if force_visual else _parse_bool(body.get("return_visual"), False),
        }

    if "multipart/form-data" in ctype:
        form = await request.form()
        upload = form.get("file") or form.get("image")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Missing multipart 'file' upload")
        raw_bytes = await upload.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty file upload")
        if len(raw_bytes) > max_bytes:
            raise HTTPException(status_code=413, detail="Image exceeds size limit")
        try:
            roi_poly = _parse_polygon(form.get("roi_polygon"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "raw_bytes": raw_bytes,
            "task_id": form.get("task_id"),
            "camera_id": form.get("camera_id"),
            "roof_type": form.get("roof_type") or "hard",
            "roi_polygon": roi_poly,
            "use_auto_roi": _parse_bool(form.get("use_auto_roi"), CFG.default_use_auto_roi),
            "return_visual": True if force_visual else _parse_bool(form.get("return_visual"), False),
        }

    raise HTTPException(
        status_code=415,
        detail="Unsupported Content-Type. Use multipart/form-data or application/json.",
    )


async def _run_guarded(params: dict) -> tuple[dict, bytes | None]:
    global _INFLIGHT_COUNT
    if ENGINE is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    async with _INFLIGHT_LOCK:
        if _INFLIGHT_COUNT >= CFG.max_queue:
            ERR_TOTAL.labels(reason="queue_full").inc()
            REQ_TOTAL.labels(status="503").inc()
            raise HTTPException(status_code=503, detail="Inference queue saturated; retry shortly")
        _INFLIGHT_COUNT += 1
        INFLIGHT.set(_INFLIGHT_COUNT)

    t0 = time.perf_counter()
    loop = asyncio.get_running_loop()
    try:
        verdict, vis_bytes = await loop.run_in_executor(
            EXECUTOR,
            lambda: ENGINE.inspect(
                raw_bytes=params["raw_bytes"],
                task_id=params["task_id"],
                roof_type=params["roof_type"],
                camera_id=params["camera_id"],
                roi_polygon=params["roi_polygon"],
                use_auto_roi=params["use_auto_roi"],
                return_visual=params["return_visual"],
            ),
        )
        REQ_LATENCY.observe(time.perf_counter() - t0)
        INF_LATENCY.observe(verdict["timing_ms"]["inference_ms"] / 1000.0)
        SEAM_LATENCY.observe(verdict["timing_ms"]["geom_seam_ms"] / 1000.0)
        VERDICT_TOTAL.labels(code=verdict["verdict_code"]).inc()
        REQ_TOTAL.labels(status="200").inc()
        RSS_BYTES.set(PROC.memory_info().rss)
        if CFG.audit_log_dir:
            loop.run_in_executor(LOG_EXECUTOR, _write_audit_log_sync, verdict)
        return verdict, vis_bytes
    except HTTPException:
        raise
    except OSError as exc:
        ERR_TOTAL.labels(reason="bad_image").inc()
        REQ_TOTAL.labels(status="400").inc()
        raise HTTPException(status_code=400, detail=f"Unreadable image: {exc}")
    except Exception as exc:
        ERR_TOTAL.labels(reason="internal").inc()
        REQ_TOTAL.labels(status="500").inc()
        raise HTTPException(status_code=500, detail=f"Inference failure: {exc}")
    finally:
        async with _INFLIGHT_LOCK:
            _INFLIGHT_COUNT -= 1
            INFLIGHT.set(_INFLIGHT_COUNT)


@app.get("/healthz")
@app.get("/readyz")
async def healthz():
    rss_mb = round(PROC.memory_info().rss / 1048576.0, 1)
    RSS_BYTES.set(PROC.memory_info().rss)
    if ENGINE is None:
        return JSONResponse(status_code=503, content={"status": "starting"})
    return {
        "status": "ok",
        "model_version": CFG.model_version,
        "model_xml": CFG.model_xml.name,
        "model_bin_mb": ENGINE.model_bin_mb,
        "model_sha256": ENGINE.model_sha256,
        "bundle_verified": ENGINE.bundle_verified,
        "ir_outputs": ENGINE.ir_outputs,
        "calibrator": ENGINE.calibrator.kind,
        "stacked_judge_loaded": ENGINE.stacked_judge.loaded,
        "roof_verifier_loaded": ENGINE.roof_verifier is not None,
        "ground_filter_loaded": ENGINE.ground_filter is not None,
        "cls_ood_guard": ENGINE.calibrator.has_cls_ood_guard,
        "cls_ood_threshold": ENGINE.calibrator.cls_threshold,
        "strict_binary": CFG.strict_binary,
        "min_per_roof_fill": CFG.min_per_roof_fill,
        "min_bridged_roof_fill": CFG.min_bridged_roof_fill,
        "min_eave_rim_snow_fill": CFG.min_eave_rim_snow_fill,
        "camera_rois_loaded": len(ENGINE.camera_rois),
        "threads": CFG.threads,
        "pcore_mode": ENGINE.pcore_mode,
        "inflight": _INFLIGHT_COUNT,
        "max_queue": CFG.max_queue,
        "requests_served": ENGINE.requests_served,
        "rss_mb": rss_mb,
        "vram_mb": 0,
        "uptime_s": round(time.time() - STARTED_AT, 1),
    }


@app.get("/metrics")
async def metrics():
    RSS_BYTES.set(PROC.memory_info().rss)
    VRAM_BYTES.set(0)
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/inspect")
async def inspect_endpoint(request: Request):
    params = await _parse_request(request, force_visual=False)
    verdict, vis_bytes = await _run_guarded(params)
    if vis_bytes is not None:
        verdict["evidence_image_b64"] = base64.b64encode(vis_bytes).decode("ascii")
    return verdict


@app.post("/v1/inspect/visual")
async def inspect_visual_endpoint(request: Request):
    params = await _parse_request(request, force_visual=True)
    verdict, vis_bytes = await _run_guarded(params)
    headers = {
        "X-RoofCheck-Icicles": str(verdict["icicles_detected"]).lower(),
        "X-RoofCheck-Verdict": verdict["verdict_code"],
        "X-RoofCheck-Needs-Review": str(verdict["needs_review"]).lower(),
        "X-RoofCheck-Confidence": f"{verdict['decision_confidence']:.4f}",
        "X-RoofCheck-Snow-Pct": f"{verdict['snow_area_on_roof_pct']:.2f}",
        "X-RoofCheck-Total-Ms": f"{verdict['timing_ms']['total_ms']:.1f}",
    }
    return Response(content=vis_bytes or b"", media_type="image/jpeg", headers=headers)
