FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=4 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=65536 \
    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 \
    ROOFCHECK_MODEL_XML=/models/snowclearance_v8_2_final_corn392.xml \
    ROOFCHECK_CAL_JSON=/app/configs/calibration_v8_2_final.json \
    ROOFCHECK_STACKED_JUDGE_JSON=/app/configs/phase1_stacked_judge.json \
    ROOFCHECK_MODEL_VERSION=snowclearance_v8_2_final_corn392_int8 \
    ROOFCHECK_INPUT_SIZE=392 \
    ROOFCHECK_STRICT_BINARY=true \
    ROOFCHECK_THREADS=4 \
    ROOFCHECK_PCORE_ONLY=true \
    ROOFCHECK_CPU_CACHE_CAPACITY=16

RUN apt-get update && apt-get install -y --no-install-recommends \
    libjemalloc2 \
    fonts-dejavu-core \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt pyproject.toml README.md inspect_photo.py batch_inspect.py ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps -e .

RUN useradd -m -u 10001 appuser && mkdir -p /logs /models && chown -R appuser:appuser /app /logs
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"

CMD ["uvicorn", "snowclearance.service.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--log-level", "warning"]
