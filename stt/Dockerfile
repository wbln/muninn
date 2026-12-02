# syntax=docker/dockerfile:1
#
# gigaam-stt — OpenAI-compatible STT on GigaAM v4 (RNN-T, MIT), CPU-only.
#
# Layer order is deliberate: the expensive layers (torch, weights) depend only on
# build args and requirements.txt, so editing app/ rebuilds in seconds without
# re-downloading anything.
#
#   docker build -t gigaam-stt:latest .
#   docker build --build-arg GIGAAM_MODEL_VERSION=v4_rnnt+$(date +%s) .   # force a weight refetch

FROM python:3.11-slim-trixie

# Pinned so a rebuild is reproducible; bump deliberately (see README).
ARG TORCH_VERSION=2.9.1
ARG GIGAAM_REF=main
# Weight set to bake in. Changing this (or GIGAAM_REF) invalidates the layers below it.
ARG GIGAAM_MODEL_VERSION=v4_rnnt

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GIGAAM_MODEL_DIR=/models/gigaam \
    GIGAAM_MODEL_NAME=v4_rnnt \
    GIGAAM_HEAD=e2e \
    GIGAAM_THREADS=4 \
    GIGAAM_MAX_CONCURRENCY=1 \
    GIGAAM_FR_BATCH_SIZE=4 \
    GIGAAM_MAX_UPLOAD_MB=512 \
    GIGAAM_LOG_LEVEL=INFO \
    HOME=/home/appuser

# ffmpeg: gigaam decodes audio through it; curl is used by the healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        curl \
        ca-certificates \
        git \
        libgomp1 \
        libsndfile1 \
        libgfortran5 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch/torchaudio from the CPU-only index: the default PyPI wheels drag in CUDA
# and add ~3 GB of dead weight to a CPU-only service.
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" \
    && pip install --no-cache-dir -r /app/requirements.txt

# GigaAM from GitHub: the PyPI release predates v4 and pins torchaudio<=2.5.1,
# which does not build on this image.
RUN pip install --no-cache-dir "git+https://github.com/salute-developers/GigaAM.git@${GIGAAM_REF}" \
    && python -c "import gigaam, torch, torchaudio; print('gigaam ok, torch', torch.__version__, 'torchaudio', torchaudio.__version__)"

# --- weights ------------------------------------------------------------
# Cached by docker layer cache: rebuild with the same GIGAAM_MODEL_VERSION and
# this layer is reused (no re-download). Pass a different value to refetch.
COPY scripts/fetch_weights.py /app/scripts/fetch_weights.py
RUN --mount=type=cache,target=/root/.cache/gigaam-build \
    mkdir -p "${GIGAAM_MODEL_DIR}" \
    && python /app/scripts/fetch_weights.py \
        --root /root/.cache/gigaam-build \
        --models "${GIGAAM_MODEL_VERSION},vad" \
    && cp -a /root/.cache/gigaam-build/. "${GIGAAM_MODEL_DIR}/" \
    && du -sh "${GIGAAM_MODEL_DIR}"

# --- application --------------------------------------------------------
COPY app/__init__.py /app/app/__init__.py
COPY app/config.py /app/app/config.py
COPY app/audio.py /app/app/audio.py
COPY app/asr.py /app/app/asr.py
COPY app/main.py /app/app/main.py

RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app \
    && chmod -R a+rX "${GIGAAM_MODEL_DIR}"

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--log-level", "info"]
