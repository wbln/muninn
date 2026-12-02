# muninn — CPU-only image: web + worker share it.
#
# Order matters (see README "Pitfalls"): torch and torchaudio must come from the
# CPU index BEFORE speechbrain resolves its own torchaudio, otherwise pip pulls
# the CUDA build and `import torchaudio` dies on libcudart.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MUNINN_DATA_DIR=/data \
    MUNINN_MODELS_DIR=/opt/muninn/models \
    TORCH_HOME=/opt/muninn/models/torchhub

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio \
 && pip install "speechbrain>=1.0" "silero-vad>=6.0" scipy numpy \
 && python -c "import torchaudio, torch; print('torchaudio', torchaudio.__version__, 'torch', torch.__version__)" \
 && pip install --no-build-isolation -e .

# Service user first: the weights below must be owned by it, otherwise the
# worker (uid 10001) cannot read them and diarization dies on PermissionError.
RUN useradd --create-home --uid 10001 muninn && mkdir -p /data /opt/muninn \
 && chown -R muninn:muninn /data /opt/muninn
USER muninn

# Weights are baked into the image: the container must start offline and the
# first job must not wait for a 100 MB download. MUNINN_MODELS_DIR can be
# pointed at a volume instead if you prefer to keep the image slim.
RUN python - <<'PY'
from pathlib import Path
import os
from speechbrain.inference.speaker import EncoderClassifier
from silero_vad import load_silero_vad

models = Path(os.environ["MUNINN_MODELS_DIR"])
models.mkdir(parents=True, exist_ok=True)
EncoderClassifier.from_hparams(
    "speechbrain/spkrec-ecapa-voxceleb",
    savedir=str(models / "ecapa"),
    run_opts={"device": "cpu"},
)
load_silero_vad()
print("weights baked into", models)
PY

VOLUME /data
EXPOSE 8090

CMD ["muninn"]
