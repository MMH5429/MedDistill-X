# MedDistill-X — portable GPU image for NVIDIA-hosted targets.
# Base ships torch 2.3 + cu124, so requirements.txt's torch/torchvision are no-ops.
FROM nvcr.io/nvidia/pytorch:24.05-py3

WORKDIR /workspace/medistill

# Install Python deps first so we cache this layer across source edits.
# Note: requirements.txt has no Windows-only packages — all wheels resolve on Linux.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Application sources. Data, cache, checkpoints, results, logs come in via volume mounts
# (see docker-compose.yml) and are intentionally excluded by .dockerignore.
COPY src/        ./src/
COPY scripts/    ./scripts/
COPY ui/         ./ui/
COPY serve.py    ./
COPY config.yaml ./
# run_all.bat is Windows-only; run_all.sh is the Linux entrypoint for the pipeline.
COPY run_all.sh  ./
RUN chmod +x ./run_all.sh

EXPOSE 8000

# Container healthcheck: hit the FastAPI info endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/info || exit 1

CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
