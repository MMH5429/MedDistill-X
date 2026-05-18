#!/usr/bin/env bash
# Kubeflow / NVIDIA PyTorch container bootstrap for MedDistill-X.
# Usage (inside JupyterLab terminal after unzipping):
#   cd demo && bash cluster_bootstrap.sh
set -euo pipefail
cd "$(dirname "$0")"

echo "=== GPU check ==="
python -c "import torch; print('cuda:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

echo "=== install deps ==="
pip install --quiet medmnist grad-cam reportlab fastapi uvicorn python-multipart pyyaml timm

echo "=== finish training (idempotent; skips completed subsets) ==="
bash run_all.sh

echo "=== launch demo server on :8000 ==="
echo "Kubeflow proxies this notebook; the FastAPI UI will be at <notebook-url>/proxy/8000/"
uvicorn serve:app --host 0.0.0.0 --port 8000 --app-dir .
