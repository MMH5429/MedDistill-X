#!/usr/bin/env bash
# Push source-only (no data/checkpoints) to an NVIDIA-hosted box over SSH.
# Required env: REMOTE_HOST, REMOTE_PATH, SSH_KEY.
set -euo pipefail

: "${REMOTE_HOST:?REMOTE_HOST not set (e.g. user@1.2.3.4)}"
: "${REMOTE_PATH:?REMOTE_PATH not set (e.g. /home/ubuntu/medistill)}"
: "${SSH_KEY:?SSH_KEY not set (path to private key)}"

# Resolve project root = parent of this script.
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

rsync -avz --delete \
    -e "ssh -i ${SSH_KEY} -o StrictHostKeyChecking=accept-new" \
    --exclude 'data/' \
    --exclude 'cache/' \
    --exclude 'checkpoints/' \
    --exclude 'results/' \
    --exclude 'logs/' \
    --exclude '.git/' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    "${PROJECT_ROOT}/" "${REMOTE_HOST}:${REMOTE_PATH}/"

echo ""
echo "Sync complete. Next step on remote:"
echo "  ssh -i ${SSH_KEY} ${REMOTE_HOST} 'cd ${REMOTE_PATH} && docker compose up --build -d'"
