# MedDistill-X Deployment Runbook

## Local Docker smoke test
From the repository root:
```
docker compose up --build
```
Wait for `Uvicorn running on http://0.0.0.0:8000`. Hit `http://localhost:8000/api/info`. Ctrl-C to stop; `docker compose down` to remove the container.

## Remote deploy
From a workstation with SSH access to the target box:
```
export REMOTE_HOST=user@<ip>
export REMOTE_PATH=/home/<user>/medistill
export SSH_KEY=~/.ssh/id_ed25519
scripts/sync_to_remote.sh
ssh -i $SSH_KEY $REMOTE_HOST "cd $REMOTE_PATH && docker compose up --build -d"
```

## One-time remote prerequisites
NVIDIA driver must already be present (`nvidia-smi` works). Install the NVIDIA Container Toolkit so Docker can see the GPU:
```
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```
Verify with `docker run --rm --gpus all nvcr.io/nvidia/pytorch:24.05-py3 nvidia-smi`.

## Data layout
Persisted on the host (volume-mounted, survives container restarts):
- `data/` — MedMNIST tarballs and unpacked datasets.
- `cache/` — DINOv2 feature cache (slow to rebuild — back this up).
- `checkpoints/` — trained student/baseline weights.
- `results/` — PDF report, eval tables, Grad-CAM gallery.
- `logs/` — training stdout/err.

Ephemeral (lives inside the image, lost on `docker compose down --rmi`):
- `src/`, `scripts/`, `ui/`, `serve.py`, `config.yaml`, `run_all.sh`, Python site-packages.

Pipeline (not the server) is run on-demand:
```
docker compose exec medistill bash ./run_all.sh
```

## NVIDIA target gotchas
- **Brev** — Exposes container ports through a generated `https://<id>.brev.dev` URL; set Brev's "exposed port" to 8000 or the FastAPI server is unreachable.
- **DGX Cloud** — Multi-tenant Slurm under the hood; you get a job, not a long-lived host, so wrap `docker compose up` in an `srun --gres=gpu:1 --time=...` and keep `results/` on the shared filesystem.
- **LaunchPad** — Sessions auto-expire (typically 4–8 h) and the box is wiped; `rsync` data + run `01_cache_teacher.py` immediately, then snapshot `cache/` off-box before the timer hits.
- **On-prem DGX** — Shared box, so pin yourself to a free GPU with `NVIDIA_VISIBLE_DEVICES=<idx>` in the compose env block instead of `count: all`.
- **NGC** — Pulling `nvcr.io/...` requires `docker login nvcr.io` with an NGC API key first; without it the build fails at FROM.
