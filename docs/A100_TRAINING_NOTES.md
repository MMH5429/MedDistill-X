# Notes — Training on Kubernetes / NVIDIA A100 (Kubeflow)

## Why we moved off the laptop
The pipeline was originally being run locally on an RTX 3050 laptop GPU, but with only ~3.2 GB of free VRAM it kept stalling mid-training. Decision: move the whole pipeline to the lab's on-prem **Kubeflow** cluster and train on an **A100**, laptop-only runs stopped entirely (had to manually kill orphaned `run_all.sh` / training PIDs left over from the local attempt).

## Infrastructure used
- **Platform:** on-prem Kubeflow.
- **GPU:** 1× NVIDIA **A100-SXM4-40GB**, sliced via **MIG** into a `3g.20gb` partition (20 GB of the 40 GB card) — not a full A100, a MIG slice of one.
- **CPU / RAM:** 4 CPU cores, 16 Gi RAM allocated to the notebook server.
- **Container image:** `pytorch:1.13-minimal` (a custom image typed into the free-text image field). Python inside is **3.8** — this constraint is the root cause of two of the four bugs below. (A newer image, `pytorch:deepops-kubeflow-minimalv4`, was tried first but never came up — "no healthy upstream" / 503, Jupyter never served — so it was abandoned.)
- **Storage:** workspace is **ephemeral, no Persistent Volume Claim**. The namespace's `kf-resource-quota` had a hard 50 Gi cap that was already 100% full, so any 20 Gi PVC request was rejected (`forbidden: exceeded quota`). Using the ephemeral home directory sidestepped the quota — but it means **everything is wiped when the pod stops**, so results/checkpoints have to be downloaded before shutting the server down. Home directory on this image is `/workspace` (not the usual `/home/jovyan`).

## Getting the code onto the cluster
Only the code was transferred, not data/cache/checkpoints (the A100 regenerates those) — packaged as `meddistill_code.zip` (~105 KB). The JupyterLab terminal corrupts long or multi-line pastes (mangles heredocs and base64 with stray `>` / indentation), so code was moved in via the **file-browser Upload button**, not terminal paste.

## Extra dependencies installed on top of the base image
```
pip install medmnist grad-cam reportlab fastapi uvicorn python-multipart pyyaml timm
```

## Bugs hit on this specific image, and the fixes

1. **OpenCV crash:** `cv2.dnn has no attribute 'DictValue'` — a broken typing stub shipped in `opencv-python >= 4.7`, pulled in transitively by the `grad-cam` package.
   **Fix:** pin to a pre-typing-submodule release:
   `pip uninstall -y opencv-python opencv-python-headless && pip install "opencv-python-headless==4.6.0.66"`

2. **DINOv2 import crash:** `unsupported operand type(s) for |: 'type' and 'NoneType'` — `torch.hub`'s `facebookresearch/dinov2` (`main` branch) uses Python 3.10+ union-type syntax (`float | None`), which is a syntax-level incompatibility on Python 3.8.
   **Fix (committed in `src/teacher.py`):** load the same pretrained DINOv2 backbones through **timm** instead of `torch.hub` — `timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224, dynamic_img_size=True)` — import-safe on 3.8, returns the same (B, 384) CLS-token features.

3. **DataLoader OOM (silent kill, not a CUDA error):** mid-epoch `run_all.sh: line 11: Killed` (SIGKILL) during teacher-feature caching. Cause: Kubeflow containers cap `/dev/shm` at ~64 MB, and the default 4 DataLoader workers pass batches (up to ~38 MB) through shared memory, overflowing it.
   **Workaround that "worked" but was bad:** `num_workers: 0` avoided the OOM but tanked throughput to ~46 s/iteration (vs. ~16 it/s with workers) — the GPU sat idle waiting on the CPU.
   **Real fix (committed in `src/data.py`):** `torch.multiprocessing.set_sharing_strategy("file_system")` at import time — routes worker tensor handoff through disk temp files instead of `/dev/shm`, so it's no longer capped. Kept `num_workers: 4` and `pin_memory: true` in `config.yaml`. Validated on PathMNIST (the largest subset, 205 MB) caching end-to-end at ~16 it/s with no kill.

4. **Python 3.8 `reportlab` crash in the final report step:** `TypeError: openssl_md5() takes at most 1 argument` — `reportlab` calls `hashlib.md5(usedforsecurity=False)`, but that keyword argument only exists on Python 3.9+, and the node runs 3.8. Two separate call sites hit this (`reportlab.pdfbase.pdfdoc` and `reportlab.lib.utils._digester`).
   **Fix:** a small shim that monkeypatches `hashlib.md5` to silently drop the `usedforsecurity` kwarg, prepended to the cluster copy of `scripts/07_make_report.py`. It is not included in this repo because it is only needed on Python 3.8.

## Running the pipeline
`run_all.sh` chains the whole thing, each step idempotent/resumable:
```
00 install check -> 01 cache teacher (DINOv2 features + linear probe) -> 02 train baseline
-> 03 train distilled student -> 04 verify teacher probe -> 05 evaluate all
-> 06 grad-cam gallery -> 07 build PDF report
```
Launched in the background so it survives the notebook tab closing:
```
cd /workspace/MedDistill-X && nohup bash run_all.sh > logs/run_all_a100.log 2>&1 &
```
(the trailing `&` is easy to accidentally drop when pasting into the Jupyter terminal). Progress checked with `tail -n 40 logs/run_all_a100.log`.

## Getting results back off the (ephemeral) pod
Since the workspace is wiped on stop, `results/report.pdf` and the trained checkpoints were pulled down before shutting the server down — either by tarring the results directory and downloading through the Jupyter file browser, or via `kubectl cp`.

## Outcome
Full run completed 2026-06-19 across all 12 MedMNIST v2 subsets (train + distill + evaluate + Grad-CAM for each). `metrics.csv` and `report.pdf` are the artifacts from this run.
