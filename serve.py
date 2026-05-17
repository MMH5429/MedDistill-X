"""Live inference server for MedDistill-X demo.

Loads the real checkpoints (baseline.pt, distill.pt) from demo/checkpoints/pneumoniamnist/
and exposes endpoints for:
  - GET  /                    -> the UI (with paths rewritten to load via /static)
  - GET  /api/info            -> model + checkpoint metadata (sha256, size, config)
  - GET  /api/test_count      -> size of held-out test set (optional ?subset=)
  - GET  /api/test_image/{i}  -> PNG of test image i (optional ?subset=)
  - POST /api/predict         -> {"idx": i} -> baseline + distill predictions + live Grad-CAM
                                  (optional ?subset=)
  - POST /api/predict_upload  -> multipart image -> routed prediction + Grad-CAM

Reuses src/student.py, src/data.py, src/utils.py — no model code is duplicated.
"""
from __future__ import annotations
import sys, io, base64, hashlib, json, os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

DEMO_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(DEMO_ROOT))

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.utils import load_config, per_subset_paths
from src.data import get_dataset, get_info
from src.student import build_student, gradcam_target_layer
from src.teacher import load_dinov2, dinov2_features
from src.router import DatasetRouter, predict_topk
from src.model_pool import StudentPool

DEFAULT_SUBSET = "pneumoniamnist"
ROUTER_CONFIDENCE_THRESHOLD = 0.40

# ---------- bootstrap ----------
print("[boot] loading config...")
cfg = load_config()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[boot] device = {DEVICE}")

ALL_SUBSETS: list[str] = list(cfg["subsets"])

info = get_info(DEFAULT_SUBSET)
LABELS = {int(k): v for k, v in info["label"].items()}
paths = per_subset_paths(cfg, DEFAULT_SUBSET)
CKPT_DIR = paths["checkpoint_dir"]
BASELINE_PT = CKPT_DIR / "baseline.pt"
DISTILL_PT = CKPT_DIR / "distill.pt"

def _file_hash(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()

def _load(ckpt: Path, n_classes: int):
    m = build_student(n_classes).to(DEVICE)
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    m.eval()
    return m

print("[boot] hashing + loading default-subset checkpoints...")
CKPT_META = {
    "baseline": {
        "path": str(BASELINE_PT.relative_to(DEMO_ROOT)).replace("\\", "/"),
        "size_mb": round(BASELINE_PT.stat().st_size / (1024 * 1024), 2),
        "sha256": _file_hash(BASELINE_PT),
    },
    "distill": {
        "path": str(DISTILL_PT.relative_to(DEMO_ROOT)).replace("\\", "/"),
        "size_mb": round(DISTILL_PT.stat().st_size / (1024 * 1024), 2),
        "sha256": _file_hash(DISTILL_PT),
    },
}
print(f"[boot] baseline = {BASELINE_PT.name} ({CKPT_META['baseline']['size_mb']} MB)")
print(f"[boot] distill  = {DISTILL_PT.name} ({CKPT_META['distill']['size_mb']} MB)")

baseline_model = _load(BASELINE_PT, info["n_classes"])
distill_model = _load(DISTILL_PT, info["n_classes"])
print("[boot] default-subset models on device.")

# Per-subset test datasets are loaded lazily.
_TEST_DS_CACHE: dict[str, object] = {}
def get_test_ds(subset: str):
    if subset not in _TEST_DS_CACHE:
        print(f"[boot] loading test split for '{subset}'...")
        _TEST_DS_CACHE[subset] = get_dataset(subset, "test", cfg)
    return _TEST_DS_CACHE[subset]

def get_subset_info(subset: str):
    inf = get_info(subset)
    return inf, {int(k): v for k, v in inf["label"].items()}

# Eagerly load default subset's test split for back-compat.
test_ds = get_test_ds(DEFAULT_SUBSET)
print(f"[boot] {DEFAULT_SUBSET} test_ds = {len(test_ds)} images.")

# ---------- router / pool bootstrap ----------
ROUTING_ENABLED = False
teacher_model = None
router_model = None
subset_index: dict[int, str] = {}
student_pool: StudentPool | None = None
ROUTER_META: dict | None = None

ROUTER_DIR = cfg["paths"]["checkpoints"] / "router"
ROUTER_PT = ROUTER_DIR / "router.pt"
ROUTER_INDEX_JSON = ROUTER_DIR / "subset_index.json"

try:
    if not ROUTER_PT.exists() or not ROUTER_INDEX_JSON.exists():
        raise FileNotFoundError(
            f"router artifacts not yet present at {ROUTER_DIR} — "
            f"run scripts/08_train_router.py first"
        )
    print("[boot] loading DINOv2 teacher for live routing...")
    teacher_model = load_dinov2(cfg["teacher"]).to(DEVICE)
    teacher_model.eval()

    print(f"[boot] loading router from {ROUTER_PT}...")
    router_model = DatasetRouter.load(ROUTER_PT, device=DEVICE)

    with open(ROUTER_INDEX_JSON, "r", encoding="utf-8") as f:
        raw_index = json.load(f)
    subset_index = {int(k): v for k, v in raw_index.items()}

    student_pool = StudentPool(
        checkpoints_root=cfg["paths"]["checkpoints"],
        device=DEVICE,
        max_size=4,
    )
    ROUTER_META = {
        "path": str(ROUTER_PT.relative_to(DEMO_ROOT)).replace("\\", "/"),
        "size_mb": round(ROUTER_PT.stat().st_size / (1024 * 1024), 2),
        "sha256": _file_hash(ROUTER_PT),
        "n_subsets": len(subset_index),
    }
    ROUTING_ENABLED = True
    print(f"[boot] routing ENABLED ({len(subset_index)} subsets)")
except Exception as e:
    print(f"[boot] WARNING: routing disabled — {e}")
    ROUTING_ENABLED = False

# ---------- inference helpers ----------
upload_tfm = transforms.Compose([
    transforms.Resize((cfg["image_size"], cfg["image_size"])),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=cfg["imagenet_mean"], std=cfg["imagenet_std"]),
])

MEAN = np.array(cfg["imagenet_mean"])
STD  = np.array(cfg["imagenet_std"])

def _denorm(x: torch.Tensor) -> np.ndarray:
    img = x.cpu().numpy().transpose(1, 2, 0)
    img = img * STD + MEAN
    return np.clip(img, 0, 1).astype(np.float32)

def _predict(x_b: torch.Tensor, model):
    with torch.no_grad():
        logits = model(x_b)
        probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
    return probs, int(probs.argmax())

def _gradcam(x_b: torch.Tensor, model, target_class: int) -> np.ndarray:
    from pytorch_grad_cam import GradCAMPlusPlus
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    layer = gradcam_target_layer(model)
    eng = GradCAMPlusPlus(model=model, target_layers=[layer])
    try:
        heat = eng(input_tensor=x_b, targets=[ClassifierOutputTarget(target_class)])[0]
    finally:
        del eng
    rgb = _denorm(x_b[0])
    overlay = show_cam_on_image(rgb, heat, use_rgb=True, image_weight=cfg["gradcam"]["alpha"])
    return overlay

def _b64png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def _run_both(x_b: torch.Tensor, truth: int | None, models_pair, labels_map):
    base_m, dist_m = models_pair
    out = {}
    for name, model in (("baseline", base_m), ("distill", dist_m)):
        probs, pred = _predict(x_b, model)
        cam = _gradcam(x_b, model, pred)
        out[name] = {
            "probs": [round(float(p), 4) for p in probs.tolist()],
            "pred": pred,
            "pred_label": labels_map.get(pred, str(pred)),
            "confidence": round(float(probs[pred]), 4),
            "correct": (pred == truth) if truth is not None else None,
            "gradcam": _b64png(cam),
        }
    return out

def _models_for(subset: str):
    """Return (baseline, distill, labels_map, info) for a subset. Uses pool when available."""
    if subset == DEFAULT_SUBSET:
        return baseline_model, distill_model, LABELS, info
    if student_pool is None:
        raise HTTPException(503, f"subset '{subset}' unavailable: routing disabled")
    inf, lab = get_subset_info(subset)
    base_m, dist_m = student_pool.get(subset)
    return base_m, dist_m, lab, inf

# ---------- FastAPI ----------
app = FastAPI(title="MedDistill-X Live")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

UI_DIR = DEMO_ROOT / "ui"
RESULTS_DIR = DEMO_ROOT / "results"
app.mount("/static/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")
app.mount("/static/ui", StaticFiles(directory=str(UI_DIR)), name="ui")

@app.get("/", response_class=HTMLResponse)
def root():
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace("../results/", "/static/results/")
    return HTMLResponse(html)

@app.get("/api/info")
def api_info():
    subsets_meta = []
    for s in ALL_SUBSETS:
        try:
            inf = get_info(s)
            subsets_meta.append({"subset": s, "n_classes": inf["n_classes"], "task": inf["task"]})
        except Exception as e:
            subsets_meta.append({"subset": s, "error": str(e)})

    return {
        "subset": DEFAULT_SUBSET,
        "device": DEVICE,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "n_classes": info["n_classes"],
        "labels": LABELS,
        "test_size": len(test_ds),
        "checkpoints": CKPT_META,
        "config": {
            "image_size": cfg["image_size"],
            "teacher": cfg["teacher"],
            "student": cfg["student"],
            "epochs": cfg["epochs"],
            "batch_size": cfg["batch_size"],
            "lr": cfg["lr"],
            "distill_T": cfg["distill_temperature"],
            "distill_alpha": cfg["distill_alpha"],
        },
        "torch": torch.__version__,
        "subsets": subsets_meta,
        "routing_enabled": ROUTING_ENABLED,
        "router": ROUTER_META,
        "pool_occupancy": student_pool.occupancy() if student_pool is not None else [],
    }

@app.get("/api/test_count")
def api_test_count(subset: str = Query(DEFAULT_SUBSET)):
    ds = get_test_ds(subset)
    return {"subset": subset, "n": len(ds)}

@app.get("/api/test_image/{idx}")
def api_test_image(idx: int, subset: str = Query(DEFAULT_SUBSET)):
    ds = get_test_ds(subset)
    if idx < 0 or idx >= len(ds):
        raise HTTPException(404, "out of range")
    arr = ds.imgs[idx]
    if arr.ndim == 2:
        pil = Image.fromarray(arr).convert("L").resize((224, 224), Image.BILINEAR).convert("RGB")
    else:
        pil = Image.fromarray(arr).resize((224, 224), Image.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")

class PredictBody(BaseModel):
    idx: int

@app.post("/api/predict")
def api_predict(body: PredictBody, subset: str = Query(DEFAULT_SUBSET)):
    idx = body.idx
    ds = get_test_ds(subset)
    if idx < 0 or idx >= len(ds):
        raise HTTPException(404, "out of range")
    base_m, dist_m, labels_map, inf = _models_for(subset)
    x, y = ds[idx]
    truth = int(np.asarray(y).flatten()[0])
    x_b = x.unsqueeze(0).to(DEVICE)
    return {
        "subset": subset,
        "idx": idx,
        "truth": truth,
        "truth_label": labels_map.get(truth, str(truth)),
        "models": _run_both(x_b, truth, (base_m, dist_m), labels_map),
    }

@app.post("/api/predict_upload")
async def api_predict_upload(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "could not decode image")
    x = upload_tfm(pil)
    x_b = x.unsqueeze(0).to(DEVICE)

    if not ROUTING_ENABLED:
        return {
            "subset": DEFAULT_SUBSET,
            "truth": None,
            "labels": LABELS,
            "models": _run_both(x_b, None, (baseline_model, distill_model), LABELS),
            "routing": None,
        }

    # Route: DINOv2 CLS feature -> router -> top-k subsets.
    with torch.no_grad():
        feat = dinov2_features(teacher_model, x_b)
    idxs, probs = predict_topk(router_model, feat, k=3)
    idxs = idxs[0].cpu().tolist()
    probs = probs[0].cpu().tolist()
    top1_idx = idxs[0]
    top1_prob = float(probs[0])
    routed_subset = subset_index.get(top1_idx, DEFAULT_SUBSET)
    low_conf = top1_prob < ROUTER_CONFIDENCE_THRESHOLD

    top3 = [
        {"subset": subset_index.get(i, str(i)), "prob": round(float(p), 4)}
        for i, p in zip(idxs, probs)
    ]

    try:
        base_m, dist_m, labels_map, _inf = _models_for(routed_subset)
    except FileNotFoundError as e:
        raise HTTPException(503, f"routed subset '{routed_subset}' has no checkpoints: {e}")

    return {
        "subset": routed_subset,
        "truth": None,
        "labels": labels_map,
        "models": _run_both(x_b, None, (base_m, dist_m), labels_map),
        "routing": {
            "subset": routed_subset,
            "confidence": round(top1_prob, 4),
            "top3": top3,
            "low_confidence": low_conf,
        },
    }

if __name__ == "__main__":
    import uvicorn
    print()
    print("  +-- MedDistill-X . LIVE -------------------------")
    print(f"  |   device  : {DEVICE.upper()}")
    print(f"  |   test n  : {len(test_ds)} images ({DEFAULT_SUBSET})")
    print(f"  |   routing : {'ON' if ROUTING_ENABLED else 'OFF'}")
    print(f"  |   open    : http://localhost:8000/")
    print("  +------------------------------------------------")
    print()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
