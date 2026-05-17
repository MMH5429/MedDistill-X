#!/usr/bin/env bash
# End-to-end pipeline. Each step is idempotent; re-run to resume from where you stopped.
set -euo pipefail

cd "$(dirname "$0")"

echo "=== 00 install check ==="
python scripts/00_install_check.py

echo "=== 01 cache teacher (DINOv2 features + linear probe) ==="
python scripts/01_cache_teacher.py

echo "=== 02 train baseline ==="
python scripts/02_train_baseline.py

echo "=== 03 train distilled student ==="
python scripts/03_train_distill.py

echo "=== 04 verify teacher probe ==="
python scripts/04_train_teacher_probe.py

echo "=== 05 evaluate all ==="
python scripts/05_eval_all.py

echo "=== 06 grad-cam gallery ==="
python scripts/06_gradcam_gallery.py

echo "=== 07 build PDF report ==="
python scripts/07_make_report.py

echo ""
echo "============================================================"
echo "Done. See results/report.pdf"
echo "============================================================"
