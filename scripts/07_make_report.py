"""Compose results/report.pdf from metrics, training curves, and Grad-CAM overlays."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.report import build_report
from src.utils import load_config


def main():
    cfg = load_config()
    out = build_report(cfg)
    print(f"[OK] wrote {out}")


if __name__ == "__main__":
    main()
