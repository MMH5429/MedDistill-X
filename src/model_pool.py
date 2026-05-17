"""LRU pool of (baseline, distill) student model pairs, keyed by subset name."""
from __future__ import annotations

import gc
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn

from .data import get_info
from .student import build_student


class StudentPool:
    def __init__(self, checkpoints_root: Path, device: str, max_size: int = 4):
        self.checkpoints_root = Path(checkpoints_root)
        self.device = device
        self.max_size = max_size
        self._cache: "OrderedDict[str, tuple[nn.Module, nn.Module]]" = OrderedDict()

    def _load_one(self, ckpt: Path, n_classes: int) -> nn.Module:
        model = build_student(n_classes).to(self.device)
        model.load_state_dict(torch.load(str(ckpt), map_location=self.device))
        model.eval()
        return model

    def get(self, subset: str) -> tuple[nn.Module, nn.Module]:
        if subset in self._cache:
            self._cache.move_to_end(subset)
            return self._cache[subset]

        info = get_info(subset)
        subset_dir = self.checkpoints_root / subset
        baseline_pt = subset_dir / "baseline.pt"
        distill_pt = subset_dir / "distill.pt"
        if not baseline_pt.exists() or not distill_pt.exists():
            raise FileNotFoundError(
                f"missing checkpoints for subset '{subset}' under {subset_dir}"
            )

        baseline = self._load_one(baseline_pt, info["n_classes"])
        distill = self._load_one(distill_pt, info["n_classes"])

        while len(self._cache) >= self.max_size:
            evict_key, evict_pair = self._cache.popitem(last=False)
            for m in evict_pair:
                m.to("cpu")
            del evict_pair
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self._cache[subset] = (baseline, distill)
        return baseline, distill

    def occupancy(self) -> list[str]:
        return list(self._cache.keys())
