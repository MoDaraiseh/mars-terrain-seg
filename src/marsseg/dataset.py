"""PyTorch dataset over the prepared AI4Mars files."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .masking import build_target
from .prepare import read_index


def _load_grey(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def _load_mask(path: Path) -> np.ndarray:
    a = np.asarray(Image.open(path))
    return a if a.ndim == 2 else a[..., 0]


class AI4MarsDataset(Dataset):
    """Returns dict(image=(3,H,W) float, target=(H,W) long, stem=str).

    The rover/range/unlabelled masking is applied at native resolution *before* any resizing,
    so the ignored region is exactly what the dataset defines.
    """

    def __init__(
        self, root: str | Path, split: str, transform: Callable, seed: int = 0, max_samples: int | None = None
    ):
        self.root = Path(root)
        rows = read_index(self.root / "index" / f"{split}.csv")
        if max_samples is not None and max_samples < len(rows):
            pick = np.random.default_rng(seed).choice(len(rows), size=max_samples, replace=False)
            rows = [rows[i] for i in sorted(pick)]
        self.rows = rows
        self.transform = transform
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def load_raw(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        r = self.rows[i]
        img = _load_grey(self.root / r["image"])
        label = _load_mask(self.root / r["label"])
        rover = _load_mask(self.root / r["rover"]) if r["rover"] else None
        rng_mask = _load_mask(self.root / r["range"]) if r["range"] else None
        return img, build_target(label, rover, rng_mask)

    def __getitem__(self, i: int) -> dict:
        img, target = self.load_raw(i)
        # Per-sample RNG -> identical augmentations for a given (seed, epoch, index), whatever the worker count.
        rng = np.random.default_rng([self.seed, self.epoch, i])
        x, y = self.transform(img, target, rng)
        return {"image": x, "target": y, "stem": self.rows[i]["stem"]}
