"""Confusion-matrix based segmentation metrics. Pixels equal to IGNORE_INDEX in the target are
excluded, so the same ignore rules as the loss apply."""

from __future__ import annotations

import numpy as np
import torch

from .constants import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES


class ConfusionMatrix:
    """Rows = ground truth, columns = prediction (pixel counts)."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        self.n = num_classes
        self.mat = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        if pred.shape != target.shape:
            raise ValueError(f"pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
        valid = target != IGNORE_INDEX
        t = target[valid].to(torch.int64).cpu()
        p = pred[valid].to(torch.int64).cpu()
        if t.numel() and (t.max() >= self.n or t.min() < 0):
            raise ValueError("target contains values outside the class range that are not IGNORE_INDEX")
        self.mat += torch.bincount(t * self.n + p, minlength=self.n**2).reshape(self.n, self.n)

    def compute(self) -> dict:
        m = self.mat.double().numpy()
        tp = np.diag(m)
        gt = m.sum(1)
        pr = m.sum(0)
        union = gt + pr - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0, tp / union, np.nan)
            recall = np.where(gt > 0, tp / gt, np.nan)
            precision = np.where(pr > 0, tp / pr, np.nan)
        total = m.sum()
        return {
            "mIoU": float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else float("nan"),
            "iou": dict(zip(CLASS_NAMES, map(float, iou), strict=True)),
            "recall": dict(zip(CLASS_NAMES, map(float, recall), strict=True)),
            "precision": dict(zip(CLASS_NAMES, map(float, precision), strict=True)),
            "mean_recall": float(np.nanmean(recall)) if np.any(~np.isnan(recall)) else float("nan"),
            "pixel_accuracy": float(tp.sum() / total) if total > 0 else float("nan"),
            "gt_pixels": dict(zip(CLASS_NAMES, map(int, gt), strict=True)),
            "valid_pixels": int(total),
            "confusion_matrix": m.astype(np.int64).tolist(),
        }
