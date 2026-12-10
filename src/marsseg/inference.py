"""Inference API meant to be reused by later milestones (cost map, projection, planning)."""

from __future__ import annotations

import numpy as np
import torch

from .model import upsample
from .transforms import resize_image, to_tensor


@torch.no_grad()
def predict(model, image: np.ndarray, size: int, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """image: (H, W) uint8 grey -> (classes (H, W) uint8, probs (C, H, W) float32) at the input resolution."""
    if image.ndim == 3:
        image = np.asarray(image.mean(axis=2), dtype=np.uint8)
    h, w = image.shape
    model.eval()
    x = to_tensor(resize_image(image, (size, size))).unsqueeze(0).to(device)
    probs = upsample(model(x).float(), (h, w)).softmax(1)[0].cpu().numpy()
    return probs.argmax(0).astype(np.uint8), probs.astype(np.float32)
