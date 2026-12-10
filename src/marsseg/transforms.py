"""Joint image/target transforms. Targets are only ever resized with nearest-neighbour,
so the IGNORE_INDEX value survives resizing, cropping and flipping unchanged."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from .constants import IGNORE_INDEX, IMAGENET_MEAN, IMAGENET_STD


def resize_image(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a (H, W) uint8 image to size=(H, W)."""
    return np.asarray(Image.fromarray(img).resize((size[1], size[0]), Image.BILINEAR))


def resize_target(target: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a (H, W) uint8 target to size=(H, W)."""
    return np.asarray(Image.fromarray(target).resize((size[1], size[0]), Image.NEAREST))


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """(H, W) uint8 grey image -> normalised (3, H, W) float tensor."""
    x = torch.from_numpy(np.array(img, copy=True)).float().div_(255.0)
    x = x.unsqueeze(0).expand(3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


@dataclass
class TrainTransform:
    """Random zoom -> random crop (pad target with IGNORE_INDEX) -> horizontal flip -> brightness/contrast.

    zoom = 1.0 resizes the image so its short side equals `size` (the crop then sees the whole
    image); zoom = 2.0 doubles that (for 1024 px images and size=512, native resolution).
    No vertical flips or rotations: rover images have a consistent horizon / perspective.
    """

    size: int = 512
    zoom_min: float = 1.0
    zoom_max: float = 2.0
    hflip_p: float = 0.5
    brightness: float = 0.2
    contrast: float = 0.2

    def __call__(self, img: np.ndarray, target: np.ndarray, rng: np.random.Generator):
        h, w = img.shape
        # Scale relative to a resize where the short side equals `size`.
        s = (self.size / min(h, w)) * rng.uniform(self.zoom_min, self.zoom_max)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        img = resize_image(img, (nh, nw))
        target = resize_target(target, (nh, nw))
        img, target = self._pad(img, target)
        h, w = img.shape
        y0 = int(rng.integers(0, h - self.size + 1))
        x0 = int(rng.integers(0, w - self.size + 1))
        img = img[y0 : y0 + self.size, x0 : x0 + self.size]
        target = target[y0 : y0 + self.size, x0 : x0 + self.size]
        if rng.random() < self.hflip_p:
            img, target = img[:, ::-1], target[:, ::-1]
        img = self._jitter(img, rng)
        return to_tensor(img), torch.from_numpy(np.array(target, copy=True)).long()

    def _pad(self, img, target):
        h, w = img.shape
        ph, pw = max(0, self.size - h), max(0, self.size - w)
        if ph or pw:
            img = np.pad(img, ((0, ph), (0, pw)), constant_values=0)
            target = np.pad(target, ((0, ph), (0, pw)), constant_values=IGNORE_INDEX)
        return img, target

    def _jitter(self, img, rng):
        if not (self.brightness or self.contrast):
            return img
        x = img.astype(np.float32)
        b = 1.0 + rng.uniform(-self.brightness, self.brightness)
        c = 1.0 + rng.uniform(-self.contrast, self.contrast)
        m = x.mean()
        x = (x - m) * c + m * b
        return np.clip(x, 0, 255).astype(np.uint8)


@dataclass
class EvalTransform:
    """Resize the image to size x size. The target is returned at its native resolution so that
    metrics are computed on the original 1024x1024 labels, independent of the model input size."""

    size: int = 512

    def __call__(self, img: np.ndarray, target: np.ndarray, rng: np.random.Generator | None = None):
        img = resize_image(img, (self.size, self.size))
        return to_tensor(img), torch.from_numpy(np.array(target, copy=True)).long()
