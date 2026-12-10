"""Turn an AI4Mars label + rover mask + range mask into a training/evaluation target.

Rules (applied identically for the loss and the metrics):
  * label values outside 0..3 (255 = unlabelled, or anything unexpected) -> IGNORE_INDEX
  * rover_mask != 0  (rover body visible)                                -> IGNORE_INDEX
  * range_mask != 0  (beyond 30 m)                                       -> IGNORE_INDEX
"""

from __future__ import annotations

import numpy as np

from .constants import IGNORE_INDEX, NUM_CLASSES


def _as_2d(a: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 3:
        # AI4Mars stores labels as (v, v, v); accept that, but refuse genuinely different channels.
        if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2])):
            raise ValueError(f"{name} has differing channels; expected a single-channel mask")
        a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2-D (H, W), got shape {a.shape}")
    return a


def build_target(
    label: np.ndarray,
    rover_mask: np.ndarray | None = None,
    range_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return a uint8 (H, W) target with classes 0..NUM_CLASSES-1 and IGNORE_INDEX elsewhere.

    ``rover_mask`` / ``range_mask`` may be None (some training images ship without them);
    in that case only the label's own unlabelled pixels are ignored. Inputs are not modified.
    """
    label = _as_2d(label, "label")
    invalid = (label < 0) | (label >= NUM_CLASSES)
    for name, m in (("rover_mask", rover_mask), ("range_mask", range_mask)):
        if m is None:
            continue
        m = _as_2d(m, name)
        if m.shape != label.shape:
            raise ValueError(f"{name} shape {m.shape} != label shape {label.shape}")
        invalid |= m != 0
    target = label.astype(np.uint8, copy=True)
    target[invalid] = IGNORE_INDEX
    return target
