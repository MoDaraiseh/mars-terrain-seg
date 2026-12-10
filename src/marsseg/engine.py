"""Training and evaluation loops."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .constants import IGNORE_INDEX
from .metrics import ConfusionMatrix
from .model import upsample


def collate_eval(batch: list[dict]) -> dict:
    """Images are all resized to the same size; native-resolution targets may differ, so keep a list."""
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "target": [b["target"] for b in batch],
        "stem": [b["stem"] for b in batch],
    }


def poly_lr_lambda(total_steps: int, warmup_steps: int, power: float = 1.0):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return (1 - progress) ** power

    return f


def train_one_epoch(
    model,
    loader: DataLoader,
    optimizer,
    scheduler,
    scaler,
    device: str,
    amp: bool,
    class_weights: torch.Tensor | None = None,
    log_every: int = 50,
) -> dict:
    model.train()
    total, n = 0.0, 0
    pbar = tqdm(loader, desc="train", leave=False)
    for step, batch in enumerate(pbar):
        x = batch["image"].to(device, non_blocking=True)
        y = batch["target"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = upsample(model(x), y.shape[-2:])
        loss = F.cross_entropy(logits.float(), y, weight=class_weights, ignore_index=IGNORE_INDEX)
        if not torch.isfinite(loss):
            if (y != IGNORE_INDEX).any():
                raise FloatingPointError(f"non-finite loss at step {step}")
            continue  # batch with every pixel ignored: nothing to learn
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item()
        n += 1
        if step % log_every == 0:
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
    return {"train_loss": total / max(1, n), "train_steps": n}


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: str, amp: bool) -> dict:
    """Predictions are upsampled to each target's native resolution before scoring."""
    model.eval()
    cm = ConfusionMatrix()
    for batch in tqdm(loader, desc="eval", leave=False):
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(x)
        for i, t in enumerate(batch["target"]):
            pred = upsample(logits[i : i + 1].float(), t.shape[-2:]).argmax(1)[0]
            cm.update(pred.cpu(), t)
    return cm.compute()


def composition_weights(counts: list[int]) -> torch.Tensor:
    """Paper's weighting (Swan et al. 2021, Sec. 4): w_c = 1 - composition_c."""
    total = sum(counts)
    if total == 0 or any(math.isnan(c) for c in counts):
        raise ValueError("bad class counts")
    return torch.tensor([1.0 - c / total for c in counts], dtype=torch.float32)
