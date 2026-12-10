"""Model factory. SegFormer-B0 (MiT-b0 ImageNet encoder + new 4-class all-MLP decoder)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import CLASS_NAMES, NUM_CLASSES


class SegFormer(nn.Module):
    """Thin wrapper: forward(x) returns logits at 1/4 input resolution, shape (B, C, H/4, W/4)."""

    def __init__(self, pretrained: str | None = "nvidia/mit-b0", config_overrides: dict | None = None):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        labels = {"id2label": dict(enumerate(CLASS_NAMES)), "label2id": {n: i for i, n in enumerate(CLASS_NAMES)}}
        if pretrained:
            cfg = SegformerConfig.from_pretrained(pretrained)
            cfg.id2label, cfg.label2id = labels["id2label"], labels["label2id"]  # also sets num_labels = 4
            for k, v in (config_overrides or {}).items():
                setattr(cfg, k, v)
            self.net = SegformerForSemanticSegmentation.from_pretrained(pretrained, config=cfg)
        else:  # random init, used by tests and offline smoke checks
            cfg = SegformerConfig(num_labels=NUM_CLASSES, **labels, **(config_overrides or {}))
            self.net = SegformerForSemanticSegmentation(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(pixel_values=x).logits

    def param_groups(self, lr: float, head_lr_mult: float, weight_decay: float) -> list[dict]:
        enc = [p for p in self.net.segformer.parameters() if p.requires_grad]
        head = [p for p in self.net.decode_head.parameters() if p.requires_grad]
        return [
            {"params": enc, "lr": lr, "weight_decay": weight_decay},
            {"params": head, "lr": lr * head_lr_mult, "weight_decay": weight_decay},
        ]


def build_model(cfg: dict) -> SegFormer:
    m = cfg["model"]
    if m["name"] != "segformer":
        raise ValueError(f"unknown model '{m['name']}' (only 'segformer' is implemented)")
    return SegFormer(pretrained=m.get("pretrained"), config_overrides=m.get("config_overrides"))


def upsample(logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
