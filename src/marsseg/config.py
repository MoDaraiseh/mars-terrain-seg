"""YAML config loading with hardware presets and dotted CLI overrides.

The config file holds a `hardware_presets` mapping. `hardware: auto` picks the `gpu` preset alias
when CUDA is available and the `cpu` alias otherwise; any preset name can be forced instead.
The chosen preset is deep-merged over the base config and the resolved config is saved with each run.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import yaml


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _parse_value(s: str):
    return yaml.safe_load(s)


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for o in overrides or []:
        key, _, val = o.partition("=")
        if not _:
            raise ValueError(f"override must look like a.b=value, got '{o}'")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = _parse_value(val)
    return cfg


def resolve_device(requested: str = "auto") -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def load_config(path: str | Path, preset: str | None = None, overrides: list[str] | None = None) -> dict:
    raw = yaml.safe_load(Path(path).read_text())
    cfg = apply_overrides(raw, overrides or [])  # allow overriding `hardware`/`device` themselves
    device = resolve_device(cfg.get("device", "auto"))
    presets = cfg.pop("hardware_presets", {})
    aliases = cfg.pop("hardware_aliases", {"gpu": "t4", "cpu": "cpu_smoke"})
    choice = preset or cfg.get("hardware", "auto")
    if choice == "auto":
        choice = aliases["gpu" if device == "cuda" else "cpu"]
    if choice not in presets:
        raise ValueError(f"unknown hardware preset '{choice}'; available: {sorted(presets)}")
    cfg = deep_merge(cfg, presets[choice])
    cfg = apply_overrides(cfg, overrides or [])  # CLI overrides win over the preset
    cfg["hardware"] = choice
    cfg["device"] = device
    if device == "cpu" and cfg["train"].get("amp"):
        cfg["train"]["amp"] = False  # fp16 autocast is a CUDA feature here
    return cfg
