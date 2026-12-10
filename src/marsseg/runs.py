"""Reproducibility helpers: seeding and run directories with saved config + environment."""

from __future__ import annotations

import json
import platform
import random
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
import yaml


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


_REPO_DIR = Path(__file__).resolve().parents[2]  # src/marsseg/runs.py -> repository root


def _git(*args: str) -> str | None:
    """Run git in the repository that holds this code (None if that is not a git checkout)."""
    try:
        return subprocess.check_output(["git", *args], cwd=_REPO_DIR, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment_info(device: str) -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": device,
        "cuda_device": torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else None,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "argv": sys.argv,
    }
    info["packages"] = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    return info


def make_run_dir(base: str | Path, name: str, cfg: dict) -> Path:
    run = Path(base) / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
    run.mkdir(parents=True, exist_ok=False)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run / "env.json").write_text(json.dumps(environment_info(cfg["device"]), indent=2))
    return run


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
