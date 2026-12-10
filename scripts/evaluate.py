"""Evaluate a trained run on the expert-labelled test splits (metrics at native 1024x1024 resolution).

    python scripts/evaluate.py --run runs/<id>                 # uses best.pt and the run's saved config
    python scripts/evaluate.py --run runs/<id> --splits test_min3

Writes runs/<id>/eval/<split>.json, <split>_confusion.png and a markdown summary.
mIoU and per-class IoU are the headline; overall pixel accuracy is reported last because soil
dominates the images and inflates it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from marsseg.config import resolve_device
from marsseg.constants import CLASS_NAMES
from marsseg.dataset import AI4MarsDataset
from marsseg.engine import collate_eval, evaluate
from marsseg.model import build_model
from marsseg.runs import seed_everything
from marsseg.transforms import EvalTransform

# Swan et al., CVPRW 2021, Table 4 (DeepLabv3+ / ResNet-101, merged labels, 3-label-agreement test set):
# row-normalised confusion matrix diagonal = per-class recall (%), and overall accuracy 96.67 %.
# The paper reports no test-set IoU / mIoU.
PAPER_MIN3_RECALL = {"soil": 99.10, "bedrock": 94.90, "sand": 93.45, "big_rock": 93.24}
PAPER_MIN3_ACCURACY = 96.67


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    rows = cm.sum(1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm, dtype=float), where=rows > 0) * 100
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title(title, fontsize=9)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(
                j,
                i,
                f"{norm[i, j]:.1f}",
                ha="center",
                va="center",
                color="white" if norm[i, j] > 60 else "black",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, label="% of ground-truth row")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def markdown(split: str, r: dict) -> str:
    pct = lambda v: "n/a" if v != v else f"{100 * v:.2f}"
    lines = [
        f"### {split}",
        "",
        f"mIoU: **{pct(r['mIoU'])}**  ({r['n_images']} images, {r['valid_pixels']:,} scored pixels)",
        "",
        "| class | IoU | recall | precision | GT pixels | paper recall (min3) |",
        "|---|---|---|---|---|---|",
    ]
    for c in CLASS_NAMES:
        paper = f"{PAPER_MIN3_RECALL[c]:.2f}" if split == "test_min3" else "—"
        lines.append(
            f"| {c} | {pct(r['iou'][c])} | {pct(r['recall'][c])} | {pct(r['precision'][c])} | "
            f"{r['gt_pixels'][c]:,} | {paper} |"
        )
    acc_paper = f" (paper: {PAPER_MIN3_ACCURACY:.2f})" if split == "test_min3" else ""
    lines += [
        "",
        f"Mean class recall: {pct(r['mean_recall'])}. Overall pixel accuracy (soil-dominated, secondary): "
        f"{pct(r['pixel_accuracy'])}{acc_paper}.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--splits", nargs="*", default=None)
    p.add_argument("--max-samples", type=int, default=None, help="override; default from the run config")
    args = p.parse_args()

    cfg = yaml.safe_load((args.run / "config.yaml").read_text())
    dev = resolve_device("auto")
    amp = cfg["train"]["amp"] and dev == "cuda"
    seed_everything(cfg["seed"])
    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": None}})  # weights come from checkpoint
    ck = torch.load(args.run / args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.to(dev)

    out = args.run / "eval"
    out.mkdir(exist_ok=True)
    splits = args.splits or cfg["data"]["test_splits"]
    max_samples = args.max_samples if args.max_samples is not None else cfg["data"].get("max_test_samples")
    md = [
        f"# Evaluation of `{args.run.name}` ({args.checkpoint}, epoch {ck.get('epoch')})",
        "",
        f"image size {cfg['data']['image_size']}, hardware preset `{cfg['hardware']}`, max test samples: {max_samples}",
        "",
    ]
    for split in splits:
        ds = AI4MarsDataset(
            cfg["data"]["root"],
            split,
            EvalTransform(cfg["data"]["image_size"]),
            seed=cfg["seed"],
            max_samples=max_samples,
        )
        dl = DataLoader(
            ds, batch_size=cfg["eval"]["batch_size"], collate_fn=collate_eval, num_workers=cfg["data"]["num_workers"]
        )
        r = evaluate(model, dl, dev, amp)
        r.update(
            split=split,
            n_images=len(ds),
            checkpoint=args.checkpoint,
            epoch=ck.get("epoch"),
            image_size=cfg["data"]["image_size"],
            max_samples=max_samples,
        )
        (out / f"{split}.json").write_text(json.dumps(r, indent=2))
        plot_confusion(
            np.array(r["confusion_matrix"], dtype=float), f"{args.run.name}\n{split}", out / f"{split}_confusion.png"
        )
        md.append(markdown(split, r))
        print(markdown(split, r))
    (out / "summary.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
