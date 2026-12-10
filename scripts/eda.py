"""Exploratory data analysis of the prepared dataset. Writes to reports/eda/:

    class_distribution.csv / .md / .png   pixel counts per class and split, after masking
    masking_breakdown.csv                 how many pixels each ignore rule removes
    image_sizes.json                      image / label resolutions per split
    overlays/*.png                        sample images with their (masked) labels

Also writes data/processed/index/train_class_pixels.json (used by train.class_weights=composition).

    python scripts/eda.py                       # all splits
    python scripts/eda.py --max-images 200      # quick look
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

from marsseg.constants import CLASS_COLORS, CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES
from marsseg.masking import build_target
from marsseg.prepare import read_index

SPLITS = ["train", "val", "test_min1", "test_min2", "test_min3"]
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"


def _mask(p: Path) -> np.ndarray:
    a = np.asarray(Image.open(p))
    return a if a.ndim == 2 else a[..., 0]


def scan(args: tuple[str, dict]) -> dict:
    root, r = Path(args[0]), args[1]
    with Image.open(root / r["image"]) as im:
        img_size = im.size
    label = _mask(root / r["label"])
    rover = _mask(root / r["rover"]) if r["rover"] else None
    rng = _mask(root / r["range"]) if r["range"] else None
    labelled = label < NUM_CLASSES
    out = {
        "img_size": img_size,
        "label_size": label.shape[::-1],
        "raw": np.bincount(
            np.where(label == IGNORE_INDEX, NUM_CLASSES, np.minimum(label, NUM_CLASSES + 1)).ravel(),
            minlength=NUM_CLASSES + 2,
        ).tolist(),  # 0..3, 255, other
        "labelled_on_rover": int((labelled & (rover != 0)).sum()) if rover is not None else 0,
        "labelled_beyond_30m": int((labelled & (rng != 0)).sum()) if rng is not None else 0,
        "rover_px": int((rover != 0).sum()) if rover is not None else 0,
        "range_px": int((rng != 0).sum()) if rng is not None else 0,
        "total_px": int(label.size),
    }
    t = build_target(label, rover, rng)
    out["target"] = np.bincount(t[t != IGNORE_INDEX].ravel(), minlength=NUM_CLASSES).tolist()
    return out


def summarise(results: list[dict]) -> dict:
    s = {"images": len(results), "target": np.zeros(NUM_CLASSES, np.int64), "raw": np.zeros(NUM_CLASSES + 2, np.int64)}
    for k in ("labelled_on_rover", "labelled_beyond_30m", "rover_px", "range_px", "total_px"):
        s[k] = sum(r[k] for r in results)
    for r in results:
        s["target"] += r["target"]
        s["raw"] += r["raw"]
    s["img_sizes"] = Counter(f"{w}x{h}" for w, h in (r["img_size"] for r in results))
    s["label_sizes"] = Counter(f"{w}x{h}" for w, h in (r["label_size"] for r in results))
    s["images_with_big_rock"] = sum(1 for r in results if r["target"][3] > 0)
    s["images_fully_ignored"] = sum(1 for r in results if sum(r["target"]) == 0)
    return s


def plot_distribution(stats: dict, path: Path) -> None:
    splits = [s for s in ("train", "val", "test_min3") if s in stats]
    fig, axes = plt.subplots(1, len(splits), figsize=(3.6 * len(splits), 2.6), dpi=200, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, split in zip(axes, splits, strict=True):
        c = stats[split]["target"]
        share = 100 * c / c.sum()
        y = np.arange(NUM_CLASSES)[::-1]
        ax.barh(y, share, color=CLASS_COLORS, height=0.62, edgecolor="white", linewidth=1)
        for yi, v in zip(y, share, strict=True):
            ax.text(v + 1.5, yi, f"{v:.2f}%" if v < 1 else f"{v:.1f}%", va="center", fontsize=7, color=TEXT)
        ax.set_yticks(y, CLASS_NAMES, fontsize=8, color=TEXT)
        ax.set_title(f"{split}  ({stats[split]['images']:,} images)", fontsize=8, color=TEXT, loc="left")
        ax.set_xlim(0, 100)
        ax.tick_params(axis="x", labelsize=7, colors=MUTED, length=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_xlabel("% of scored pixels (after masking)", fontsize=7, color=MUTED)
    fig.suptitle("AI4Mars MSL: class share of labelled pixels", fontsize=9, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def overlay(root: Path, r: dict, path: Path, title: str) -> None:
    img = np.asarray(Image.open(root / r["image"]).convert("L")).astype(np.float32) / 255
    rover = _mask(root / r["rover"]) if r["rover"] else None
    rng = _mask(root / r["range"]) if r["range"] else None
    t = build_target(_mask(root / r["label"]), rover, rng)
    rgb = np.repeat(img[..., None], 3, axis=2)
    over = rgb.copy()
    for k, col in enumerate(CLASS_COLORS):
        over[t == k] = 0.45 * rgb[t == k] + 0.55 * np.array(to_rgb(col))
    over[t == IGNORE_INDEX] *= 0.55  # ignored (unlabelled / rover / >30 m): darkened, no colour
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), dpi=150)
    for ax, im, sub in zip(axes, (rgb, over), ("image", "label after masking (dark = ignored)"), strict=True):
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(sub, fontsize=8, color=TEXT)
    if rover is not None and rover.any():
        axes[1].contour(rover != 0, levels=[0.5], colors="white", linewidths=0.9)
    if rng is not None and rng.any():
        axes[1].contour(rng != 0, levels=[0.5], colors="#c8c8c8", linewidths=0.9, linestyles="dotted")
    handles = [Patch(facecolor=c, label=n) for c, n in zip(CLASS_COLORS, CLASS_NAMES, strict=True)]
    handles += [
        Patch(facecolor="#3a3a3a", label="ignored"),
        Line2D([], [], color="#9a9a9a", lw=1.2, label="rover mask edge (solid)"),
        Line2D([], [], color="#9a9a9a", lw=1.2, ls="dotted", label="30 m range edge (dotted)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=7, fontsize=6, frameon=False, handlelength=1.6, columnspacing=1.0
    )
    fig.suptitle(title, fontsize=8, color=TEXT)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("reports/eda"))
    p.add_argument("--max-images", type=int, default=None, help="per split, for a quick look")
    p.add_argument("--n-overlays", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    stats: dict = {}
    for split in SPLITS:
        f = args.root / "index" / f"{split}.csv"
        if not f.exists():
            continue
        rows = read_index(f)
        if args.max_images and len(rows) > args.max_images:
            rows = [rows[i] for i in sorted(rng.choice(len(rows), args.max_images, replace=False))]
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(scan, [(str(args.root), r) for r in rows], chunksize=32))
        stats[split] = summarise(res)
        print(split, stats[split]["images"], "images; target class pixels:", stats[split]["target"].tolist())

    with (args.out / "class_distribution.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "split",
                "images",
                *CLASS_NAMES,
                *[f"{c}_pct" for c in CLASS_NAMES],
                "images_with_big_rock",
                "images_fully_ignored",
            ]
        )
        for s, d in stats.items():
            c = d["target"]
            w.writerow(
                [
                    s,
                    d["images"],
                    *c.tolist(),
                    *[f"{100 * v / c.sum():.4f}" for v in c],
                    d["images_with_big_rock"],
                    d["images_fully_ignored"],
                ]
            )
    with (args.out / "masking_breakdown.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "split",
                "total_px",
                "unlabelled_255_px",
                "other_value_px",
                "rover_px",
                "beyond_30m_px",
                "labelled_but_on_rover_px",
                "labelled_but_beyond_30m_px",
                "scored_px",
                "scored_pct",
            ]
        )
        for s, d in stats.items():
            sc = int(d["target"].sum())
            w.writerow(
                [
                    s,
                    d["total_px"],
                    int(d["raw"][NUM_CLASSES]),
                    int(d["raw"][NUM_CLASSES + 1]),
                    d["rover_px"],
                    d["range_px"],
                    d["labelled_on_rover"],
                    d["labelled_beyond_30m"],
                    sc,
                    f"{100 * sc / d['total_px']:.2f}",
                ]
            )
    md = [
        "| split | images | " + " | ".join(CLASS_NAMES) + " | images with big rock | images with no scored pixel |",
        "|---" * (NUM_CLASSES + 4) + "|",
    ]
    for s, d in stats.items():
        c = d["target"]
        md.append(
            f"| {s} | {d['images']:,} | "
            + " | ".join(f"{100 * v / c.sum():.2f}%" for v in c)
            + f" | {d['images_with_big_rock']:,} | {d['images_fully_ignored']:,} |"
        )
    (args.out / "class_distribution.md").write_text("\n".join(md) + "\n")
    (args.out / "image_sizes.json").write_text(
        json.dumps(
            {s: {"image": dict(d["img_sizes"]), "label": dict(d["label_sizes"])} for s, d in stats.items()}, indent=2
        )
    )
    plot_distribution(stats, args.out / "class_distribution.png")

    if "train" in stats and not args.max_images:
        (args.root / "index" / "train_class_pixels.json").write_text(
            json.dumps(
                {
                    "classes": list(CLASS_NAMES),
                    "counts": dict(zip(CLASS_NAMES, map(int, stats["train"]["target"]), strict=True)),
                },
                indent=2,
            )
        )

    ov = args.out / "overlays"
    ov.mkdir(exist_ok=True)
    for old in ov.glob("*.png"):
        old.unlink()  # keep only this run's samples
    for split, n in (("train", args.n_overlays - 3), ("test_min3", 2)):
        f = args.root / "index" / f"{split}.csv"
        if not f.exists():
            continue
        rows = read_index(f)
        for i in sorted(rng.choice(len(rows), n, replace=False)):
            overlay(args.root, rows[i], ov / f"{split}_{rows[i]['stem']}.png", f"{split}: {rows[i]['stem']}")
        if split == "train":
            # one extra sample chosen for a large visible rover area, to show the rover mask at work
            scored = lambda r: sum(int(r[f"px_{c}"]) for c in CLASS_NAMES) / (1024 * 1024)
            cand = [
                rows[i]
                for i in rng.choice(len(rows), min(200, len(rows)), replace=False)
                if rows[i]["rover"] and scored(rows[i]) >= 0.3
            ]
            share = [(_mask(args.root / r["rover"]) != 0).mean() for r in cand]
            r = cand[int(np.argmax(share))]
            overlay(
                args.root,
                r,
                ov / f"train_rover_{r['stem']}.png",
                f"train (largest rover area among 200 random with >=30% scored pixels): {r['stem']}",
            )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
