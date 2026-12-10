"""Images -> top-down terrain-class and traversability-cost grids (Milestone 2 demo).

Source of terrain classes: the AI4Mars ground-truth labels (default), or a trained run's predictions
(--run). Each image is projected with its own PDS camera model onto the flat-ground grid from
configs/costmap.yaml. Per image, writes to --out:
  <stem>.npz   classes (uint8, 255 = unknown), cost (float, NaN = blocked), lethal, unknown,
               ros (int8 nav_msgs/OccupancyGrid data), plus grid metadata
  <stem>.png   image with classes | top-down classes | top-down cost
and once: config.yaml (the exact settings used) and summary.json.
Grid frame: x forward, y left, origin under the rover; arrays are (rows = y, cols = x) as in gridplan.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from marsseg.camera import CahvorCamera
from marsseg.constants import CLASS_COLORS, CLASS_NAMES, IGNORE_INDEX
from marsseg.costs import costmap_from_labels, costmap_from_probs, load_costmap_config
from marsseg.masking import build_target
from marsseg.pds import load_cameras
from marsseg.prepare import read_index
from marsseg.projection import build_lookup


def pick_stems(rows: list[dict], cams: dict, n: int, seed: int, min_elevation_deg: float) -> list[str]:
    """Seeded pick among images with a camera model, >= 30 % scored pixels and a camera elevation (from
    the PDS label) of at least min_elevation_deg, i.e. looking outwards rather than down at the wheels;
    half of them (rounded down) contain big rock, so obstacles show up in the demo."""
    ok = [
        r
        for r in rows
        if r["stem"] in cams
        and cams[r["stem"]].model_type in ("CAHV", "CAHVOR")
        and (cams[r["stem"]].rover_instrument_elevation_deg or -90.0) >= min_elevation_deg
    ]
    scored = [r for r in ok if sum(int(r[f"px_{c}"]) for c in CLASS_NAMES) >= 0.3 * 1024 * 1024]
    rng = np.random.default_rng(seed)
    rock = sorted(r["stem"] for r in scored if int(r["px_big_rock"]) > 0)
    rest = sorted(r["stem"] for r in scored if int(r["px_big_rock"]) == 0)
    k = min(n // 2, len(rock))
    chosen = list(rng.choice(rock, k, replace=False)) + list(rng.choice(rest, min(n - k, len(rest)), replace=False))
    return sorted(chosen)


def class_rgb(classes: np.ndarray) -> np.ndarray:
    lut = np.full((256, 3), 0.85)
    for i, c in enumerate(CLASS_COLORS):
        lut[i] = [int(c[j : j + 2], 16) / 255 for j in (1, 3, 5)]
    return lut[classes]


def view_box(known: np.ndarray, spec, pad_m: float = 2.0) -> tuple[float, float, float, float]:
    """Square (x0, x1, y0, y1) around the known cells and the rover, so small footprints stay readable."""
    x, y = spec.cell_centres()
    xs, ys = np.r_[x[known], 0.0], np.r_[y[known], 0.0]
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + pad_m
    return cx - half, cx + half, cy - half, cy + half


def show_grid(ax, arr, spec, box=None, **kw):
    """Forward up, the rover's left on the left."""
    ax.imshow(
        np.swapaxes(arr, 0, 1),
        origin="lower",
        extent=[spec.y_min, spec.y_max, spec.x_min, spec.x_max],
        interpolation="nearest",
        **kw,
    )
    if box is not None:
        ax.set_ylim(box[0], box[1])
        ax.set_xlim(box[2], box[3])
    ax.invert_xaxis()
    ax.set_xlabel("left of rover (m)")
    ax.set_ylabel("ahead of rover (m)")
    ax.plot([0], [0], marker="^", ms=9, color="k")


def figure(path, stem, image, classes_img, cm, class_grid, spec, source):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(1, 3, figsize=(17, 6))
    ax[0].imshow(image, cmap="gray")
    over = class_rgb(classes_img)
    alpha = np.where(classes_img == IGNORE_INDEX, 0.0, 0.45)[..., None]
    ax[0].imshow(np.concatenate([over, alpha], axis=2))
    ax[0].set_title(f"{stem}\n{source}", fontsize=9)
    ax[0].axis("off")
    box = view_box(class_grid != IGNORE_INDEX, spec)
    show_grid(ax[1], class_rgb(class_grid), spec, box)
    ax[1].set_title("top-down terrain class (grey = unknown)", fontsize=10)
    ax[1].legend(
        handles=[Patch(color=c, label=n) for n, c in zip(CLASS_NAMES, CLASS_COLORS, strict=True)],
        fontsize=8,
        loc="upper left",
        frameon=False,
    )
    cost = np.where(cm.blocked(), np.nan, cm.cost)
    cmap = ListedColormap(plt.get_cmap("YlOrBr")(np.linspace(0.1, 0.9, 256)))
    cmap.set_bad("#2b2b2b")
    show_grid(ax[2], np.ma.masked_invalid(cost), spec, box, cmap=cmap, vmin=0, vmax=1)
    im = ax[2].images[-1]
    fig.colorbar(im, ax=ax[2], fraction=0.046, pad=0.04, label="traversal cost")
    ax[2].set_title("cost (dark = obstacle: big rock or unknown)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/costmap.yaml")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--split", default="test_min1")
    ap.add_argument("--stems", nargs="*", help="explicit images; default: seeded pick")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-elevation", type=float, default=-25.0, help="for the seeded pick (degrees)")
    ap.add_argument("--run", type=Path, help="trained run dir: use its predictions instead of ground truth")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--out", default="reports/m2/costmaps")
    a = ap.parse_args()
    cfg = load_costmap_config(a.config)
    spec, ccfg = cfg["grid"], cfg["costs"]
    proc, out = Path(a.processed), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = load_cameras(proc / "cameras.json")
    rows = {r["stem"]: r for r in read_index(proc / "index" / f"{a.split}.csv")}
    stems = a.stems or pick_stems(list(rows.values()), cams, a.n, a.seed, a.min_elevation)

    model = None
    if a.run:
        import torch

        from marsseg.config import resolve_device
        from marsseg.inference import predict
        from marsseg.model import build_model

        rcfg = yaml.safe_load((a.run / "config.yaml").read_text())
        dev = resolve_device("auto")
        model = build_model({**rcfg, "model": {**rcfg["model"], "pretrained": None}})
        ck = torch.load(a.run / a.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        model.to(dev)
        size = rcfg["data"]["image_size"]

    summary = {
        "config": a.config,
        "split": a.split,
        "seed": a.seed,
        "min_elevation_deg": a.min_elevation,
        "source": str(a.run or "ground truth"),
        "images": {},
    }
    for stem in stems:
        r, g = rows[stem], cams[stem]
        image = np.array(Image.open(proc / r["image"]).convert("L"))
        rover = np.array(Image.open(proc / r["rover"])) if r["rover"] else None
        rng = np.array(Image.open(proc / r["range"])) if r["range"] else None
        lk = build_lookup(
            CahvorCamera.from_geometry(g),
            spec,
            ground=cfg["ground"],
            rover_quaternion=g.rover_quaternion,
            max_range_m=cfg["max_range_m"],
        )
        if model is None:
            classes_img = build_target(np.array(Image.open(proc / r["label"])), rover, rng)
            class_grid = lk.sample(classes_img)
            cm = costmap_from_labels(class_grid, spec, ccfg)
            source = "ground-truth labels"
        else:
            classes_img, probs = predict(model, image, size, dev)
            if rover is not None:  # the rover body is never terrain
                classes_img = np.where(rover > 0, IGNORE_INDEX, classes_img).astype(np.uint8)
                probs = np.where(rover[None] > 0, np.nan, probs)
            class_grid = lk.sample(classes_img)
            cm = costmap_from_probs(lk.sample(probs, fill=np.nan), spec, ccfg)
            source = f"predictions of {a.run.name}/{a.checkpoint}"
        np.savez_compressed(
            out / f"{stem}.npz",
            classes=class_grid,
            cost=cm.cost,
            lethal=cm.lethal,
            unknown=cm.unknown,
            ros=cm.to_ros_costmap(),
            resolution=spec.resolution,
            origin=np.array(spec.origin),
            frame="x forward, y left; rows=y, cols=x",
        )
        figure(out / f"{stem}.png", stem, image, classes_img, cm, class_grid, spec, source)
        known = class_grid != IGNORE_INDEX
        summary["images"][stem] = {
            "known_cells": int(known.sum()),
            "cells": int(known.size),
            "class_cells": {n: int((class_grid == i).sum()) for i, n in enumerate(CLASS_NAMES)},
            "blocked_cells": int(cm.blocked().sum()),
        }
        print(stem, summary["images"][stem])
    resolved = {**yaml.safe_load(Path(a.config).read_text())}
    resolved["costs"] = {**asdict(ccfg), "lethal_classes": list(ccfg.lethal_classes)}
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
