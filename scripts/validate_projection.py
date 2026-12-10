"""Sanity-check the camera models + flat-ground projection against the AI4Mars range masks.

AI4Mars masks every pixel farther than 30 m. If the PDS camera model, our CAHVOR code and the
flat-ground assumption were all right, the rays through the edge of that mask would hit the ground
about 30 m away. Real terrain is not flat, so this is a plausibility check, not a calibration: it
tells us how far off the flat-ground map is near its far edge.

For every image with both a range mask and a camera model: take the mask's boundary pixels (mask
pixels with an unmasked 4-neighbour, away from the image border and the rover mask), intersect their
rays with the ground plane ("rover" and "level" models), and record the distance from the camera
centre ("rover_median_m" / "level_median_m" per image; "hit_frac" = share of edge pixels whose ray
reaches the plane at all). Writes per-image medians to reports/m2/projection_check.csv and a summary JSON/figure.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from marsseg.camera import CahvorCamera
from marsseg.pds import load_cameras
from marsseg.prepare import read_index
from marsseg.projection import ray_ground_range


def boundary_pixels(rng: np.ndarray, rover: np.ndarray | None, margin: int = 2) -> np.ndarray:
    m = rng > 0
    free = ~m
    nb = np.zeros_like(m)
    nb[1:] |= free[:-1]
    nb[:-1] |= free[1:]
    nb[:, 1:] |= free[:, :-1]
    nb[:, :-1] |= free[:, 1:]
    edge = m & nb
    if rover is not None:
        r = rover > 0
        near = r.copy()
        for _ in range(margin):
            near[1:] |= near[:-1].copy()
            near[:-1] |= near[1:].copy()
            near[:, 1:] |= near[:, :-1].copy()
            near[:, :-1] |= near[:, 1:].copy()
        edge &= ~near
    edge[:margin] = edge[-margin:] = False
    edge[:, :margin] = edge[:, -margin:] = False
    rows, cols = np.nonzero(edge)
    return np.c_[cols, rows].astype(float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--splits", nargs="+", default=["test_min1", "val"])
    ap.add_argument("--out", default="reports/m2")
    ap.add_argument("--max-points", type=int, default=2000, help="boundary pixels sampled per image (seeded)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    proc, out = Path(a.processed), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = load_cameras(proc / "cameras.json")
    rng_gen = np.random.default_rng(a.seed)
    rows, skipped = [], {"no_camera": 0, "no_range_mask": 0, "no_boundary": 0}
    seen = set()
    for split in a.splits:
        for r in read_index(proc / "index" / f"{split}.csv"):
            stem = r["stem"]
            if stem in seen:
                continue
            seen.add(stem)
            g = cams.get(stem)
            if g is None or g.model_type not in ("CAHV", "CAHVOR"):
                skipped["no_camera"] += 1
                continue
            if not r["range"]:
                skipped["no_range_mask"] += 1
                continue
            rmask = np.array(Image.open(proc / r["range"]))
            rover = np.array(Image.open(proc / r["rover"])) if r["rover"] else None
            xy = boundary_pixels(rmask, rover)
            if len(xy) == 0:
                skipped["no_boundary"] += 1
                continue
            if len(xy) > a.max_points:
                xy = xy[np.sort(rng_gen.choice(len(xy), a.max_points, replace=False))]
            cam = CahvorCamera.from_geometry(g)
            row = {
                "_row": r,
                "stem": stem,
                "split": split,
                "n_boundary_px": len(xy),
                "camera_height_m": round(float(-cam.C[2]), 4),
            }
            for ground in ("rover", "level"):
                t = ray_ground_range(cam, xy, ground=ground, rover_quaternion=g.rover_quaternion)
                hit = np.isfinite(t)
                row[f"{ground}_hit_frac"] = round(float(hit.mean()), 4)
                row[f"{ground}_median_m"] = round(float(np.nanmedian(t)), 3) if hit.any() else ""
            rows.append(row)
    with open(out / "projection_check.csv", "w", newline="") as f:
        fields = [k for k in rows[0] if not k.startswith("_")]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = {"images": len(rows), "skipped": skipped, "splits": a.splits, "seed": a.seed}
    for ground in ("rover", "level"):
        v = np.array([r[f"{ground}_median_m"] for r in rows if r[f"{ground}_median_m"] != ""], float)
        hf = np.array([r[f"{ground}_hit_frac"] for r in rows])
        summary[ground] = {
            "images_with_hits": len(v),
            "median_of_image_medians_m": round(float(np.median(v)), 2),
            "p10_p90_m": [round(float(np.percentile(v, 10)), 2), round(float(np.percentile(v, 90)), 2)],
            "share_images_within_25_35m": round(float(np.mean((v >= 25) & (v <= 35))), 3),
            "mean_hit_fraction": round(float(hf.mean()), 3),
        }
    (out / "projection_check.json").write_text(json.dumps(summary, indent=2))
    figure(rows, proc, cams, out / "projection_check.png")
    print(json.dumps(summary, indent=2))


def figure(rows: list[dict], proc: Path, cams: dict, path: Path) -> None:
    """Histogram of per-image edge distances + the p10 / p50 / p90 images (rover plane) with the
    flat-ground 10/20/30 m contours drawn over the AI4Mars >30 m mask."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    have = sorted((r for r in rows if r["rover_median_m"] != ""), key=lambda r: r["rover_median_m"])
    picks = [have[int(q * (len(have) - 1))] for q in (0.1, 0.5, 0.9)]
    fig = plt.figure(figsize=(15, 9.5))
    ax = fig.add_subplot(2, 1, 1)
    bins = np.arange(0, 101, 2.5)
    for ground, colour in (("rover", "#257de0"), ("level", "#f47230")):
        v = np.array([r[f"{ground}_median_m"] for r in rows if r[f"{ground}_median_m"] != ""], float)
        ax.hist(
            np.clip(v, 0, 100),
            bins=bins,
            histtype="step",
            lw=2,
            color=colour,
            label=f"{ground} plane (n={len(v)}, values > 100 m drawn at 100)",
        )
    ax.axvline(30, color="0.3", ls="--", lw=1)
    ax.text(30.5, ax.get_ylim()[1] * 0.92, "30 m (where the mask edge should be on flat ground)", fontsize=9)
    ax.set_xlabel("median flat-ground distance of the >30 m mask edge, per image (m)")
    ax.set_ylabel("images")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    yy, xx = np.mgrid[0:1024:4, 0:1024:4]
    grid_xy = np.c_[xx.ravel(), yy.ravel()].astype(float)
    for i, (r, q) in enumerate(zip(picks, ("p10", "median", "p90"), strict=True)):
        a = fig.add_subplot(2, 3, 4 + i)
        g = cams[r["stem"]]
        cam = CahvorCamera.from_geometry(g)
        row = r["_row"]
        img = np.array(Image.open(proc / row["image"]).convert("L"))
        rm = np.array(Image.open(proc / row["range"]))
        t = ray_ground_range(cam, grid_xy).reshape(xx.shape)
        a.imshow(img, cmap="gray")
        a.imshow(np.ma.masked_equal(rm, 0), cmap="autumn", alpha=0.35, vmin=0, vmax=1)
        cs = a.contour(xx, yy, t, levels=[10, 20, 30], colors=["#00b894", "#00b894", "#f2a600"], linewidths=[1, 1, 2])
        a.clabel(cs, fmt="%d m", fontsize=8)
        a.set_title(f"{q}: {r['stem']}\nedge at {r['rover_median_m']:.1f} m on the rover plane", fontsize=8)
        a.axis("off")
    fig.suptitle("Flat-ground projection vs AI4Mars >30 m mask (red tint)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()
