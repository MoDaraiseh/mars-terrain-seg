"""Check the flat-ground projection (and the AI4Mars >30 m mask) against MSL's own stereo range maps.

For a seeded sample of test/val images, download the matching NAVCAM range product (RNG_F: per-pixel
distance from the left camera, metres, same pixel grid as the EDR; 0 = no stereo) from the PDS
"msl_navcam_processed" bundle, then compare per pixel:
  * flat-ground range (ray from our EDR camera model to the ground plane) vs stereo range, binned by
    stereo range; pixels whose ray misses the plane count as misses;
  * the AI4Mars range mask vs "stereo range > 30 m".
Also checks that the product's RANGE_ORIGIN equals our camera centre (both moved to SITE_FRAME).
Downloads (~4 MB each) are cached in data/raw/pds/rng/. Writes reports/m2/stereo_check.{json,csv,png}.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from marsseg.camera import CahvorCamera, quaternion_to_matrix
from marsseg.pds import _floats, load_cameras, parse_odl
from marsseg.prepare import read_index
from marsseg.projection import ray_ground_range

PROCESSED_URL = "https://planetarydata.jpl.nasa.gov/img/data/msl/msl_navcam_processed/"
BINS = [(0, 5), (5, 10), (10, 20), (20, 30)]


def get(url: str, retries: int = 3) -> bytes | None:
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if i == retries - 1:
                raise
        except OSError:
            if i == retries - 1:
                raise
    return None


def fetch(stem: str, sol_dir: str, cache: Path) -> Path | None:
    """Download <RNG stem>.LBL/.IMG into cache; returns the label path or None if not archived."""
    rng = stem.replace("EDR_", "RNG_")
    lbl, img = cache / f"{rng}.LBL", cache / f"{rng}.IMG"
    if lbl.exists() and img.exists():
        return lbl
    missing = cache / f"{rng}.missing"
    if missing.exists():
        return None
    for vol in ("DATA_V1", "DATA"):
        t = get(f"{PROCESSED_URL}{vol}/{sol_dir}/{rng}.LBL")
        if t is None:
            continue
        data = get(f"{PROCESSED_URL}{vol}/{sol_dir}/{rng}.IMG")
        if data is None:
            continue
        img.write_bytes(data)
        lbl.write_bytes(t)
        return lbl
    missing.touch()
    return None


def read_range(lbl: Path) -> tuple[np.ndarray, dict]:
    odl = parse_odl(lbl.read_text(errors="replace"))
    top, im = odl[""], odl["IMAGE"]
    record = int(top["RECORD_BYTES"])
    start = int(_floats(top["^IMAGE"].split(",")[-1])[0]) - 1
    lines, samples = int(im["LINES"]), int(im["LINE_SAMPLES"])
    assert im["SAMPLE_TYPE"] == "IEEE_REAL" and int(im["SAMPLE_BITS"]) == 32 and int(im["BANDS"]) == 1
    raw = lbl.with_suffix(".IMG").read_bytes()
    arr = np.frombuffer(raw, ">f4", count=lines * samples, offset=start * record).reshape(lines, samples)
    return arr.astype(np.float64), odl


def figure(summary: dict, path: Path) -> None:
    """Median and p90 relative error of flat-ground range, per stereo-range bin, for both ground models."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{a}-{b} m" for a, b in BINS]
    x = np.arange(len(BINS))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, (ground, colour) in enumerate((("rover", "#257de0"), ("level", "#f47230"))):
        med = [100 * summary[ground][l]["median_abs_rel_err"] for l in labels]
        p90 = [100 * summary[ground][l]["p90_abs_rel_err"] for l in labels]
        off = (k - 0.5) * 0.18
        ax.vlines(x + off, med, p90, color=colour, lw=2, alpha=0.5)
        ax.plot(x + off, med, "o", color=colour, ms=7, label=f"{ground} plane: median (dot) to p90 (line end)")
        for xi, m in zip(x + off, med, strict=True):
            ax.annotate(
                f"{m:.0f}%",
                (xi, m),
                textcoords="offset points",
                xytext=(-22 if k == 0 else 6, -3),
                fontsize=8,
                color=colour,
            )
    ax.set_yscale("log")
    ax.set_ylim(1, 300)
    ax.set_xlim(-0.7, len(BINS) - 0.4)
    ax.set_xticks(x, labels)
    ax.set_xlabel("true (stereo) distance from the camera")
    ax.set_ylabel("|flat-ground range - stereo range| / stereo range (%)")
    ax.set_title(
        f"Flat-ground projection error vs MSL stereo range ({summary['with_range_product']} images)", fontsize=10
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--splits", nargs="+", default=["test_min1", "val"])
    ap.add_argument("--n", type=int, default=60, help="images to sample (seeded)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="data/raw/pds/rng")
    ap.add_argument("--out", default="reports/m2")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from an existing stereo_check.json")
    a = ap.parse_args()
    if a.plot_only:
        figure(json.loads((Path(a.out) / "stereo_check.json").read_text()), Path(a.out) / "stereo_check.png")
        return
    proc, cache, out = Path(a.processed), Path(a.cache), Path(a.out)
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    cams = load_cameras(proc / "cameras.json")
    # PATH_NAME (e.g. DATA/SOL00709/) of every AI4Mars EDR, from the cached PDS index subset
    sol_of = {}
    for line in Path("data/raw/pds/index_ai4mars.tab").read_text().splitlines():
        f = [x.strip().strip('"').strip() for x in line.split(",")]
        sol_of[f[7]] = f[4].rstrip("/").split("/")[-1]
    rows = {}
    for s in a.splits:
        for r in read_index(proc / "index" / f"{s}.csv"):
            g = cams.get(r["stem"])
            if g is not None and g.model_type in ("CAHV", "CAHVOR") and r["stem"] in sol_of:
                rows.setdefault(r["stem"], r)
    stems = sorted(rows)
    pick = [
        stems[i] for i in np.sort(np.random.default_rng(a.seed).choice(len(stems), min(a.n, len(stems)), replace=False))
    ]
    with ThreadPoolExecutor(6) as ex:
        labels = list(ex.map(lambda s: fetch(s, sol_of[s], cache), pick))

    per_image, pooled = [], {"rover": {b: [] for b in BINS}, "level": {b: [] for b in BINS}}
    miss = {"rover": {b: [0, 0] for b in BINS}, "level": {b: [0, 0] for b in BINS}}
    mask_counts = np.zeros(4, np.int64)  # [far&masked, far&unmasked, near&masked, near&unmasked]
    masked_no_stereo = masked_total = 0
    for stem, lbl in zip(pick, labels, strict=True):
        if lbl is None:
            continue
        rng, odl = read_range(lbl)
        g, r = cams[stem], rows[stem]
        cam = CahvorCamera.from_geometry(g)
        valid = rng > 0
        rover = np.array(Image.open(proc / r["rover"])) > 0 if r["rover"] else np.zeros_like(valid)
        rmask = np.array(Image.open(proc / r["range"])) > 0 if r["range"] else None
        # camera centre consistency: RANGE_ORIGIN (site) vs rover origin + R * C (our EDR model)
        rc = odl["ROVER_COORD_SYSTEM_PARMS"]
        c_site = (
            np.array(_floats(rc["ORIGIN_OFFSET_VECTOR"]))
            + quaternion_to_matrix(_floats(rc["ORIGIN_ROTATION_QUATERNION"])) @ cam.C
        )
        origin_err = float(
            np.linalg.norm(c_site - np.array(_floats(odl["DERIVED_IMAGE_PARMS"]["MSL:RANGE_ORIGIN_VECTOR"])))
        )
        yy, xx = np.nonzero(valid & ~rover)
        xy = np.c_[xx, yy].astype(float)
        truth = rng[yy, xx]
        row = {"stem": stem, "stereo_px": len(xy), "range_origin_vs_camera_m": round(origin_err, 4)}
        for ground in ("rover", "level"):
            t = ray_ground_range(cam, xy, ground=ground, rover_quaternion=g.rover_quaternion)
            for b in BINS:
                sel = (truth >= b[0]) & (truth < b[1])
                hit = sel & np.isfinite(t)
                pooled[ground][b].append(np.abs(t[hit] - truth[hit]) / truth[hit])
                miss[ground][b][0] += int((sel & ~np.isfinite(t)).sum())
                miss[ground][b][1] += int(sel.sum())
            near = (truth < 10) & np.isfinite(t)
            row[f"{ground}_median_rel_err_lt10m"] = (
                round(float(np.median(np.abs(t[near] - truth[near]) / truth[near])), 4) if near.any() else ""
            )
        if rmask is not None:
            far = rng > 30
            sel = valid & ~rover
            mask_counts += [
                (far & rmask & sel).sum(),
                (far & ~rmask & sel).sum(),
                (~far & rmask & sel).sum(),
                (~far & ~rmask & sel).sum(),
            ]
            masked_total += int((rmask & ~rover).sum())
            masked_no_stereo += int((rmask & ~rover & ~valid).sum())
        per_image.append(row)

    summary = {
        "sampled": len(pick),
        "with_range_product": len(per_image),
        "seed": a.seed,
        "splits": a.splits,
        "range_origin_vs_camera_m_max": max(r["range_origin_vs_camera_m"] for r in per_image),
    }
    for ground in ("rover", "level"):
        summary[ground] = {}
        for b in BINS:
            e = np.concatenate(pooled[ground][b]) if pooled[ground][b] else np.array([])
            summary[ground][f"{b[0]}-{b[1]} m"] = {
                "pixels": int(miss[ground][b][1]),
                "ray_misses_plane_share": round(miss[ground][b][0] / max(miss[ground][b][1], 1), 4),
                "median_abs_rel_err": round(float(np.median(e)), 4) if e.size else None,
                "p90_abs_rel_err": round(float(np.percentile(e, 90)), 4) if e.size else None,
            }
    fm, fu, nm, nu = (int(x) for x in mask_counts)
    summary["ai4mars_range_mask_vs_stereo"] = {
        "stereo_gt30m_pixels_masked_share": round(fm / max(fm + fu, 1), 4),
        "stereo_le30m_pixels_masked_share": round(nm / max(nm + nu, 1), 4),
        "masked_pixels_without_stereo_share": round(masked_no_stereo / max(masked_total, 1), 4),
    }
    (out / "stereo_check.json").write_text(json.dumps(summary, indent=2))
    with open(out / "stereo_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0]))
        w.writeheader()
        w.writerows(per_image)
    figure(summary, out / "stereo_check.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
