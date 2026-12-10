"""Convert the Hugging Face parquet shards into plain files + CSV indices.

Layout written under ``out_dir``:
    images/<stem>.JPG            original EDR bytes (not re-encoded)
    rover/<stem>.png             rover mask (1 = rover body)
    range/<stem>.png             range mask (1 = beyond 30 m)
    labels/<split>/<stem>.png    label mask for that split (test splits differ by agreement level)
    index/<split>.csv            one row per sample: stem, image, label, rover, range, group

``train`` is split into ``train`` / ``val`` by location group (rover site) so that frames taken at the
same place never land on both sides; among many seeded candidate group sets of the right size, the one
whose class mix is closest to the whole pool is kept. Training rows whose image also appears in any
test split are dropped. Each index row also carries the image's per-class pixel counts after masking.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from .constants import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES
from .masking import build_target

TEST_SPLITS = ("test_min1", "test_min2", "test_min3")
# MSL NAVCAM EDR names look like NLB_537932733EDR_F0600888NCAM00320M1. The 7 digits after "_F"
# encode the rover location (we take the first 3 as the site and use it as the grouping key).
_LOC_RE = re.compile(r"^[A-Z]{3}_\d{9}[A-Z]{3}_[A-Z](\d{3})(\d{4})")

INDEX_FIELDS = ("stem", "image", "label", "rover", "range", "group", *(f"px_{c}" for c in CLASS_NAMES))


def _decode(b: bytes | None) -> np.ndarray | None:
    if b is None:
        return None
    a = np.asarray(Image.open(io.BytesIO(b)))
    return a if a.ndim == 2 else a[..., 0]


def class_pixels(label: bytes, rover: bytes | None, rng: bytes | None) -> list[int]:
    t = build_target(_decode(label), _decode(rover), _decode(rng))
    return np.bincount(t[t != IGNORE_INDEX].ravel(), minlength=NUM_CLASSES).tolist()


def stem_of(path: str) -> str:
    """'NLB_..EDR_..M1.JPG' or '..._merged.png' -> 'NLB_..EDR_..M1'."""
    s = Path(path).stem
    return s[: -len("_merged")] if s.endswith("_merged") else s


def location_group(stem: str) -> str:
    m = _LOC_RE.match(stem)
    if m is None:
        return "unknown"
    return f"site{m.group(1)}"


def _write(path: Path, data: bytes | None) -> bool:
    if data is None:
        return False
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return True


def _iter_rows(parquet_files: list[Path], columns: list[str]):
    for f in parquet_files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=64, columns=columns):
            yield from batch.to_pylist()


def _cell_bytes(cell) -> bytes | None:
    return None if cell is None else cell.get("bytes")


def _cell_path(cell) -> str | None:
    return None if cell is None else cell.get("path")


def test_image_stems(raw_dir: Path) -> set[str]:
    stems: set[str] = set()
    for split in TEST_SPLITS:
        files = sorted(raw_dir.glob(f"{split}-*.parquet"))
        for f in files:
            col = pq.read_table(f, columns=["image"]).column("image").to_pylist()
            stems.update(stem_of(c["path"]) for c in col)
    return stems


def extract_split(
    raw_dir: Path, out_dir: Path, split: str, exclude: set[str] | None = None
) -> tuple[list[dict], Counter]:
    files = sorted(raw_dir.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files for split '{split}' in {raw_dir}")
    stats: Counter = Counter()
    rows: list[dict] = []
    cols = ["image", "label_mask", "rover_mask", "range_mask", "has_masks", "has_labels"]
    for r in _iter_rows(files, cols):
        stats["rows"] += 1
        stem = stem_of(_cell_path(r["image"]))
        if not r["has_labels"] or r["label_mask"] is None:
            stats["dropped_no_label"] += 1
            continue
        if exclude and stem in exclude:
            stats["dropped_in_test"] += 1
            continue
        img = out_dir / "images" / f"{stem}.JPG"
        lab = out_dir / "labels" / split / f"{stem}.png"
        rov = out_dir / "rover" / f"{stem}.png"
        rng = out_dir / "range" / f"{stem}.png"
        _write(img, _cell_bytes(r["image"]))
        _write(lab, _cell_bytes(r["label_mask"]))
        has_rov = _write(rov, _cell_bytes(r["rover_mask"]))
        has_rng = _write(rng, _cell_bytes(r["range_mask"]))
        if not (has_rov and has_rng):
            stats["missing_rover_or_range_mask"] += 1
        counts = class_pixels(_cell_bytes(r["label_mask"]), _cell_bytes(r["rover_mask"]), _cell_bytes(r["range_mask"]))
        rows.append(
            {
                **{f"px_{c}": n for c, n in zip(CLASS_NAMES, counts, strict=True)},
                "stem": stem,
                "image": img.relative_to(out_dir).as_posix(),
                "label": lab.relative_to(out_dir).as_posix(),
                "rover": rov.relative_to(out_dir).as_posix() if has_rov else "",
                "range": rng.relative_to(out_dir).as_posix() if has_rng else "",
                "group": location_group(stem),
            }
        )
        stats["kept"] += 1
    return rows, stats


def _class_mix(rows: list[dict]) -> np.ndarray:
    c = np.array([[int(r.get(f"px_{k}", 0)) for k in CLASS_NAMES] for r in rows], dtype=np.float64).sum(0)
    return c / c.sum() if c.sum() > 0 else c


def group_split(
    rows: list[dict], val_fraction: float, seed: int, n_candidates: int = 2000
) -> tuple[list[dict], list[dict]]:
    """Hold out whole location groups as validation.

    Each candidate shuffles the groups (seeded) and adds them until ~val_fraction of the images are
    in val. If rows carry per-class pixel counts, the candidate whose val class mix is closest (L1)
    to the whole pool is kept; otherwise the first candidate is used. Groups named "unknown" stay in train.
    """
    counts = Counter(r["group"] for r in rows)
    groups = sorted(g for g in counts if g != "unknown")
    target = val_fraction * len(rows)
    has_px = bool(rows) and f"px_{CLASS_NAMES[0]}" in rows[0]
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    pool_mix = _class_mix(rows) if has_px else None
    group_px = (
        {g: np.array([sum(int(r[f"px_{k}"]) for r in by_group[g]) for k in CLASS_NAMES], float) for g in groups}
        if has_px
        else {}
    )

    rng = np.random.default_rng(seed)
    best, best_score = None, np.inf
    for _ in range(n_candidates if has_px else 1):
        order = list(rng.permutation(groups))
        chosen, n = [], 0
        for g in order:
            if n >= target:
                break
            if n + counts[g] > 1.5 * target:  # skip groups that would overshoot badly
                continue
            chosen.append(g)
            n += counts[g]
        if has_px:
            px = sum(group_px[g] for g in chosen)
            score = float(np.abs(px / px.sum() - pool_mix).sum()) if px.sum() > 0 else np.inf
        else:
            score = 0.0
        if score < best_score:
            best, best_score = set(chosen), score
    val_groups = best or set()
    train = [r for r in rows if r["group"] not in val_groups]
    val = [r for r in rows if r["group"] in val_groups]
    return train, val


def write_index(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_index(path: Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))
