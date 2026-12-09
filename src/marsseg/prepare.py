"""Convert the Hugging Face parquet shards into plain files + CSV indices.

Layout written under ``out_dir``:
    images/<stem>.JPG            original EDR bytes (not re-encoded)
    rover/<stem>.png             rover mask (1 = rover body)
    range/<stem>.png             range mask (1 = beyond 30 m)
    labels/<split>/<stem>.png    label mask for that split (test splits differ by agreement level)
    index/<split>.csv            one row per sample: stem, image, label, rover, range, group

``train`` is split into ``train`` / ``val`` by location group so that frames taken at the same
place never land on both sides. Training rows whose image also appears in any test split are dropped.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

TEST_SPLITS = ("test_min1", "test_min2", "test_min3")
# MSL NAVCAM EDR names look like NLB_537932733EDR_F0600888NCAM00320M1. The 7 digits after "_F"
# encode the rover location (we take the first 3 as the site and use it as the grouping key).
_LOC_RE = re.compile(r"^[A-Z]{3}_\d{9}[A-Z]{3}_[A-Z](\d{3})(\d{4})")

INDEX_FIELDS = ("stem", "image", "label", "rover", "range", "group")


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


def extract_split(raw_dir: Path, out_dir: Path, split: str, exclude: set[str] | None = None) -> tuple[list[dict], Counter]:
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
        rows.append({
            "stem": stem,
            "image": str(img.relative_to(out_dir)),
            "label": str(lab.relative_to(out_dir)),
            "rover": str(rov.relative_to(out_dir)) if has_rov else "",
            "range": str(rng.relative_to(out_dir)) if has_rng else "",
            "group": location_group(stem),
        })
        stats["kept"] += 1
    return rows, stats


def group_split(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Assign whole location groups to val until ~val_fraction of the images are in val."""
    counts = Counter(r["group"] for r in rows)
    groups = sorted(counts)
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    target = val_fraction * len(rows)
    val_groups: set[str] = set()
    n = 0
    for g in groups:
        if n >= target:
            break
        if g == "unknown":
            continue  # never put unparseable names in val; they stay in train
        val_groups.add(g)
        n += counts[g]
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
