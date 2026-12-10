"""Fetch NAVCAM camera models (CAHVOR) and rover attitude for AI4Mars images from NASA's PDS.

    python scripts/fetch_camera_models.py                         # the three test splits (322 images)
    python scripts/fetch_camera_models.py --splits val test_min3  # any splits in data/processed/index

1. Streams MSLNAV_0XXX/INDEX/INDEX.TAB (~560 MB, read once, not stored) and keeps the rows whose
   PRODUCT_ID matches an AI4Mars image -> data/raw/pds/index_ai4mars.tab (~16 MB).
2. Downloads each needed label (~30 KB) -> data/raw/pds/labels/<stem>.LBL (cached).
3. Parses them -> data/processed/cameras.json  {stem: NavcamGeometry}, merged with what is already there.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from marsseg.pds import DATA_URL, INDEX_LBL_URL, INDEX_URL, geometry_from_label, index_columns, label_paths
from marsseg.prepare import read_index


def get(url: str, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - network errors of all kinds: retry with backoff
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError


def filtered_index(stems: set[str], cols: dict[str, tuple[int, int]], cache: Path) -> list[str]:
    """INDEX.TAB rows whose PRODUCT_ID is one of `stems` (cached; re-streamed only if stems are missing)."""
    lo, hi = cols["PRODUCT_ID"]
    pid = lambda line: line[lo:hi].strip().strip('"').strip()
    if cache.exists():
        rows = cache.read_text(encoding="latin-1").splitlines()
        if stems <= {pid(r) for r in rows}:
            return rows
    print(f"streaming {INDEX_URL} (~560 MB; a few minutes) ...")
    keep, n = [], 0
    with urllib.request.urlopen(INDEX_URL, timeout=120) as r:
        for raw in r:
            n += 1
            line = raw.decode("latin-1").rstrip("\r\n")
            if pid(line) in stems:
                keep.append(line)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(keep) + "\n", encoding="latin-1")
    print(f"scanned {n:,} index rows, kept {len(keep):,}")
    return keep


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/processed"))
    p.add_argument("--cache", type=Path, default=Path("data/raw/pds"))
    p.add_argument("--splits", nargs="+", default=["test_min1", "test_min2", "test_min3"])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    all_stems = {r["stem"] for f in (args.root / "index").glob("*.csv") for r in read_index(f)}
    wanted = sorted({r["stem"] for s in args.splits for r in read_index(args.root / "index" / f"{s}.csv")})
    cols = index_columns(get(INDEX_LBL_URL).decode("latin-1"))
    rows = filtered_index(all_stems, cols, args.cache / "index_ai4mars.tab")
    paths = label_paths(rows, cols)
    missing = [s for s in wanted if s not in paths]
    if missing:
        print(f"warning: {len(missing)} images not in the PDS index, e.g. {missing[:3]}")

    lab_dir = args.cache / "labels"; lab_dir.mkdir(parents=True, exist_ok=True)

    def fetch(stem: str) -> str:
        f = lab_dir / f"{stem}.LBL"
        if not f.exists():
            f.write_bytes(get(DATA_URL + paths[stem]))
        return stem

    todo = [s for s in wanted if s in paths]
    with ThreadPoolExecutor(args.workers) as ex:
        for i, _ in enumerate(ex.map(fetch, todo), 1):
            if i % 100 == 0 or i == len(todo):
                print(f"labels: {i}/{len(todo)}")

    out = args.root / "cameras.json"
    cams = json.loads(out.read_text()) if out.exists() else {}
    problems = []
    for s in todo:
        g = geometry_from_label((lab_dir / f"{s}.LBL").read_text(encoding="latin-1"))
        if (g.lines, g.line_samples, g.first_line, g.first_line_sample) != (1024, 1024, 1, 1):
            problems.append((s, "not a full 1024x1024 frame"))
        if g.model_type != "CAHVOR" or g.model_frame != "ROVER_NAV_FRAME":
            problems.append((s, f"{g.model_type} in {g.model_frame}"))
        cams[s] = g.to_dict()
    out.write_text(json.dumps(cams, indent=0))
    print(f"wrote {out} ({len(cams)} cameras); unusual labels: {len(problems)}")
    for s, why in problems[:10]:
        print("  ", s, why)


if __name__ == "__main__":
    main()
