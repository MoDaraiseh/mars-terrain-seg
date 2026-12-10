"""Extract parquet shards into files + CSV indices (see src/marsseg/prepare.py).

python scripts/prepare_data.py --raw data/raw/data --out data/processed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from marsseg.prepare import TEST_SPLITS, extract_split, group_split, test_image_stems, write_index


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("data/raw/data"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    summary: dict = {"val_fraction": args.val_fraction, "seed": args.seed}
    for split in TEST_SPLITS:
        if not list(args.raw.glob(f"{split}-*.parquet")):
            print(f"skip {split}: not downloaded")
            continue
        rows, stats = extract_split(args.raw, args.out, split)
        write_index(rows, args.out / "index" / f"{split}.csv")
        summary[split] = dict(stats)
        print(split, dict(stats))

    if list(args.raw.glob("train-*.parquet")):
        exclude = test_image_stems(args.raw)
        rows, stats = extract_split(args.raw, args.out, "train", exclude=exclude)
        train, val = group_split(rows, args.val_fraction, args.seed)
        write_index(train, args.out / "index" / "train.csv")
        write_index(val, args.out / "index" / "val.csv")
        stats.update(
            train=len(train),
            val=len(val),
            train_groups=len({r["group"] for r in train}),
            val_groups=len({r["group"] for r in val}),
            unknown_group=sum(r["group"] == "unknown" for r in rows),
        )
        summary["train"] = dict(stats)
        print("train", dict(stats))
    else:
        print("skip train: not downloaded")

    (args.out / "index").mkdir(parents=True, exist_ok=True)
    (args.out / "index" / "prepare_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
