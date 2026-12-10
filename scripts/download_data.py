"""Download the AI4Mars MSL parquet files from Hugging Face (pinned revision).

Source: https://huggingface.co/datasets/hassanjbara/AI4MARS (built from the
merged AI4Mars v0.1 MSL release). Train is ~6.2 GB, each test split ~110 MB.

    python scripts/download_data.py --splits test_min3          # quick start
    python scripts/download_data.py                              # everything
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "hassanjbara/AI4MARS"
# Pin the dataset revision so every run sees the same bytes.
REVISION = "93dbb79de6cd234799750b6129fbfb3b197582fa"
ALL_SPLITS = ["train", "test_min1", "test_min2", "test_min3"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--splits", nargs="+", default=ALL_SPLITS, choices=ALL_SPLITS)
    p.add_argument(
        "--max-train-shards",
        type=int,
        default=None,
        help="Only fetch the first N of the 13 train shards (for quick experiments).",
    )
    args = p.parse_args()

    files = HfApi().list_repo_files(REPO_ID, repo_type="dataset", revision=REVISION)
    wanted: list[str] = []
    for split in args.splits:
        shard_files = sorted(f for f in files if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
        if split == "train" and args.max_train_shards is not None:
            shard_files = shard_files[: args.max_train_shards]
        wanted += shard_files

    for f in wanted:
        path = hf_hub_download(REPO_ID, f, repo_type="dataset", revision=REVISION, local_dir=args.out)
        print(f"ok  {path}")


if __name__ == "__main__":
    main()
