"""Build the README results table from real evaluation outputs (runs/*/eval/*.json).

Each row names the run folder (whose config.yaml is the resolved config) and the base config
file with its hardware preset. Only full test-set evaluations are included: runs with the cpu_smoke preset or with a
max_samples limit are skipped, so smoke-test numbers can never reach the table.

    python scripts/results_table.py                 # prints markdown
    python scripts/results_table.py --split test_min1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from marsseg.constants import CLASS_NAMES

EXPECTED_TEST_IMAGES = 322


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--split", default="test_min3")
    args = p.parse_args()
    pct = lambda v: "n/a" if v != v else f"{100 * v:.2f}"
    rows = []
    for f in sorted(args.runs.glob(f"*/eval/{args.split}.json")):
        r = json.loads(f.read_text())
        cfg = yaml.safe_load((f.parents[1] / "config.yaml").read_text())
        if cfg.get("hardware") == "cpu_smoke" or r.get("max_samples") or r["n_images"] != EXPECTED_TEST_IMAGES:
            continue
        rows.append(
            f"| `{f.parents[1].name}` | `configs/{cfg['name']}.yaml` ({cfg['hardware']}) | "
            f"{cfg['data']['image_size']} | {r['epoch'] + 1} | **{pct(r['mIoU'])}** | "
            + " | ".join(pct(r["iou"][c]) for c in CLASS_NAMES)
            + f" | {pct(r['mean_recall'])} | {pct(r['pixel_accuracy'])} |"
        )
    head = (
        "| run | config (preset) | input px | best epoch | mIoU | "
        + " | ".join(f"IoU {c}" for c in CLASS_NAMES)
        + " | mean recall | pixel acc. |\n|---"
        + "|---" * (len(CLASS_NAMES) + 6)
        + "|"
    )
    print(f"Split: `{args.split}`\n\n{head}")
    print("\n".join(rows) if rows else "| _pending_ |" + " pending |" * (len(CLASS_NAMES) + 6))


if __name__ == "__main__":
    main()
