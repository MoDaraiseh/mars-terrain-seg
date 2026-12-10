import numpy as np
import torch
from PIL import Image

from marsseg.constants import IGNORE_INDEX
from marsseg.dataset import AI4MarsDataset
from marsseg.prepare import group_split, location_group, stem_of, write_index
from marsseg.transforms import EvalTransform, TrainTransform


def make_fake_dataset(root, n=3, h=40, w=40, with_masks=True):
    rows = []
    for i in range(n):
        stem = f"NLB_45377705{i}EDR_F0{i:02d}0204NCAM00497M1"
        img = (np.arange(h * w).reshape(h, w) % 255).astype(np.uint8)
        label = np.zeros((h, w), np.uint8)
        label[:, 10:20] = 1
        label[:, 20:30] = 2
        label[:, 30:] = 3
        label[:5] = 255  # unlabelled band
        rover = np.zeros((h, w), np.uint8)
        rover[-5:] = 1  # rover body at the bottom
        rng = np.zeros((h, w), np.uint8)
        rng[5:10] = 1  # far-away band
        for sub, arr, ext in [
            ("images", img, "JPG"),
            ("labels/train", label, "png"),
            ("rover", rover, "png"),
            ("range", rng, "png"),
        ]:
            p = root / sub / f"{stem}.{ext}"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(p, format="PNG")  # PNG bytes even for .JPG: lossless test data
        rows.append(
            {
                "stem": stem,
                "image": f"images/{stem}.JPG",
                "label": f"labels/train/{stem}.png",
                "rover": f"rover/{stem}.png" if with_masks else "",
                "range": f"range/{stem}.png" if with_masks else "",
                "group": location_group(stem),
            }
        )
    write_index(rows, root / "index" / "train.csv")
    return rows


def test_dataset_applies_all_masking_rules(tmp_path):
    make_fake_dataset(tmp_path)
    ds = AI4MarsDataset(tmp_path, "train", EvalTransform(size=40))
    y = ds[0]["target"].numpy()
    assert (y[:10] == IGNORE_INDEX).all()  # unlabelled + beyond 30 m
    assert (y[-5:] == IGNORE_INDEX).all()  # rover
    mid = y[10:-5]
    assert (mid[:, :10] == 0).all() and (mid[:, 10:20] == 1).all()
    assert (mid[:, 20:30] == 2).all() and (mid[:, 30:] == 3).all()


def test_dataset_without_masks_only_ignores_unlabelled(tmp_path):
    make_fake_dataset(tmp_path, with_masks=False)
    y = AI4MarsDataset(tmp_path, "train", EvalTransform(size=40))[0]["target"].numpy()
    assert (y[:5] == IGNORE_INDEX).all() and (y[5:] != IGNORE_INDEX).all()


def test_train_transform_output_values(tmp_path):
    make_fake_dataset(tmp_path)
    ds = AI4MarsDataset(tmp_path, "train", TrainTransform(size=32))
    s = ds[1]
    assert s["image"].shape == (3, 32, 32) and s["image"].dtype == torch.float32
    assert set(torch.unique(s["target"]).tolist()) <= {0, 1, 2, 3, IGNORE_INDEX}


def test_max_samples_is_deterministic(tmp_path):
    make_fake_dataset(tmp_path, n=3)
    a = AI4MarsDataset(tmp_path, "train", EvalTransform(40), seed=5, max_samples=2)
    b = AI4MarsDataset(tmp_path, "train", EvalTransform(40), seed=5, max_samples=2)
    assert [r["stem"] for r in a.rows] == [r["stem"] for r in b.rows] and len(a) == 2


def test_stem_and_group_parsing():
    assert stem_of("NLB_1EDR_F0600888NCAM00320M1_merged.png") == "NLB_1EDR_F0600888NCAM00320M1"
    assert location_group("NLB_537932733EDR_F0600888NCAM00320M1") == "site060"
    assert location_group("weird_name") == "unknown"


def test_group_split_keeps_groups_disjoint():
    rows = [{"stem": str(i), "group": f"site{i % 7:03d}"} for i in range(100)]
    tr, va = group_split(rows, 0.2, seed=0)
    assert {r["group"] for r in tr}.isdisjoint({r["group"] for r in va})
    assert len(tr) + len(va) == 100 and len(va) >= 20


def test_group_split_prefers_representative_val():
    # 20 groups of 10 images: even groups are all soil, odd groups all bedrock -> a good val mixes both.
    rows = []
    for g in range(20):
        for i in range(10):
            soil = 100 if g % 2 == 0 else 0
            rows.append(
                {
                    "stem": f"{g}_{i}",
                    "group": f"site{g:03d}",
                    "px_soil": soil,
                    "px_bedrock": 100 - soil,
                    "px_sand": 0,
                    "px_big_rock": 0,
                }
            )
    tr, va = group_split(rows, 0.2, seed=0, n_candidates=200)
    assert {r["group"] for r in tr}.isdisjoint({r["group"] for r in va})
    soil_share = sum(r["px_soil"] for r in va) / sum(r["px_soil"] + r["px_bedrock"] for r in va)
    assert soil_share == 0.5 and len(va) == 40
