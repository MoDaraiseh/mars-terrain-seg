# Data: what AI4Mars contains and how this repo uses it

All facts below were checked against the dataset card, the paper ([Swan et al. 2021](../README.md#references)) and the
files themselves; the numbers come from `scripts/eda.py` (outputs in [`reports/eda/`](../reports/eda)).

## Getting it

```bash
python scripts/download_data.py      # ~6.5 GB from Hugging Face, pinned to revision 93dbb79
python scripts/prepare_data.py       # parquet -> data/processed/{images,labels,rover,range,index}  (~5.4 GB)
python scripts/eda.py                # reports/eda/*  (+ training class counts used for optional class weights)
```

`download_data.py --splits test_min3` fetches a single test split (~110 MB) for a quick start. After
`prepare_data.py`, `data/raw/` can be deleted.

## What the data is

- **Source**: Hugging Face [`hassanjbara/AI4MARS`](https://huggingface.co/datasets/hassanjbara/AI4MARS), built from the
  merged **AI4Mars v0.1** MSL release (its `prepare.py` reads `ai4mars-dataset-merged-0.1`), not the v0.6 on
  [Zenodo](https://zenodo.org/records/15995036).
- **Images**: all 1024×1024 single-channel Curiosity NAVCAM EDRs, in every split (`reports/eda/image_sizes.json`).
- **Labels**: values 0–3 for soil, bedrock, sand, big rock and **255 = no label / null** (HF card; verified: no other
  values occur).
- **Rover mask** (`MXY`): 1 = rover hardware visible. **Range mask** (`RNG`): 1 = farther than 30 m.
- **Test set**: Hugging Face splits the official expert-labelled test set into `test_min1/2/3`: the same 322 images
  with different label coverage. In all three, every labelled pixel had 100% expert agreement, with at least 1, 2 or 3
  expert labels per pixel respectively (paper, Sec. 3.3). **`test_min3` is the headline split**, because JPL's
  reported numbers use it; `min1` and `min2` are reported too.
- **Train**: 18,130 rows, of which 2,066 have no label (dropped), leaving **16,064 labelled images**. The 322 test
  images are among the unlabelled rows; `prepare_data.py` still explicitly drops any training row whose image is in a
  test split (0 here), so a future data version can't leak.

## Validation split (my own; Hugging Face has none)

Whole rover **sites** are held out, so near-duplicate frames from one location never appear on both sides. The site
is the 3 digits after `_F` in the file name (for example `F0400278` = site 40, drive 278, which matches the
coordinate-system index in the image's PDS label); sorted by spacecraft clock, this number never decreases over the
16,064 images, as a location counter should.

A plain seeded pick of sites gave a bedrock-heavy val set (5 sites, 6.9% soil vs. 41.0% in the remaining train set),
so `prepare_data.py` tries 2,000 seeded candidate site sets of ~10% of the images and keeps the one whose class mix is
closest to the whole pool: **8 sites, 1,677 images**; train keeps 14,387 images from 69 sites. Re-running the split
reproduces it exactly, and no site appears on both sides.

## Masking rules (loss *and* metrics)

`marsseg.masking.build_target` sets a pixel to the ignore index **255** if its label is outside 0–3 (incl. 255), if
the rover mask is non-zero, or if the range mask is non-zero. It runs at native resolution, before any resize, and
masks are only ever resized with nearest-neighbour, so the ignored region is exactly what the dataset defines. The
loss uses `CrossEntropyLoss(ignore_index=255)` and the confusion matrix skips the same pixels. Unit tests in
`tests/test_masking.py`, `tests/test_transforms.py`, `tests/test_dataset.py` and `tests/test_metrics.py` cover each
rule, their combination, 0/255-valued masks, resize/crop/flip/padding and the loss/metric agreement.

In this release the labels already respect the masks: **0 labelled pixels** fall on the rover or beyond 30 m in any
split (`reports/eda/masking_breakdown.csv`). The masking is therefore a safety net here; it will matter for other
label sources (e.g. M4).

## EDA highlights

Class share of scored pixels after masking:

| split | images | soil | bedrock | sand | big rock | images with big rock | images with no scored pixel |
|---|---|---|---|---|---|---|---|
| train | 14,387 | 37.24% | 49.81% | 12.01% | 0.94% | 2,023 | 133 |
| val | 1,677 | 37.25% | 49.72% | 12.24% | 0.79% | 203 | 30 |
| test_min1 | 322 | 45.86% | 30.89% | 23.05% | 0.20% | 53 | 0 |
| test_min2 | 322 | 49.10% | 27.36% | 23.46% | 0.08% | 20 | 1 |
| test_min3 | 322 | 51.35% | 22.39% | 26.19% | 0.07% | 5 | 35 |

![class distribution](../reports/eda/class_distribution.png)

- **Big rock is rare everywhere, and in `test_min3` it occurs in only 5 of 322 images (77,698 pixels).** Its IoU on
  the headline split is therefore very noisy; `test_min1` (53 images) is a better read on big rock.
- The test set has more soil and sand and less bedrock than train.
- Only 35–58% of pixels are scored (train 55.7%, `test_min3` 34.7%). Rover hardware covers ~21% of pixels and the
  >30 m region ~11%. (Those regions are also unlabelled, so the percentages in `masking_breakdown.csv` overlap and
  are not additive.)
- 133 train and 30 val images have no scored pixel at all (e.g. frames of the rover deck); they contribute nothing to
  the loss.
- 298 of the 322 test images come from sites that also appear in the training split: the test set measures
  in-distribution performance, and the site-held-out val split is the stricter generalisation check.

Sample overlays (dark = ignored; solid white outline = rover mask, dotted = 30 m limit) are in
[`reports/eda/overlays/`](../reports/eda/overlays); [`notebooks/eda.ipynb`](../notebooks/eda.ipynb) displays all EDA
outputs.

![rover mask overlay](../reports/eda/overlays/train_rover_NLB_510590249EDR_F0530636NCAM00320M1.png)

## Licensing

The Hugging Face card says CC0-1.0 while the Zenodo record says CC-BY-4.0; this project follows the stricter
CC-BY-4.0 and cites the paper. The data is not redistributed here: the scripts download it.
