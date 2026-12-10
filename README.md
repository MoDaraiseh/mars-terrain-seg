# Mars terrain segmentation (AI4Mars) → traversability → A*

Semantic segmentation of Curiosity (MSL) NAVCAM images into **soil (0), bedrock (1), sand (2) and big rock (3)**,
using NASA JPL's [AI4Mars](https://zenodo.org/records/15995036) dataset. Later milestones turn the predictions into a
traversability cost grid and plan paths on it with [`gridplan`](https://github.com/MoDaraiseh/astar-planner) A*.

| Milestone | Status |
|---|---|
| **M1** data pipeline, EDA, SegFormer-B0 baseline, evaluation | code done and tested; **full training not run yet** (see [Results](#results)) |
| **M2** class → cost mapping, flat-ground projection to a top-down grid | done and checked against MSL stereo range; demo uses ground-truth labels until a trained model exists (see [M2](#m2-traversability-cost-grid)) |
| M3 `gridplan` A* on that grid, path drawn on the image | planned |
| M4 run on my ROS 2 rover's camera | planned |

## Setup

Python 3.11 (developed and tested on 3.11; the Colab notebook was also tested on 3.13). With [uv](https://docs.astral.sh/uv/):

```bash
uv venv -p 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements-dev.txt && uv pip install -e . --no-deps
```

or with pip: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements-dev.txt && pip install -e . --no-deps`.

`requirements.txt` pins every direct dependency. The pinned `torch==2.15.0` from PyPI is a CUDA build on Linux and
a CPU build on Windows/macOS; both run on CPU.

## Data

```bash
python scripts/download_data.py      # ~6.5 GB from Hugging Face, pinned to revision 93dbb79
python scripts/prepare_data.py       # parquet -> data/processed/{images,labels,rover,range,index}  (~5.4 GB)
python scripts/eda.py                # reports/eda/*  (+ training class counts used for optional class weights)
```

`download_data.py --splits test_min3` fetches only one test split (~110 MB) for a quick start.
After `prepare_data.py`, `data/raw/` can be deleted.

### What the data is (checked against the dataset card, the paper and the files themselves)

- **Source**: Hugging Face [`hassanjbara/AI4MARS`](https://huggingface.co/datasets/hassanjbara/AI4MARS), built from the
  merged **AI4Mars v0.1** MSL release (its `prepare.py` reads `ai4mars-dataset-merged-0.1`), not the v0.6 on Zenodo.
- **Images**: all 1024×1024 single-channel NAVCAM EDRs, in every split (`reports/eda/image_sizes.json`).
- **Labels**: values 0–3 for the classes and **255 = no label / null** (HF card; verified: no other values occur).
- **Rover mask** (`MXY`): 1 = rover hardware visible. **Range mask** (`RNG`): 1 = farther than 30 m.
- **Test set**: HF *does* separate the official expert-labelled test set into three splits, `test_min1/2/3`, 322 images
  each, with the same images and different label coverage. In all three, every labelled pixel had 100% expert
  agreement, with at least 1, 2 or 3 expert labels per pixel respectively ([Swan et al. 2021](#references), Sec. 3.3).
  **`test_min3` is the headline split**, because JPL's reported numbers use it; `min1` and `min2` are reported too.
- **Train**: 18,130 rows, of which 2,066 have no label (dropped), leaving **16,064 labelled images**. The 322 test
  images are among the unlabelled rows; `prepare_data.py` still explicitly drops any training row whose image is in a
  test split (0 here), so a future data version can't leak.
- **Validation split (my own; there is none on HF)**: whole rover **sites** are held out, so near-duplicate frames from
  one location never appear on both sides. The site is the 3 digits after `_F` in the file name; sorted by spacecraft
  clock, this number never decreases over the 16,064 images, which is what a location counter should do. Choosing 5
  random sites gave a bedrock-heavy val set (6.9% soil vs. ~41% in train), so `prepare_data.py` tries 2,000 seeded
  candidate site sets of ~10% of the images and keeps the one whose class mix is closest to the whole pool:
  **8 sites, 1,677 images**; train keeps 14,387 images from 69 sites.

### Masking rules (loss *and* metrics)

`marsseg.masking.build_target` sets a pixel to the ignore index **255** if its label is outside 0–3 (incl. 255), if
the rover mask is non-zero, or if the range mask is non-zero. It runs at native resolution, before any resize, and
masks are only ever resized with nearest-neighbour, so the ignored region is exactly what the dataset defines. The
loss uses `CrossEntropyLoss(ignore_index=255)` and the confusion matrix skips the same pixels. Unit tests in
`tests/test_masking.py`, `tests/test_transforms.py`, `tests/test_dataset.py` and `tests/test_metrics.py` cover each rule,
their combination, 0/255-valued masks, resize/crop/flip/padding and the loss/metric agreement.

In this release the labels already respect the masks: **0 labelled pixels** fall on the rover or beyond 30 m in any
split (`reports/eda/masking_breakdown.csv`). The masking is therefore a safety net here, and it will matter for other
label sources (e.g. M4).

### EDA highlights (`reports/eda/`)

Class share of scored pixels after masking:

| split | images | soil | bedrock | sand | big rock | images with big rock | images with no scored pixel |
|---|---|---|---|---|---|---|---|
| train | 14,387 | 37.24% | 49.81% | 12.01% | 0.94% | 2,023 | 133 |
| val | 1,677 | 37.25% | 49.72% | 12.24% | 0.79% | 203 | 30 |
| test_min1 | 322 | 45.86% | 30.89% | 23.05% | 0.20% | 53 | 0 |
| test_min2 | 322 | 49.10% | 27.36% | 23.46% | 0.08% | 20 | 1 |
| test_min3 | 322 | 51.35% | 22.39% | 26.19% | 0.07% | 5 | 35 |

![class distribution](reports/eda/class_distribution.png)

- **Big rock is rare everywhere, and in `test_min3` it occurs in only 5 of 322 images (77,698 pixels).** Its IoU on the
  headline split is therefore very noisy; `test_min1` (53 images) is a better read on big rock.
- The test set has more soil and sand and less bedrock than train.
- Only 35–58% of pixels are scored (train 55.7%, `test_min3` 34.7%). Rover hardware covers ~21% of pixels on average
  and the >30 m region ~11%. (Those regions are also unlabelled, so the percentages in `masking_breakdown.csv` overlap
  and are not additive.)
- 133 train and 30 val images have no scored pixel at all (e.g. frames of the rover deck); they contribute nothing to
  the loss.

Sample overlays (dark = ignored; solid white outline = rover mask, dotted = 30 m limit) are in `reports/eda/overlays/`:

![rover mask overlay](reports/eda/overlays/train_rover_NLB_510590249EDR_F0530636NCAM00320M1.png)

## Model: SegFormer-B0

[SegFormer](https://arxiv.org/abs/2105.15203)-B0: a MiT-b0 encoder pretrained on ImageNet-1k (`nvidia/mit-b0`) plus a
newly initialised all-MLP decoder with 4 outputs; **3.7 M parameters**. Why this one rather than DeepLabv3-ResNet50:

- it is ~11× smaller than DeepLabv3-ResNet50 (≈42 M), so it trains at 512 px with large batches on a free T4 and can
  later run on the rover's on-board computer (M4);
- its hierarchical transformer encoder gives multi-scale context without dilated convolutions, and it is a strong
  accuracy-per-FLOP baseline on standard benchmarks;
- trade-off: NVIDIA's pretrained SegFormer weights are under the *NVIDIA Source Code License for SegFormer*, which
  allows non-commercial use only ("research or evaluation purposes"); fine for a portfolio, but note it. JPL's baseline was a different family (DeepLabv3+), so this is not a like-for-like architecture comparison.

The grey NAVCAM image is replicated to 3 channels and normalised with ImageNet statistics. Training uses random
zoom (1–2×, where 1× fits the short side to the crop) + random crop + horizontal flip + mild brightness/contrast jitter.
There are no vertical flips or rotations, because the camera geometry has a consistent horizon. AdamW (lr 6e-5,
decoder lr ×10, wd 0.01), linear warm-up then poly decay, optional fp16 mixed precision. Class weights are off by default;
`train.class_weights=composition` uses the paper's `1 − class share` weighting.

## Training

All settings are in `configs/segformer_b0.yaml`. The device is auto-detected (`cuda` if available, else `cpu`) and
`hardware: auto` picks a **hardware preset** to match:

| preset | when | image size | batch | AMP | samples |
|---|---|---|---|---|---|
| `cpu_smoke` | no CUDA (e.g. my laptop: Ryzen 7 7730U, integrated graphics) | 128 | 2 | off | 16 train / 4 val / 8 per test split |
| `t4` | CUDA (Colab / Kaggle T4, 16 GB) | 512 | 16 | fp16 | all |

```bash
python scripts/train.py --config configs/segformer_b0.yaml                      # preset follows the device
python scripts/train.py --config configs/segformer_b0.yaml --preset t4 --set train.batch_size=8 train.epochs=30
python scripts/train.py --config configs/segformer_b0.yaml --stop-after-epoch 9  # stop cleanly, then:
python scripts/train.py --resume runs/<run-id>
```

Every run directory `runs/<timestamp>_<name>_<preset>/` contains the **resolved config** (`config.yaml`), `env.json`
(Python/torch versions, device, GPU name, git commit + dirty flag, all installed package versions, command line),
`metrics.jsonl` (per-epoch train loss and val mIoU / IoU / accuracy), `best.pt` (best val mIoU) and `last.pt` (full
training state for resuming).

**Reproducibility, as measured:** seeds are fixed (Python, NumPy, torch, data order, and a per-sample augmentation RNG
keyed on seed/epoch/index, so results don't depend on the worker count). On CPU, two identical runs give identical
losses and val mIoU, and a run stopped with `--stop-after-epoch` and resumed matches an uninterrupted run exactly. On
GPU, cuDNN is set to deterministic mode, but bilinear-upsampling backward and fp16 kernels are not bit-deterministic,
so expect small run-to-run differences there.

### On Colab (T4): `colab/train_t4.ipynb`

The notebook runs the whole T4 job: clone → install → data → train → evaluate → results table.

1. Upload `mars-terrain-seg.bundle` to `MyDrive/`, or push the repo to GitHub and set `REPO_SOURCE` to its URL.
2. Open `colab/train_t4.ipynb` in Colab, choose *Runtime → Change runtime type → T4 GPU*, then *Run all*.
3. Optionally run once with `QUICK_CHECK = True` first: 1 epoch on 256 images, written to a separate folder that
   never reaches the results table.

How it behaves:
- **Code and dependencies.** It keeps **Colab's preinstalled torch**, which is built for Colab's GPU driver, and installs
  every other pinned requirement. The torch version actually used is saved in each run's `env.json`.
- **Data.** The raw parquet files are cached on Drive (`MyDrive/marsseg/raw_cache`, ~6.5 GB) so later sessions skip
  the Hugging Face download. Set `CACHE_RAW_ON_DRIVE = False` if Drive is short on space.
- **Runs** are written to `MyDrive/marsseg/runs/`. If the session disconnects, re-run the notebook: `RESUME = "auto"`
  continues the newest unfinished run. `STOP_AFTER_EPOCH` stops cleanly to fit a time limit.

**Tested so far:** the notebook was executed outside Colab in a Colab-like environment (Python 3.13.18, torch
2.14.1+cu130 on CPU, with the cpu_smoke preset): a quick check, a stop/auto-resume cycle and the final evaluation and
results table all ran. It has **not yet run on a real Colab T4**, so GPU memory use and time per epoch at 512 px /
batch 16 are still unmeasured. The first epoch's `seconds` field will tell you.

### On Kaggle (T4): `kaggle/train_t4.ipynb`

1. Upload `mars-terrain-seg.bundle` as a private Kaggle *Dataset* and add it to the notebook as an input. The notebook
   finds it anywhere under `/kaggle/input`. Alternatively, set `REPO_SOURCE` to a GitHub URL.
2. In the notebook's settings: *Accelerator → GPU T4 x2* (training uses one GPU) and *Internet → On*. Kaggle may ask
   for phone verification first.
3. Run interactively with `QUICK_CHECK = True`, then set it to `False` and use *Save Version → Save & Run All* for the
   real run, which runs in the background.

How it differs from the Colab notebook:
- **Storage:** there is no Drive. Code and data (~12 GB) go to `/tmp/marsseg`, which is not saved. Only run folders
  (~60 MB each) go to `/kaggle/working`, which is saved as the version's output. The notebook checks free space and
  internet access up front.
- **Data without downloading:** if you attach a Dataset containing the 16 parquet files, it is used instead of the
  Hugging Face download.
- **Resuming:** if a version ends before the last epoch (time limit or `STOP_AFTER_EPOCH`), add that version's output
  as an input and run again. Unfinished runs under `/kaggle/input` are copied back, re-pointed at the new session's
  data, and resumed.

**Tested so far:** executed outside Kaggle in the same Colab-like environment (Kaggle's image is built on Colab's)
with simulated `/kaggle/input` and `/kaggle/working`. Covered: quick check; a version stopped after epoch 0, then
resumed in a fresh session from its attached output, with losses identical to an uninterrupted run; evaluation; and
the results table. **Not yet run on Kaggle itself**, and Kaggle's current session and disk limits could not be checked
from here.

## Evaluation

```bash
python scripts/evaluate.py --run runs/<run-id>          # best.pt on test_min3, test_min2, test_min1
python scripts/results_table.py --split test_min3       # markdown rows for the table below
```

Predictions are upsampled to the native 1024×1024 labels before scoring, so results don't depend on the input size.
Each split gets `eval/<split>.json` (confusion matrix in pixels, per-class IoU / recall / precision, mIoU, mean recall,
pixel accuracy), `eval/<split>_confusion.png` (row-normalised) and `eval/summary.md`. **mIoU and per-class IoU are the
headline.** Overall pixel accuracy is reported last, because the majority classes dominate it.
`results_table.py` ignores `cpu_smoke` runs and anything evaluated on fewer than all 322 test images.

## Results

**No full training run has been done yet**, so the table is empty on purpose. It will be filled from
`scripts/results_table.py` (the last cell of the Colab or Kaggle notebook prints it) after the T4 run.

Split: `test_min3`

| run | input px | best epoch | mIoU | IoU soil | IoU bedrock | IoU sand | IoU big_rock | mean recall | pixel acc. |
|---|---|---|---|---|---|---|---|---|---|
| _no full evaluation yet_ | | | | | | | | | |

The CPU smoke runs (16 training images at 128 px for 1–3 epochs) only prove that the pipeline runs end to end; their
numbers are meaningless and deliberately not reported.

### Comparing with JPL's baseline, honestly

[Swan et al. 2021](#references) trained **DeepLabv3+ with a ResNet-101** backbone (not DeepLabv3-ResNet50) at 513×513 and
report, on the 3-label-agreement test set (`test_min3`), for the model trained on merged labels (their Table 4):

| | soil | bedrock | sand | big rock | overall pixel accuracy |
|---|---|---|---|---|---|
| per-class **recall** (row-normalised confusion-matrix diagonal), % | 99.10 | 94.90 | 93.45 | 93.24 | **96.67** |

What can and cannot be compared:

- The "**>96%**" is **overall pixel accuracy**. On `test_min3`, soil + sand are 77.5% of scored pixels and big rock is
  0.07%, so a model can score high accuracy while doing badly on big rock.
- The paper reports **no IoU / mIoU on the test set** (its mIoU figure is on random validation sets, given only as a
  chart). Our mIoU therefore has **no paper counterpart**. The fair comparison is **per-class recall + overall accuracy on
  `test_min3`**, which `evaluate.py` prints next to the paper's values.
- Big-rock recall on `test_min3` is computed from 5 images; the paper's 93.24% is subject to the same small sample.
- Our training data is the HF v0.1 merged release with our own site-held-out val split; JPL's exact training split and
  label version may differ, and the architecture differs. Treat the comparison as indicative.

## M2: traversability cost grid

```
image ─► classes (labels, or model probabilities) ─► per-pixel cost / obstacle
                       │
PDS camera model ──────┴─► each grid cell centre → CAHVOR projection → pixel → value
```

**Camera geometry.** Every AI4Mars image is a Curiosity NAVCAM EDR. Its PDS label carries the CAHVOR camera model (in
`ROVER_NAV_FRAME`) and the rover attitude quaternion. `scripts/fetch_camera_models.py` finds the labels in the
`MSLNAV_0XXX` index and caches them in `data/processed/cameras.json`. That covers all 1,999 test + val images; 2 val
images have no camera model (`MODEL_TYPE = NONE`) and are skipped. `marsseg.camera.CahvorCamera` implements projection
(radial distortion included), ray inversion and the ground homography. The tests check it against the label's own
derived pointing angles.

**Ground grid.** It is flat ground for v1 (`marsseg.projection`). The plane is z = 0 of `ROVER_NAV_FRAME`, the
nominal surface under the rover (`ground: rover`); a gravity-level plane through the same point (`ground: level`) is
also available. The grid frame follows ROS REP-103: x forward, y **left**, origin under the rover. Cells are 0.1 m on
a ±30 m square (NAVCAM pans, so an image can face any direction). Arrays are (rows = y, cols = x) with `origin` at
the outer corner of cell (0, 0), as in `gridplan`. Each cell centre is projected into the image and takes the class
of the pixel it lands on. Cells behind the camera, outside the image, or more than `max_range_m` = 30 m from the
camera are unknown.

**Costs** (`configs/costmap.yaml`, `marsseg.costs`). These are design choices, not measurements:

| class | cost in [0, 1] | `gridplan` step cost (weight 4) |
|---|---|---|
| soil | 0.1 | 1.4 × step |
| bedrock | 0.3 | 2.2 × step |
| sand | 0.8 | 4.2 × step |
| big rock | obstacle | blocked |
| unknown (unlabelled, rover, >30 m, out of view) | obstacle | blocked |

Unknown space under the rover itself (radius `start_free_radius_m` = 1.5 m) counts as traversable at cost 0.3,
because the rover is standing on it. With model output, a cell is an obstacle when P(big rock) ≥ 0.5; otherwise its
cost is the probability-weighted mean over the other classes.

- `TerrainCostmap.to_gridplan()` returns a `gridplan.OccupancyGrid` with costs attached. The tests run
  `gridplan.astar` on it: the planner goes around big rock, and prefers a soil detour over crossing sand.
- `to_ros_costmap()` returns `nav_msgs/OccupancyGrid` data: −1 unknown, 100 lethal, 0–98 cost. Read it back with
  `gridplan.ros.grid_from_msg(..., occupied_threshold=100)`. The default threshold of 50 would block sand.

```bash
python scripts/fetch_camera_models.py --splits test_min1 val   # ~2,000 small PDS labels
python scripts/make_costmaps.py                                # ground truth → reports/m2/costmaps/
python scripts/make_costmaps.py --run runs/<run>               # a trained model's predictions instead
```

![Cost map demo](reports/m2/costmaps/NLB_556756244EDR_F0651642NCAM00285M1.png)

### How good is flat ground? Checked against MSL stereo range

`scripts/check_stereo_range.py` downloads the PDS NAVCAM range maps (`RNG_F`: stereo distance from the camera, on the
EDR's own pixel grid) for 60 seeded test/val images. It then compares them with the flat-ground range of the same
pixels, all pixels pooled (rover body excluded):

| true range | pixels | rover plane: median / p90 rel. error | rover plane: ray misses the plane | level plane: median / p90 |
|---|---|---|---|---|
| 0-5 m | 18,487,779 | 2.8% / 10% | 0.0% | 17.4% / 34% |
| 5-10 m | 6,576,196 | 12.1% / 40% | 0.0% | 26.8% / 91% |
| 10-20 m | 3,699,638 | 30.6% / 188% | 6.5% | 40.7% / 199% |
| 20-30 m | 1,388,273 | 45.0% / 135% | 18.6% | 60.8% / 169% |

- The products' range origin matches our camera centre to 0.5 mm on every
  image. Camera model, frames and quaternion handling are right; the error above comes from the terrain not being flat.
- **Flat ground is good up to ~5 m, rough at 5–10 m and unreliable beyond 10 m.** The rover plane beats the level
  plane at every range (presumably because the nearby ground is tilted like the rover standing on it), so `rover`
  is the default.
- The AI4Mars ">30 m" mask follows stereo range. 87.5% of pixels with
  stereo range > 30 m are masked, against 0.7% of those within 30 m.
  71% of masked pixels have no stereo range at all (sky, far terrain,
  stereo gaps).
- That is why `scripts/validate_projection.py`, which measures where the mask edge lands on flat ground
  (`reports/m2/projection_check.png`), shows such a wide spread. The median is 27.9 m on the rover plane, but the
  10th–90th percentile range is 12–122 m.

![Flat-ground error vs stereo range](reports/m2/stereo_check.png)

### M2 limitations / open points for M3

- **Far cells are approximate.** Planning far ahead on a single flat-ground image is optimistic. Options for v2: use
  MSL's stereo products from the same PDS archive (range maps existed for all 60 sampled images, and an `XYZ_F`
  product was present for the one image checked), or limit `max_range_m` to ~10 m.
- **Near-field gap.** In the four demo frames the nearest labelled ground is 2.1–2.9 m from the rover origin: the
  closest ground lies below the camera's view or behind the rover body. The 1.5 m start disc therefore does not reach it, and with unknown =
  obstacle A* cannot leave the start. M3 has to bridge this, for example with a larger assumed-free radius or by
  combining several images.
- One image at a time; no mosaicking of several NAVCAM frames.
- The demo shows ground-truth labels only. The costmaps from model predictions are only as good as the (not yet
  trained) segmentation model.

## Known limitations

- **No GPU results yet.** M1 code is complete and tested on CPU; the baseline numbers depend on a T4 run.
- **The official test set is not location-disjoint from training.** 298 of the 322 test images come from sites that
  also appear in our training split. The paper says the test images were sampled from locations along the traverse to
  represent the training terrain (Sec. 3, "Test Set"). Test scores therefore measure in-distribution performance; the
  **site-held-out val split** is the stricter generalisation check.
- **Big rock** is ~1% of training pixels and almost absent from `test_min3` (5 images); its IoU is high-variance.
- **Ambiguous labels**: the train labels are crowdsourced (merged with ≥3 labellers and >65% agreement). Expert labellers
  agree least on bedrock and big rock (paper Fig. 6).
- **Licensing**: the HF card says CC0-1.0 while the Zenodo record says CC-BY-4.0; I follow the stricter CC-BY-4.0 and
  cite the paper. SegFormer pretrained weights are non-commercial.
- **HF version is v0.1, MSL-only.** The v0.6 release on Zenodo (16.2 GB merged zip; adds MER and Perseverance) is not used yet.
- Integrated-GPU laptops (AMD Radeon) aren't used for acceleration; local runs are CPU smoke tests only.

## Designed for M3–M4

- `marsseg.constants` defines class IDs, names and colours once, for the cost map and visualisation to reuse.
- `marsseg.inference.predict(model, image, size)` returns the class map and per-class probabilities at the input
  resolution. `marsseg.costs.costmap_from_probs` turns them into costs.
- `marsseg.projection.GroundLookup` records which pixel each grid cell came from. M3 can therefore draw a planned path
  back onto the image: `marsseg.camera.CahvorCamera.project` maps grid points to pixels.
- `CahvorCamera.from_pinhole(K, R, C, w, h)` builds the same camera model from an ordinary calibrated pinhole camera,
  such as the ROS 2 rover camera in M4.

## Repository layout

```
configs/segformer_b0.yaml    model, data, training settings + hardware presets
configs/costmap.yaml         M2: grid, ground model, class costs, unknown policy
src/marsseg/                 constants, masking, transforms, dataset, prepare, model, metrics, engine, inference, config, runs
                             M2: pds (PDS labels), camera (CAHVOR), projection (ground grid), costs (cost grid, exports)
scripts/                     download_data, prepare_data, eda, train, evaluate, results_table
                             M2: fetch_camera_models, make_costmaps, validate_projection, check_stereo_range
tests/                       pytest: masking, transforms, dataset/split, metrics/loss, config/model, pds, camera/projection, costs
notebooks/eda.ipynb          displays reports/eda (EDA only)
colab/train_t4.ipynb         T4 training + evaluation on Google Colab
kaggle/train_t4.ipynb        T4 training + evaluation on Kaggle
reports/eda/                 EDA outputs (committed)
reports/m2/                  M2 cost-map demo and projection checks (committed)
runs/                        training runs (git-ignored)
```

Run the tests with `pytest -q` (49 tests, ~5 s, no data or network needed; the cost tests need `gridplan`, which
`requirements.txt` installs from GitHub).

## References

- R. M. Swan, D. Atha, H. A. Leopold, M. Gildner, S. Oij, C. Chiu, M. Ono. *AI4MARS: A Dataset for Terrain-Aware
  Autonomous Driving on Mars.* CVPR Workshops (AI4Space), 2021.
- AI4Mars dataset, NASA JPL. Zenodo record 15995036 (v0.6, CC-BY-4.0); HF mirror `hassanjbara/AI4MARS` (v0.1 MSL).
- MSL NAVCAM EDR and RDR archives (`MSLNAV_0XXX`, `msl_navcam_processed`) on the PDS Imaging Node, with their
  `MSL_COORDINATE_FRAMES.PDF` and `GEOMETRIC_CM.TXT` documents (frames, CAHVOR conventions).
- E. Xie et al. *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.* NeurIPS 2021.
