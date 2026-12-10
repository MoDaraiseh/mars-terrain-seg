# Training on a free T4: Colab and Kaggle

Both notebooks run the whole job: get the code → install → data → train → evaluate → results table. They clone this
repository from GitHub by default. For a private or local-only copy, make a bundle with
`git bundle create mars-terrain-seg.bundle --all` and point the notebook at it (see below).

## Colab: [`colab/train_t4.ipynb`](../colab/train_t4.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MoDaraiseh/mars-terrain-seg/blob/main/colab/train_t4.ipynb)

1. Open the notebook in Colab and choose *Runtime → Change runtime type → T4 GPU*.
2. Optional: run once with `QUICK_CHECK = True`: 1 epoch on 256 images, written to a separate folder that never
   reaches the results table.
3. *Runtime → Run all.*

How it behaves:
- **Code and dependencies.** It keeps **Colab's preinstalled torch**, which is built for Colab's GPU driver, and
  installs every other pinned requirement. The torch version actually used is saved in each run's `env.json`.
- **Data.** The raw parquet files are cached on Drive (`MyDrive/marsseg/raw_cache`, ~6.5 GB) so later sessions skip
  the Hugging Face download. Set `CACHE_RAW_ON_DRIVE = False` if Drive is short on space.
- **Runs** are written to `MyDrive/marsseg/runs/`. If the session disconnects, run the notebook again:
  `RESUME = "auto"` continues the newest unfinished run. `STOP_AFTER_EPOCH` stops cleanly to fit a time limit.
- **Bundle instead of GitHub:** upload `mars-terrain-seg.bundle` to `MyDrive/` and set
  `REPO_SOURCE = "/content/drive/MyDrive/mars-terrain-seg.bundle"`.

## Kaggle: [`kaggle/train_t4.ipynb`](../kaggle/train_t4.ipynb)

1. Import the notebook into Kaggle. In its settings choose *Accelerator → GPU T4 x2* (training uses one GPU) and
   *Internet → On*; Kaggle may ask for phone verification first.
2. Run interactively with `QUICK_CHECK = True`, then set it to `False` and use *Save Version → Save & Run All* for the
   real run, which runs in the background.

How it differs from the Colab notebook:
- **Storage:** there is no Drive. Code and data (~12 GB) go to `/tmp/marsseg`, which is not saved. Only run folders
  (~60 MB each) go to `/kaggle/working`, which is saved as the version's output. The notebook checks free space and
  internet access up front.
- **Code:** a `mars-terrain-seg.bundle` attached as a Kaggle Dataset is used if present, otherwise GitHub.
- **Data without downloading:** if you attach a Dataset containing the 16 parquet files, it is used instead of the
  Hugging Face download.
- **Resuming:** if a version ends before the last epoch (time limit or `STOP_AFTER_EPOCH`), add that version's output
  as an input and run again. Unfinished runs under `/kaggle/input` are copied back, re-pointed at the new session's
  data, and resumed.

## What has been tested

Both notebooks were executed outside Colab/Kaggle, in a Colab-like environment (Python 3.13, torch 2.14.1 on CPU,
`cpu_smoke` preset; Kaggle with simulated `/kaggle/input` and `/kaggle/working`). Covered: quick check; a stop and
automatic resume (on Kaggle: in a fresh session from the attached output, with losses identical to an uninterrupted
run); evaluation; and the results table. Losses there differ slightly from the pinned Python 3.11 / torch 2.15.0
environment (epoch 0: 1.2427 vs 1.2303; same code and data, so the versions are the cause); within one environment
they are exactly repeatable. **Neither has run on a real T4 yet**, so GPU memory use and time per epoch
at 512 px / batch 16 are unmeasured; the first epoch's `seconds` field in `metrics.jsonl` will tell.
