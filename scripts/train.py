"""Train a segmentation model. Every run writes config.yaml, env.json, metrics.jsonl and checkpoints to runs/<id>/.

python scripts/train.py --config configs/segformer_b0.yaml                 # preset picked from device
python scripts/train.py --config configs/segformer_b0.yaml --preset t4 --set train.epochs=30
python scripts/train.py --resume runs/<id>                                 # continue after a Colab disconnect
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from marsseg.config import load_config, resolve_device
from marsseg.dataset import AI4MarsDataset
from marsseg.engine import collate_eval, composition_weights, evaluate, poly_lr_lambda, train_one_epoch
from marsseg.model import build_model
from marsseg.runs import append_jsonl, make_run_dir, seed_everything
from marsseg.transforms import EvalTransform, TrainTransform


def class_pixel_counts(root: Path) -> list[int]:
    f = root / "index" / "train_class_pixels.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run scripts/eda.py first (it writes training class counts)")
    d = json.loads(f.read_text())
    return [d["counts"][k] for k in d["classes"]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path)
    p.add_argument("--preset", default=None, help="hardware preset name (default: from config / device)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="dotted config overrides")
    p.add_argument("--resume", type=Path, default=None, help="run directory to resume (uses its saved config)")
    p.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help="exit cleanly after this epoch index (e.g. to fit a time-limited Colab session); resume later",
    )
    args = p.parse_args()

    if args.resume:
        cfg = yaml.safe_load((args.resume / "config.yaml").read_text())
        cfg["device"] = resolve_device("auto")  # the machine may differ from the one that started the run
        cfg["train"]["amp"] = cfg["train"]["amp"] and cfg["device"] == "cuda"
        run = args.resume
    else:
        if args.config is None:
            p.error("--config is required unless --resume is given")
        cfg = load_config(args.config, preset=args.preset, overrides=args.set)
        run = make_run_dir(cfg["output_dir"], f"{cfg['name']}_{cfg['hardware']}", cfg)
    print(f"run dir: {run}\nhardware preset: {cfg['hardware']}  device: {cfg['device']}")

    seed_everything(cfg["seed"])
    d, t, dev = cfg["data"], cfg["train"], cfg["device"]
    root = Path(d["root"])
    train_tf = TrainTransform(
        size=d["image_size"],
        zoom_min=d["zoom_min"],
        zoom_max=d["zoom_max"],
        hflip_p=d["hflip_p"],
        brightness=d["brightness"],
        contrast=d["contrast"],
    )
    train_ds = AI4MarsDataset(root, d["train_split"], train_tf, seed=cfg["seed"], max_samples=d["max_train_samples"])
    val_ds = AI4MarsDataset(
        root, d["val_split"], EvalTransform(d["image_size"]), seed=cfg["seed"], max_samples=d["max_val_samples"]
    )
    g = torch.Generator().manual_seed(cfg["seed"])
    pin = dev == "cuda"
    train_dl = DataLoader(
        train_ds,
        batch_size=t["batch_size"],
        shuffle=True,
        generator=g,
        drop_last=True,
        num_workers=d["num_workers"],
        pin_memory=pin,
        persistent_workers=d["num_workers"] > 0,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=False,
        collate_fn=collate_eval,
        num_workers=d["num_workers"],
        pin_memory=pin,
    )
    if len(train_dl) == 0:
        raise ValueError("training set smaller than one batch")
    print(f"train samples: {len(train_ds)}  val samples: {len(val_ds)}  steps/epoch: {len(train_dl)}")

    model = build_model(cfg).to(dev)
    opt = torch.optim.AdamW(model.param_groups(t["lr"], t["head_lr_mult"], t["weight_decay"]))
    total_steps = t["epochs"] * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, poly_lr_lambda(total_steps, t["warmup_steps"], t["poly_power"]))
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"])
    weights = None
    if t["class_weights"] == "composition":
        weights = composition_weights(class_pixel_counts(root)).to(dev)
    elif t["class_weights"] != "none":
        raise ValueError(f"unknown class_weights '{t['class_weights']}'")

    start_epoch, best = 0, -1.0
    last = run / "last.pt"
    if args.resume and last.exists():
        # CPU first: RNG states must be CPU tensors; load_state_dict moves weights and optimizer state to dev
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["torch_rng"])
        g.set_state(ck["loader_rng"])
        start_epoch, best = ck["epoch"] + 1, ck["best_val_miou"]
        print(f"resumed at epoch {start_epoch}")

    for epoch in range(start_epoch, t["epochs"]):
        train_ds.set_epoch(epoch)
        t0 = time.time()
        rec = {"epoch": epoch, **train_one_epoch(model, train_dl, opt, sched, scaler, dev, t["amp"], weights)}
        if (epoch + 1) % cfg["eval"]["every_epochs"] == 0 or epoch + 1 == t["epochs"]:
            m = evaluate(model, val_dl, dev, t["amp"])
            rec.update(val_mIoU=m["mIoU"], val_iou=m["iou"], val_pixel_accuracy=m["pixel_accuracy"])
            if m["mIoU"] == m["mIoU"] and m["mIoU"] > best:  # not NaN and better
                best = m["mIoU"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_mIoU": best}, run / "best.pt")
        rec["seconds"] = round(time.time() - t0, 1)
        append_jsonl(run / "metrics.jsonl", rec)
        print(json.dumps({k: rec[k] for k in rec if k != "val_iou"}))
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_val_miou": best,
                "torch_rng": torch.get_rng_state(),
                "loader_rng": g.get_state(),
            },
            last,
        )
        if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch and epoch + 1 < t["epochs"]:
            print(f"stopping after epoch {epoch} as requested; continue with --resume {run}")
            return
    print(f"done. best val mIoU: {best:.4f}  checkpoints in {run}")


if __name__ == "__main__":
    main()
