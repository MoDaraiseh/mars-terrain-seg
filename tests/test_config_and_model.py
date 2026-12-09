from pathlib import Path

import numpy as np
import torch

from marsseg.config import load_config
from marsseg.inference import predict
from marsseg.model import build_model

CFG = Path(__file__).resolve().parents[1] / "configs" / "segformer_b0.yaml"


def test_auto_preset_follows_device():
    cfg = load_config(CFG, overrides=["device=cpu"])
    assert cfg["hardware"] == "cpu_smoke" and cfg["data"]["image_size"] == 128 and cfg["train"]["batch_size"] == 2
    assert cfg["train"]["amp"] is False


def test_forced_preset_and_cli_override_win():
    cfg = load_config(CFG, preset="t4", overrides=["device=cpu", "train.batch_size=12", "data.image_size=384"])
    assert cfg["hardware"] == "t4" and cfg["train"]["batch_size"] == 12 and cfg["data"]["image_size"] == 384
    assert "hardware_presets" not in cfg


def test_model_and_predict_shapes_offline():
    cfg = load_config(CFG, overrides=["device=cpu", "model.pretrained=null"])
    model = build_model(cfg)
    x = torch.randn(2, 3, 64, 64)
    assert model(x).shape == (2, 4, 16, 16)
    cls, probs = predict(model, np.zeros((50, 70), np.uint8), size=64)
    assert cls.shape == (50, 70) and probs.shape == (4, 50, 70)
    assert np.allclose(probs.sum(0), 1, atol=1e-4)
