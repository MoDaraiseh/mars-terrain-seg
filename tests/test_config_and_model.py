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


def test_rng_states_round_trip_through_checkpoint(tmp_path):
    from marsseg.runs import get_rng_states, set_rng_states

    torch.manual_seed(1)
    torch.save(get_rng_states(), tmp_path / "last.pt")
    expected = torch.rand(5)
    torch.rand(3)  # move the generator on, as training would
    set_rng_states(torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False))
    assert torch.equal(torch.rand(5), expected)


def test_rng_states_accepts_checkpoint_without_cuda_state():
    from marsseg.runs import set_rng_states

    torch.manual_seed(2)
    old = {"torch_rng": torch.get_rng_state()}  # last.pt written before cuda_rng was saved
    expected = torch.rand(4)
    set_rng_states(old)
    assert torch.equal(torch.rand(4), expected)
