import numpy as np
import torch

from marsseg.constants import IGNORE_INDEX
from marsseg.masking import build_target
from marsseg.transforms import EvalTransform, TrainTransform, resize_target

ALLOWED = {0, 1, 2, 3, IGNORE_INDEX}


def random_target(h=64, w=96, seed=0):
    r = np.random.default_rng(seed)
    label = r.choice([0, 1, 2, 3, 255], size=(h, w)).astype(np.uint8)
    rover = (r.random((h, w)) < 0.2).astype(np.uint8)
    return build_target(label, rover, None)


def test_nearest_resize_never_invents_values():
    t = random_target()
    for size in [(17, 23), (128, 200), (64, 96)]:
        assert set(np.unique(resize_target(t, size)).tolist()) <= ALLOWED


def test_fully_ignored_target_stays_ignored_after_train_transform():
    img = np.full((80, 120), 128, np.uint8)
    t = np.full((80, 120), IGNORE_INDEX, np.uint8)
    _, y = TrainTransform(size=32)(img, t, np.random.default_rng(0))
    assert torch.all(y == IGNORE_INDEX)


def test_padding_uses_ignore_index():
    img = np.full((10, 10), 50, np.uint8)
    t = np.zeros((10, 10), np.uint8)
    tf = TrainTransform(size=32, zoom_min=0.3, zoom_max=0.3, hflip_p=0.0, brightness=0, contrast=0)
    x, y = tf(img, t, np.random.default_rng(0))
    assert x.shape == (3, 32, 32) and y.shape == (32, 32)
    assert (y == IGNORE_INDEX).any() and (y == 0).any()


def test_hflip_is_applied_to_image_and_target_together():
    img = np.zeros((32, 32), np.uint8)
    img[:, :8] = 255  # bright left band
    t = np.zeros((32, 32), np.uint8)
    t[:, :8] = 3  # big rock on the same band
    tf = TrainTransform(size=32, zoom_min=1.0, zoom_max=1.0, hflip_p=1.0, brightness=0, contrast=0)
    x, y = tf(img, t, np.random.default_rng(0))
    bright = x[0] > x[0].mean()
    assert torch.equal(bright, y == 3)
    assert (y[:, -1] == 3).all() and (y[:, 0] == 0).all()


def test_same_rng_same_augmentation():
    img = np.random.default_rng(1).integers(0, 255, (64, 64), dtype=np.uint8)
    t = random_target(64, 64)
    tf = TrainTransform(size=32)
    a = tf(img, t, np.random.default_rng([0, 1, 2]))
    b = tf(img, t, np.random.default_rng([0, 1, 2]))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_eval_transform_keeps_native_target():
    img = np.zeros((64, 96), np.uint8)
    t = random_target()
    x, y = EvalTransform(size=32)(img, t)
    assert x.shape == (3, 32, 32)
    assert np.array_equal(y.numpy(), t)
