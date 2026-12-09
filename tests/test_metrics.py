import math

import torch
import torch.nn.functional as F

from marsseg.constants import IGNORE_INDEX
from marsseg.metrics import ConfusionMatrix


def test_ignored_pixels_do_not_count():
    target = torch.tensor([[0, 1, IGNORE_INDEX, IGNORE_INDEX]])
    pred_a = torch.tensor([[0, 1, 2, 3]])
    pred_b = torch.tensor([[0, 1, 0, 0]])
    a, b = ConfusionMatrix(), ConfusionMatrix()
    a.update(pred_a, target); b.update(pred_b, target)
    assert torch.equal(a.mat, b.mat) and a.mat.sum() == 2


def test_hand_computed_iou():
    # gt:   0 0 0 1 1 2 ; pred: 0 0 1 1 2 2
    gt = torch.tensor([0, 0, 0, 1, 1, 2]); pr = torch.tensor([0, 0, 1, 1, 2, 2])
    cm = ConfusionMatrix(); cm.update(pr, gt); r = cm.compute()
    assert math.isclose(r["iou"]["soil"], 2 / 3)        # tp2 / (gt3 + pr2 - 2)
    assert math.isclose(r["iou"]["bedrock"], 1 / 3)     # tp1 / (2 + 2 - 1)
    assert math.isclose(r["iou"]["sand"], 1 / 2)        # tp1 / (1 + 2 - 1)
    assert math.isnan(r["iou"]["big_rock"])              # absent everywhere -> excluded from mIoU
    assert math.isclose(r["mIoU"], (2 / 3 + 1 / 3 + 1 / 2) / 3)
    assert math.isclose(r["pixel_accuracy"], 4 / 6)
    assert math.isclose(r["recall"]["soil"], 2 / 3)


def test_class_present_but_never_predicted_scores_zero_not_nan():
    gt = torch.tensor([3, 0]); pr = torch.tensor([0, 0])
    cm = ConfusionMatrix(); cm.update(pr, gt)
    assert cm.compute()["iou"]["big_rock"] == 0.0


def test_loss_ignores_the_same_pixels():
    torch.manual_seed(0)
    target = torch.tensor([[[0, 1], [IGNORE_INDEX, 3]]])
    logits = torch.randn(1, 4, 2, 2)
    loss_a = F.cross_entropy(logits, target, ignore_index=IGNORE_INDEX)
    logits2 = logits.clone(); logits2[0, :, 1, 0] = torch.tensor([100.0, -100, -100, -100])
    loss_b = F.cross_entropy(logits2, target, ignore_index=IGNORE_INDEX)
    assert torch.allclose(loss_a, loss_b)
