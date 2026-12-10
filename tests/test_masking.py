import numpy as np
import pytest

from marsseg.constants import IGNORE_INDEX
from marsseg.masking import build_target


def lab():
    # 2x4 label covering every class plus an unlabelled pixel and an unexpected value.
    return np.array([[0, 1, 2, 3], [255, 0, 7, 1]], dtype=np.uint8)


def test_unlabelled_and_out_of_range_values_are_ignored():
    t = build_target(lab())
    assert t.tolist() == [[0, 1, 2, 3], [255, 0, 255, 1]]


def test_rover_pixels_are_ignored():
    rover = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.uint8)
    t = build_target(lab(), rover_mask=rover)
    assert t[0, 0] == IGNORE_INDEX and t[1, 1] == IGNORE_INDEX
    assert t[0, 1] == 1 and t[0, 3] == 3


def test_beyond_30m_pixels_are_ignored():
    rng = np.array([[0, 0, 1, 1], [0, 0, 0, 0]], dtype=np.uint8)
    t = build_target(lab(), range_mask=rng)
    assert t[0].tolist() == [0, 1, IGNORE_INDEX, IGNORE_INDEX]


def test_masks_combine_with_or():
    rover = np.array([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    rng = np.array([[0, 0, 0, 1], [0, 0, 0, 0]], dtype=np.uint8)
    t = build_target(lab(), rover, rng)
    assert t.tolist() == [[255, 1, 2, 255], [255, 0, 255, 1]]


def test_nonzero_mask_values_count_as_masked():
    # Some mask PNGs could be saved as 0/255 instead of 0/1; both must mask.
    rover = np.array([[255, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    assert build_target(lab(), rover_mask=rover)[0, 0] == IGNORE_INDEX


def test_none_masks_and_no_mutation():
    l = lab()
    before = l.copy()
    rover = np.zeros_like(l)
    t = build_target(l, None, rover)
    assert np.array_equal(l, before)
    assert t.dtype == np.uint8 and t is not l


def test_rgb_label_with_equal_channels_is_accepted():
    l3 = np.repeat(lab()[..., None], 3, axis=2)
    assert np.array_equal(build_target(l3), build_target(lab()))


def test_rgb_label_with_different_channels_is_rejected():
    l3 = np.repeat(lab()[..., None], 3, axis=2)
    l3[0, 0, 1] = 2
    with pytest.raises(ValueError):
        build_target(l3)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        build_target(lab(), rover_mask=np.zeros((3, 3), np.uint8))
