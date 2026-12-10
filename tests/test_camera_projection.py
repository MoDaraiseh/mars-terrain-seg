from pathlib import Path

import numpy as np
import pytest

from marsseg.camera import CahvorCamera, quaternion_to_matrix
from marsseg.pds import geometry_from_label
from marsseg.projection import UNKNOWN, GridSpec, build_lookup, ground_axes, pixel_to_ground

LABEL = (Path(__file__).parent / "data" / "pds_label_excerpt.LBL").read_text()


def real_camera():
    g = geometry_from_label(LABEL)
    return g, CahvorCamera.from_geometry(g)


def look_at_camera(height=1.9, pitch_deg=30.0, f=800.0, size=(640, 480)):
    """Pinhole camera at (0, 0, -height) in a z-down rover frame, looking forward and down by pitch."""
    p = np.radians(pitch_deg)
    z_cam = np.array([np.cos(p), 0.0, np.sin(p)])           # forward and down
    x_cam = np.array([0.0, 1.0, 0.0])                        # image right = starboard
    y_cam = np.cross(z_cam, x_cam)                           # image down
    R = np.stack([x_cam, y_cam, z_cam])
    K = np.array([[f, 0, size[0] / 2 - 0.5], [0, f, size[1] / 2 - 0.5], [0, 0, 1]])
    return K, R, np.array([0.0, 0.0, -height]), CahvorCamera.from_pinhole(K, R, [0, 0, -height], *size)


def test_pinhole_conversion_matches_pinhole_projection():
    K, R, C, cam = look_at_camera()
    P = np.random.default_rng(0).uniform([2, -5, -1], [20, 5, 0.5], (200, 3))
    pc = (R @ (P - C).T).T
    expect = (K @ pc.T).T; expect = expect[:, :2] / expect[:, 2:]
    got, front = cam.project(P)
    assert front.all() and np.allclose(got, expect, atol=1e-9)


def test_cahvor_with_zero_radial_terms_equals_cahv():
    g, cam = real_camera()
    plain = CahvorCamera(cam.C, cam.A, cam.H, cam.V, cam.O, np.zeros(3))
    P = np.random.default_rng(1).uniform([3, -5, -1], [25, 5, 1], (100, 3)) + cam.C
    a, _ = plain.project(P)
    b, _ = CahvorCamera(cam.C, cam.A, cam.H, cam.V).project(P)
    assert np.isfinite(a).any() and np.allclose(a, b, equal_nan=True)


def test_rays_invert_projection_with_distortion():
    _, cam = real_camera()
    xy = np.random.default_rng(2).uniform(0, 1023, (300, 2))
    back, front = cam.project(cam.C + 7.0 * cam.rays(xy))
    assert front.all() and np.abs(back - xy).max() < 1e-6


def test_real_label_pointing_and_quaternion_convention():
    """The image-centre ray must reproduce the label's own derived pointing, in the rover frame and,
    after rotating by the attitude quaternion (RNAV -> SITE), in the site frame."""
    g, cam = real_camera()
    d = cam.rays(np.array([[511.5, 511.5]]))[0]
    elev = lambda v: np.degrees(np.arcsin(-v[2]))  # z is down in both frames
    assert elev(d) == pytest.approx(g.rover_instrument_elevation_deg, abs=0.01)
    assert elev(quaternion_to_matrix(g.rover_quaternion) @ d) == pytest.approx(g.site_instrument_elevation_deg, abs=0.01)


def test_ground_homography_matches_projection_without_distortion():
    K, R, C, cam = look_at_camera()
    Hm = cam.ground_homography()
    XY = np.random.default_rng(3).uniform([2, -4], [15, 4], (50, 2))
    h = (Hm @ np.c_[XY, np.ones(50)].T).T; h = h[:, :2] / h[:, 2:]
    p, _ = cam.project(np.c_[XY, np.zeros(50)])
    assert np.allclose(h, p)


def test_pixel_to_ground_round_trip_and_known_distance():
    K, R, C, cam = look_at_camera(height=2.0, pitch_deg=45.0)
    # the image-centre ray of a camera 2 m up, pitched 45 deg down, hits the ground 2 m ahead
    P, hit = pixel_to_ground(cam, np.array([[319.5, 239.5]]))
    assert hit[0] and P[0, 0] == pytest.approx(2.0) and P[0, 1] == pytest.approx(0.0, abs=1e-9)
    assert P[0, 2] == pytest.approx(0.0, abs=1e-9)
    # a pixel above the horizon (camera pitched only 5 deg down, top image row) never hits the ground
    K2, R2, C2, cam2 = look_at_camera(height=2.0, pitch_deg=5.0)
    _, hit2 = pixel_to_ground(cam2, np.array([[319.5, 0.0]]))
    assert not hit2[0]


def test_grid_layout_follows_gridplan_convention():
    s = GridSpec(resolution=0.5, x_min=0, x_max=10, y_min=-5, y_max=5)
    assert s.shape == (20, 20) and s.origin == (0, -5)
    x, y = s.cell_centres()
    assert x[0, 0] == 0.25 and y[0, 0] == -4.75 and x[0, 1] == 0.75 and y[1, 0] == -4.25
    assert s.cell_of(0.3, -4.9) == (0, 0)


def test_lookup_puts_left_on_the_left_and_respects_range():
    """A label image whose left half is class 1 and right half class 2: cells with y > 0 (left of the rover)
    must sample class 1."""
    K, R, C, cam = look_at_camera(height=2.0, pitch_deg=30.0, size=(640, 480))
    img = np.full((480, 640), 2, np.uint8); img[:, :320] = 1
    s = GridSpec(resolution=0.25, x_min=0, x_max=20, y_min=-6, y_max=6)
    lk = build_lookup(cam, s, max_range_m=12.0)
    g = lk.sample(img)
    x, y = s.cell_centres()
    known = g != UNKNOWN
    assert known.any()
    assert np.all(g[known & (y > 0.5)] == 1) and np.all(g[known & (y < -0.5)] == 2)
    assert np.all(lk.range_m[known] <= 12.0) and not known[x < 1.0].any()  # too close to see: below the view
    probs = np.stack([img == 1, img == 2]).astype(np.float32)
    gp = lk.sample(probs, fill=np.nan)
    assert gp.shape == (2, *s.shape) and np.isnan(gp[:, ~known]).all()


def test_level_ground_equals_rover_ground_when_rover_is_level():
    assert np.allclose(ground_axes("level", (1, 0, 0, 0)), ground_axes("rover"))
    yawed = (np.cos(0.3), 0, 0, np.sin(0.3))  # pure heading change keeps the plane identical
    assert np.allclose(ground_axes("level", yawed), ground_axes("rover"))
