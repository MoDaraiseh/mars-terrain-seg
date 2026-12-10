"""Project per-pixel image data (labels, probabilities, costs) onto a top-down ground grid.

Flat-ground model (v1): the ground is a plane through the rover-frame origin, which for MSL's
ROVER_NAV_FRAME lies on the nominal surface beneath the rover. Two choices of plane:
  * "rover": the rover's own base plane (z = 0 in the rover frame; tilts with the rover),
  * "level": the horizontal plane (perpendicular to gravity) through the same origin, using the
    rover attitude quaternion.
Grid frame (ROS REP-103 style, as gridplan / Nav2 expect): x forward, y LEFT, metres, origin at the
rover-frame origin. gridplan convention: row index runs along y, column along x, and ``origin`` is the
world (x, y) of the outer corner of cell (0, 0).

Each grid cell centre is projected into the image (exact CAHVOR, incl. distortion) and takes the value
of the pixel it lands on (nearest neighbour). Cells that land outside the image, behind the camera,
farther than ``max_range_m`` from the camera, or under the horizon of the model are "unknown".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .camera import CahvorCamera, quaternion_to_matrix

UNKNOWN = 255  # fill value for label grids (same as the dataset's ignore index)


@dataclass(frozen=True)
class GridSpec:
    resolution: float = 0.1     # metres per cell
    x_min: float = 0.0          # forward extent (m)
    x_max: float = 30.0
    y_min: float = -15.0        # lateral extent (m); +y is left
    y_max: float = 15.0

    @property
    def shape(self) -> tuple[int, int]:
        return (math.ceil(round((self.y_max - self.y_min) / self.resolution, 9)),
                math.ceil(round((self.x_max - self.x_min) / self.resolution, 9)))

    @property
    def origin(self) -> tuple[float, float]:
        return (self.x_min, self.y_min)

    def cell_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """(x, y) of every cell centre, each of shape `shape` (rows along y, cols along x)."""
        rows, cols = self.shape
        x = self.x_min + (np.arange(cols) + 0.5) * self.resolution
        y = self.y_min + (np.arange(rows) + 0.5) * self.resolution
        return np.meshgrid(x, y)

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        return (math.floor((y - self.y_min) / self.resolution), math.floor((x - self.x_min) / self.resolution))


# RNAV (x fwd, y starboard, z down)  <->  grid frame (x fwd, y left, z up)
_RNAV_FROM_GRID_AXES = np.diag([1.0, -1.0, -1.0])


def ground_axes(ground: str, rover_quaternion=None) -> np.ndarray:
    """3x3 matrix whose columns are the grid's x (forward), y (left), z (up) axes in the rover frame."""
    if ground == "rover":
        return _RNAV_FROM_GRID_AXES.copy()
    if ground == "level":
        if rover_quaternion is None:
            raise ValueError("ground='level' needs the rover attitude quaternion")
        R_site_from_rnav = quaternion_to_matrix(rover_quaternion)
        up = -(R_site_from_rnav.T @ np.array([0.0, 0.0, 1.0]))  # site +z is nadir
        fwd = np.array([1.0, 0.0, 0.0]) - up * up[0]             # rover forward, levelled
        fwd /= np.linalg.norm(fwd)
        left = np.cross(up, fwd)
        return np.stack([fwd, left, up], axis=1)
    raise ValueError(f"unknown ground model {ground!r} (use 'rover' or 'level')")


@dataclass(frozen=True)
class GroundLookup:
    """Where each grid cell comes from in the image: precompute once per image, apply to any layer."""
    spec: GridSpec
    rows: np.ndarray      # image row of each cell (int), -1 where unknown
    cols: np.ndarray      # image col of each cell (int), -1 where unknown
    valid: np.ndarray     # bool, shape spec.shape
    range_m: np.ndarray   # distance camera -> cell centre (m)

    def sample(self, layer: np.ndarray, fill=UNKNOWN) -> np.ndarray:
        """layer (H, W) or (C, H, W) -> grid (rows, cols) or (C, rows, cols); unknown cells get `fill`."""
        layer = np.asarray(layer)
        r, c = np.where(self.valid, self.rows, 0), np.where(self.valid, self.cols, 0)
        if layer.ndim == 2:
            out = layer[r, c]
            return np.where(self.valid, out, np.asarray(fill, dtype=out.dtype))
        out = layer[:, r, c]
        return np.where(self.valid[None], out, np.asarray(fill, dtype=out.dtype))


def build_lookup(camera: CahvorCamera, spec: GridSpec, *, ground: str = "rover", rover_quaternion=None,
                 max_range_m: float | None = 30.0) -> GroundLookup:
    axes = ground_axes(ground, rover_quaternion)
    gx, gy = spec.cell_centres()
    P = (gx.reshape(-1, 1) * axes[:, 0] + gy.reshape(-1, 1) * axes[:, 1])  # points on the plane, rover frame
    xy, front = camera.project(P)
    col = np.rint(xy[:, 0]); row = np.rint(xy[:, 1])
    inside = front & (col >= 0) & (col < camera.width) & (row >= 0) & (row < camera.height)
    rng = np.linalg.norm(P - camera.C, axis=1)
    if max_range_m is not None:
        inside &= rng <= max_range_m
    shape = spec.shape
    rows = np.where(inside, row, -1).astype(np.int64).reshape(shape)
    cols = np.where(inside, col, -1).astype(np.int64).reshape(shape)
    return GroundLookup(spec, rows, cols, inside.reshape(shape), rng.reshape(shape))


def ray_ground_range(camera: CahvorCamera, xy: np.ndarray, *, ground: str = "rover", rover_quaternion=None):
    """Distance (m) from the camera centre along each pixel's ray to the ground plane; NaN where the ray
    is parallel to or points away from the plane (at or above the model's horizon)."""
    up = ground_axes(ground, rover_quaternion)[:, 2]
    d = camera.rays(xy)  # unit vectors
    denom = d @ up
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -(camera.C @ up) / np.where(np.abs(denom) > 1e-12, denom, np.nan)
    return np.where(np.isfinite(t) & (t > 0), t, np.nan)


def pixel_to_ground(camera: CahvorCamera, xy: np.ndarray, *, ground: str = "rover", rover_quaternion=None):
    """Intersect pixel rays with the ground plane. Returns (points (N, 3) in grid frame x fwd / y left /
    z up, hit (N,) bool). Rays parallel to or pointing away from the plane do not hit."""
    axes = ground_axes(ground, rover_quaternion)
    t = ray_ground_range(camera, xy, ground=ground, rover_quaternion=rover_quaternion)
    P = camera.C + t[:, None] * camera.rays(xy)
    return P @ axes, np.isfinite(t)  # rover-frame points -> grid-frame coordinates
