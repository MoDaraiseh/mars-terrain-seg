"""JPL CAHV/CAHVOR camera models (as in MSL PDS labels) and the pinhole -> CAHV conversion for other cameras.

Image coordinates follow the CAHV convention: (0, 0) is the centre of the upper-left pixel,
x (column) to the right, y (row) down, so pixel (x, y) is numpy element [round(y), round(x)].
Projection (Yakimovsky & Cunningham; radial distortion after Gennery 2001, as in JPL's cmod library):
    CAHV:   x = (P-C)·H / (P-C)·A,   y = (P-C)·V / (P-C)·A
    CAHVOR: first move P radially about the optical axis O:  zeta = (P-C)·O,  lambda = (P-C) - zeta*O,
            tau = |lambda|^2 / zeta^2,  mu = r0 + r1*tau + r2*tau^2,  P' = P + mu*lambda,  then CAHV(P').
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-9


@dataclass(frozen=True)
class CahvorCamera:
    C: np.ndarray
    A: np.ndarray
    H: np.ndarray
    V: np.ndarray
    O: np.ndarray | None = None
    R: np.ndarray | None = None
    width: int = 1024
    height: int = 1024

    def __post_init__(self) -> None:
        for k in ("C", "A", "H", "V", "O", "R"):
            v = getattr(self, k)
            if v is not None:
                object.__setattr__(self, k, np.asarray(v, dtype=float).reshape(3))

    # ---- constructors -----------------------------------------------------------------------
    @classmethod
    def from_geometry(cls, g) -> CahvorCamera:
        """From a marsseg.pds.NavcamGeometry (CAHV or CAHVOR only)."""
        if g.model_type not in ("CAHV", "CAHVOR"):
            raise ValueError(f"unsupported camera model type {g.model_type!r}")
        return cls(g.C, g.A, g.H, g.V, g.O, g.R, width=g.line_samples, height=g.lines)

    @classmethod
    def from_pinhole(cls, K, R_cam_from_world, center, width: int, height: int) -> CahvorCamera:
        """Pinhole camera -> CAHV. K: 3x3 intrinsics (pixel convention above); R: world->camera rotation
        with camera axes x right, y down, z forward; center: camera centre in world coordinates."""
        K = np.asarray(K, float)
        R = np.asarray(R_cam_from_world, float)
        xa, ya, za = R  # camera axes expressed in the world frame
        H = K[0, 0] * xa + K[0, 1] * ya + K[0, 2] * za
        V = K[1, 1] * ya + K[1, 2] * za
        return cls(np.asarray(center, float), za, H, V, width=width, height=height)

    # ---- geometry ---------------------------------------------------------------------------
    @property
    def has_distortion(self) -> bool:
        return self.O is not None and self.R is not None and bool(np.any(self.R != 0))

    def project(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) -> (pixels (N, 2) as (x, y), in_front (N,) bool). Pixels of points behind
        the camera are NaN."""
        P = np.asarray(P, float).reshape(-1, 3)
        d = P - self.C
        if self.has_distortion:
            zeta = d @ self.O
            lam = d - zeta[:, None] * self.O
            with np.errstate(divide="ignore", invalid="ignore"):
                tau = np.einsum("ij,ij->i", lam, lam) / zeta**2
            mu = self.R[0] + self.R[1] * tau + self.R[2] * tau**2
            d = d + mu[:, None] * lam
            front = zeta > _EPS
        else:
            front = np.ones(len(P), bool)
        w = d @ self.A
        front &= w > _EPS
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = np.stack([d @ self.H, d @ self.V], axis=1) / w[:, None]
        xy[~front] = np.nan
        return xy, front

    def rays(self, xy: np.ndarray, iterations: int = 8) -> np.ndarray:
        """Pixels (N, 2) -> unit ray directions (N, 3) from C. Exact for CAHV; for CAHVOR the radial
        distortion is inverted by fixed-point iteration on the forward model."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        target, guess = xy, xy.copy()
        for _ in range(iterations if self.has_distortion else 1):
            d = self._cahv_rays(guess)
            if not self.has_distortion:
                return d
            got, _ = self.project(self.C + d)
            guess = guess + (target - got)
        return self._cahv_rays(guess)

    def _cahv_rays(self, xy: np.ndarray) -> np.ndarray:
        x, y = xy[:, :1], xy[:, 1:]
        d = np.cross(self.V - y * self.A, self.H - x * self.A)
        d *= np.sign(d @ self.A)[:, None]
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def ground_homography(self) -> np.ndarray:
        """3x3 H mapping plane points (X, Y, 1) on z = 0 of the model frame to image (x*w, y*w, w).
        Linear CAHV part only (ignores radial distortion); useful for pinhole cameras and for OpenCV."""
        rows = [self.H, self.V, self.A]
        return np.array([[r[0], r[1], -r @ self.C] for r in rows])


def quaternion_to_matrix(q) -> np.ndarray:
    """Scalar-first unit quaternion (s, x, y, z) -> 3x3 rotation matrix (active rotation)."""
    s, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - s * z), 2 * (x * z + s * y)],
            [2 * (x * y + s * z), 1 - 2 * (x * x + z * z), 2 * (y * z - s * x)],
            [2 * (x * z - s * y), 2 * (y * z + s * x), 1 - 2 * (x * x + y * y)],
        ]
    )
