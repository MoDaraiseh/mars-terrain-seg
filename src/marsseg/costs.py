"""Terrain classes on a ground grid -> traversability costs, as gridplan / ROS costmaps.

Per cell: a cost in [0, 1] (NaN = unknown) and a lethal flag (obstacle). Inputs are ground grids made
by :mod:`marsseg.projection` from either hard labels (ground truth or argmax predictions; 255 = unknown)
or per-class probabilities (NaN = unknown).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .constants import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES
from .projection import GridSpec

ROS_UNKNOWN, ROS_LETHAL, ROS_MAX_TRAVERSABLE = -1, 100, 98  # Nav2: 99 inscribed, 100 lethal


@dataclass(frozen=True)
class CostConfig:
    class_costs: dict = field(default_factory=lambda: {"soil": 0.1, "bedrock": 0.3, "sand": 0.8})
    lethal_classes: tuple = ("big_rock",)
    big_rock_prob_threshold: float = 0.5
    unknown: str = "obstacle"
    start_free_radius_m: float = 1.5
    assumed_free_cost: float = 0.3
    cost_weight: float = 4.0

    def __post_init__(self):
        names = set(CLASS_NAMES)
        lethal = set(self.lethal_classes)
        if not lethal <= names or not set(self.class_costs) <= names:
            raise ValueError(f"unknown class name; valid: {CLASS_NAMES}")
        missing = names - lethal - set(self.class_costs)
        if missing:
            raise ValueError(f"classes with neither a cost nor lethal: {sorted(missing)}")
        if lethal & set(self.class_costs):
            raise ValueError("a class cannot be both lethal and have a cost")
        for v in [*self.class_costs.values(), self.assumed_free_cost]:
            if not 0.0 <= v <= 1.0:
                raise ValueError("costs must lie in [0, 1]")
        if self.unknown not in ("obstacle", "max_cost"):
            raise ValueError("unknown must be 'obstacle' or 'max_cost'")

    def cost_table(self) -> np.ndarray:
        """Cost per class index (NaN for lethal classes)."""
        return np.array([self.class_costs.get(n, np.nan) for n in CLASS_NAMES], float)

    def lethal_mask(self) -> np.ndarray:
        return np.array([n in self.lethal_classes for n in CLASS_NAMES])


def load_costmap_config(path) -> dict:
    """The whole costmap YAML, with `costs` turned into a CostConfig and `grid` into a GridSpec."""
    raw = yaml.safe_load(Path(path).read_text())
    c = dict(raw["costs"])
    c["lethal_classes"] = tuple(c.get("lethal_classes", ()))
    return {**raw, "costs": CostConfig(**c), "grid": GridSpec(**raw["grid"])}


@dataclass(frozen=True)
class TerrainCostmap:
    spec: GridSpec
    cost: np.ndarray      # float in [0, 1]; NaN where unknown or lethal
    lethal: np.ndarray    # bool
    unknown: np.ndarray   # bool (never overlaps lethal)
    config: CostConfig

    def blocked(self) -> np.ndarray:
        return self.lethal | (self.unknown if self.config.unknown == "obstacle" else False)

    def filled_cost(self) -> np.ndarray:
        """Costs with no NaN: unknown and lethal cells get 1.0 (the most expensive)."""
        return np.where(np.isnan(self.cost), 1.0, self.cost)

    def to_gridplan(self, cost_weight: float | None = None):
        import gridplan
        w = self.config.cost_weight if cost_weight is None else cost_weight
        g = gridplan.OccupancyGrid(self.blocked(), resolution=self.spec.resolution, origin=self.spec.origin)
        return g.with_costs(self.filled_cost(), w)

    def to_ros_costmap(self) -> np.ndarray:
        """int8 (rows=y, cols=x) in nav_msgs/OccupancyGrid layout: -1 unknown, 100 lethal, 0..98 cost.
        Unknown cells stay -1 whatever the policy (the consumer decides). Note: gridplan.ros.grid_from_msg
        treats values >= 50 as obstacles by default; pass occupied_threshold=100 to keep graded costs."""
        out = np.rint(self.filled_cost() * ROS_MAX_TRAVERSABLE).astype(np.int8)
        out[self.lethal] = ROS_LETHAL
        out[self.unknown] = ROS_UNKNOWN
        return out


def _finish(spec: GridSpec, cost, lethal, unknown, cfg: CostConfig) -> TerrainCostmap:
    if cfg.start_free_radius_m > 0:
        x, y = spec.cell_centres()
        near = (np.hypot(x, y) <= cfg.start_free_radius_m) & unknown
        cost = np.where(near, cfg.assumed_free_cost, cost)
        unknown = unknown & ~near
    if cfg.unknown == "max_cost":
        cost = np.where(unknown, 1.0, cost)
    cost = np.where(lethal | (unknown & (cfg.unknown == "obstacle")), np.nan, cost)
    return TerrainCostmap(spec, cost, lethal, unknown, cfg)


def costmap_from_labels(labels: np.ndarray, spec: GridSpec, cfg: CostConfig) -> TerrainCostmap:
    """labels: (rows, cols) class indices, IGNORE_INDEX (255) = unknown."""
    labels = np.asarray(labels)
    valid = labels < NUM_CLASSES
    if not np.all(valid | (labels == IGNORE_INDEX)):
        raise ValueError("labels must be class indices or 255")
    idx = np.where(valid, labels, 0)
    lethal = valid & cfg.lethal_mask()[idx]
    cost = np.where(valid & ~lethal, cfg.cost_table()[idx], np.nan)
    return _finish(spec, cost, lethal, ~valid, cfg)


def costmap_from_probs(probs: np.ndarray, spec: GridSpec, cfg: CostConfig) -> TerrainCostmap:
    """probs: (NUM_CLASSES, rows, cols) softmax probabilities, NaN = unknown.
    A cell is lethal when the summed probability of the lethal classes reaches big_rock_prob_threshold;
    otherwise its cost is the probability-weighted mean cost of the traversable classes."""
    probs = np.asarray(probs, float)
    unknown = np.isnan(probs).any(axis=0)
    p = np.nan_to_num(probs)
    lm = cfg.lethal_mask()
    lethal = ~unknown & (p[lm].sum(axis=0) >= cfg.big_rock_prob_threshold)
    table = np.nan_to_num(cfg.cost_table())[~lm]
    pt = p[~lm]
    mass = pt.sum(axis=0)
    cost = np.where(mass > 0, np.tensordot(table, pt, axes=1) / np.where(mass > 0, mass, 1), 1.0)
    cost = np.where(unknown | lethal, np.nan, cost)
    return _finish(spec, cost, lethal, unknown, cfg)
