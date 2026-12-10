from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

gridplan = pytest.importorskip("gridplan")
from gridplan.ros import grid_from_msg

from marsseg.costs import CostConfig, costmap_from_labels, costmap_from_probs, load_costmap_config
from marsseg.projection import GridSpec

SOIL, BEDROCK, SAND, ROCK, UNK = 0, 1, 2, 3, 255
SPEC = GridSpec(resolution=1.0, x_min=0, x_max=10, y_min=-5, y_max=5)  # 10 x 10 cells, 1 m
NO_START = CostConfig(start_free_radius_m=0.0)


def test_labels_map_to_configured_costs():
    lab = np.array([[SOIL, BEDROCK, SAND, ROCK, UNK]])
    spec = GridSpec(resolution=1.0, x_min=5, x_max=10, y_min=0, y_max=1)
    cm = costmap_from_labels(lab, spec, NO_START)
    assert np.allclose(cm.cost[0, :3], [0.1, 0.3, 0.8]) and np.isnan(cm.cost[0, 3:]).all()
    assert cm.lethal.tolist() == [[False, False, False, True, False]]
    assert cm.unknown.tolist() == [[False, False, False, False, True]]
    assert cm.blocked().tolist() == [[False, False, False, True, True]]
    cm2 = costmap_from_labels(lab, spec, CostConfig(start_free_radius_m=0.0, unknown="max_cost"))
    assert cm2.blocked().tolist() == [[False, False, False, True, False]] and cm2.cost[0, 4] == 1.0


def test_start_disc_is_traversable_only_where_unknown():
    lab = np.full(SPEC.shape, UNK, np.uint8)
    lab[5, 1] = SAND  # cell centre (1.5, 0.5): inside the disc but labelled, keeps its label cost
    cm = costmap_from_labels(lab, SPEC, CostConfig(start_free_radius_m=2.0, assumed_free_cost=0.3))
    x, y = SPEC.cell_centres()
    disc = np.hypot(x, y) <= 2.0
    assert disc.sum() > 1 and not cm.unknown[disc].any() and cm.unknown[~disc].all()
    assert cm.cost[5, 1] == pytest.approx(0.8) and cm.cost[5, 0] == pytest.approx(0.3)


def test_probabilities_give_expected_cost_and_threshold_big_rock():
    p = np.zeros((4, 1, 3))
    p[:, 0, 0] = [0.5, 0.5, 0, 0]          # cost 0.2
    p[:, 0, 1] = [0, 0, 0.6, 0.4]          # below threshold: cost of the traversable part = 0.8
    p[:, 0, 2] = [0.2, 0.2, 0, 0.6]        # lethal
    spec = GridSpec(resolution=1.0, x_min=5, x_max=8, y_min=0, y_max=1)
    cm = costmap_from_probs(p, spec, NO_START)
    assert cm.cost[0, 0] == pytest.approx(0.2) and cm.cost[0, 1] == pytest.approx(0.8)
    assert cm.lethal.tolist() == [[False, False, True]]
    p[:, 0, 1] = np.nan
    assert costmap_from_probs(p, spec, NO_START).unknown[0, 1]


def test_invalid_configs_are_rejected():
    with pytest.raises(ValueError):
        CostConfig(class_costs={"soil": 0.1, "bedrock": 0.3})  # sand has no cost
    with pytest.raises(ValueError):
        CostConfig(class_costs={"soil": 0.1, "bedrock": 0.3, "sand": 1.5})
    with pytest.raises(ValueError):
        CostConfig(unknown="free")
    with pytest.raises(ValueError):
        costmap_from_labels(np.array([[7]]), GridSpec(1, 0, 1, 0, 1), NO_START)


def test_astar_goes_around_big_rock_and_prefers_soil_over_sand():
    """Soil everywhere, a wall of big rock with one gap, and a sand patch on the direct line."""
    lab = np.full(SPEC.shape, SOIL, np.uint8)
    lab[:, 5] = ROCK; lab[4, 5] = SOIL          # wall at x = 5..6 m with a gap on the straight line
    lab[3:6, 1:4] = SAND                        # sand right in front of the start
    cm = costmap_from_labels(lab, SPEC, NO_START)
    grid = cm.to_gridplan()
    assert grid.cost_weight == 4.0 and grid.resolution == 1.0 and grid.origin == (0, -5)
    res = gridplan.astar(grid, (4, 0), (4, 9))
    assert res.success
    assert (4, 5) in res.path                                 # through the gap
    assert not any(lab[c] == ROCK for c in res.path)
    assert not any(lab[c] == SAND for c in res.path)          # sand costs 1 + 4*0.8; soil detour is cheaper
    straight = costmap_from_labels(lab, SPEC, NO_START).to_gridplan(cost_weight=0.0)
    assert any(lab[c] == SAND for c in gridplan.astar(straight, (4, 0), (4, 9)).path)  # weight 0: plain distance
    lab[4, 5] = ROCK
    assert not gridplan.astar(costmap_from_labels(lab, SPEC, NO_START).to_gridplan(), (4, 0), (4, 9)).success


def test_ros_export_round_trips_through_gridplan():
    lab = np.full(SPEC.shape, SOIL, np.uint8)
    lab[0, :] = SAND; lab[1, :] = ROCK; lab[2, :] = UNK
    cm = costmap_from_labels(lab, SPEC, NO_START)
    data = cm.to_ros_costmap()
    assert data.dtype == np.int8 and set(np.unique(data)) == {-1, 10, 78, 100}
    info = SimpleNamespace(width=SPEC.shape[1], height=SPEC.shape[0], resolution=SPEC.resolution,
                           origin=SimpleNamespace(position=SimpleNamespace(x=SPEC.x_min, y=SPEC.y_min),
                                                  orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)))
    g = grid_from_msg(SimpleNamespace(info=info, data=data.ravel().tolist()), occupied_threshold=100)
    assert np.array_equal(g.occupied, cm.blocked()) and g.origin == (0, -5)
    g_default = grid_from_msg(SimpleNamespace(info=info, data=data.ravel().tolist()))
    assert g_default.occupied[0].all()  # default threshold 50 would block sand: hence the docstring note


def test_repo_config_loads():
    cfg = load_costmap_config(Path(__file__).parents[1] / "configs" / "costmap.yaml")
    assert cfg["costs"].class_costs == {"soil": 0.1, "bedrock": 0.3, "sand": 0.8}
    assert cfg["costs"].lethal_classes == ("big_rock",) and cfg["costs"].unknown == "obstacle"
    assert cfg["grid"].shape == (600, 600) and cfg["ground"] in ("rover", "level")
