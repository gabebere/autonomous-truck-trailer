"""Regression checks for soft clearance and articulation planning costs."""
from math import hypot

import pytest

from truck_trailer.course_benchmark import validate_samples
from truck_trailer.planning import (
    PLANNING_CASES, PlanningMap, Pose, SearchConfig, _quality_density, path_quality, plan_path
)
from truck_trailer.simulation import TruckTrailerSimulator


def test_clearance_is_whole_vehicle_envelope_and_capped():
    # Simple axis-aligned shapes with a known 2 m gap from the trailer,
    # although the tractor center is much farther from the obstacle.
    world = PlanningMap.__new__(PlanningMap)
    world.tractor = [(0, 1, 1)]
    world.trailer = (-6, 2, 1)
    world.obstacles = [(-6, 4, 1, 1)]
    pose = Pose(0, 0, 0, 0)
    assert world.clearance(pose) == pytest.approx(2.0)
    assert world.clearance(pose, 1.5) == pytest.approx(1.5)
    config = SearchConfig(clearance_weight=10, preferred_clearance=1.5)
    assert _quality_density(pose, world, config) == 0.0
    world.obstacles = [(-6, 2.5, 1, 1)]
    assert world.clearance(pose) == pytest.approx(0.5)
    assert _quality_density(pose, world, config) > 0.0


def test_quality_portfolio_improves_clearance_and_objective_on_hard_course():
    case = PLANNING_CASES["course-hard"]
    sim = TruckTrailerSimulator(case.scene)
    try:
        obs = sim.reset(case.start)
        world = PlanningMap(sim)
        cfg = SearchConfig(clearance_weight=10, articulation_weight=1,
                           preferred_clearance=2.5, optimize_quality=True)
        baseline = plan_path(sim, search_only=True, search_strategy="departure", max_nodes=1000)
        assert baseline is not None
        improved = plan_path(sim, search_only=True, search_strategy="departure",
                             search_config=cfg, max_nodes=3000)
        assert improved is not None
        before, after = path_quality(baseline, world, cfg), path_quality(improved, world, cfg)
        assert after["min_planned_clearance_m"] > before["min_planned_clearance_m"]
        assert after["min_planned_clearance_m"] > 1.0
        assert after["quality_objective"] < before["quality_objective"]
        assert improved.expanded_nodes <= 3000
        assert improved.length_m < baseline.length_m * 1.1
        assert hypot(improved.points[0].tractor_x - obs.tractor_x,
                     improved.points[0].tractor_y - obs.tractor_y) < 1e-6
        assert validate_samples(sim, improved)["static_contact_check"] == "pass"
    finally:
        sim.close()
