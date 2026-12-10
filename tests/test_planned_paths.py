"""Integration tests for Adam's LQR and Gabriel's path-planning API."""
from math import isfinite

import numpy as np

from truck_trailer.planned_paths import PlannedPathFollower, plan_to_path
from truck_trailer.planning import PLANNING_CASES, plan_path
from truck_trailer.simulation import TruckTrailerSimulator


def test_new_search_plan_drives_lqr_commands_in_mujoco():
    case = PLANNING_CASES["course-medium"]
    sim = TruckTrailerSimulator(case.scene)
    try:
        obs = sim.reset(case.start)
        plan = plan_path(sim, search_only=True, search_strategy="departure", max_nodes=1000)
        assert plan is not None and plan.expanded_nodes > 0
        path = plan_to_path(plan, case.name)
        assert len(path.segments) == 1 and path.segments[0].direction == -1
        assert np.allclose(path.start_pose()[:2], (obs.trailer_x, obs.trailer_y), atol=1e-6)
        assert np.allclose(path.end_pose(), sim.target_pose, atol=1e-6)
        follower = PlannedPathFollower(path)
        initial = obs.trailer_y
        for _ in range(40):
            command = follower(obs, sim.target_pose)
            assert isfinite(command.velocity_cmd) and isfinite(command.steering_cmd)
            assert command.velocity_cmd < 0
            obs = sim.step(command)
            assert not obs.collision
        assert obs.trailer_y < initial - 0.1
        assert follower.errors
    finally:
        sim.close()


def test_empty_plan_requests_standstill():
    from truck_trailer.planning import Plan
    follower = PlannedPathFollower(plan_to_path(Plan([], [], 0.0, 0)))
    command = follower(None, None)
    assert follower.finished
    assert command.velocity_cmd == 0.0
    assert command.steering_cmd == 0.0
