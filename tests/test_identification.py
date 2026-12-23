"""Independent steering calibration and planner margin contracts."""
import json
from math import radians
import numpy as np
import pytest

from truck_trailer.identification import CALIBRATION_PATH, load_calibration
from truck_trailer.planning import SearchConfig, PlanningMap, plan_path, PLANNING_CASES
from truck_trailer.trajectory import EnvelopeConfig, generate_trajectory
from truck_trailer.simulation import TruckTrailerSimulator


def test_calibration_improved_heldout_curvature():
    data=json.loads(CALIBRATION_PATH.read_text())
    for gear in ("forward","reverse"):
        m=data["metrics"][gear]["heldout"]
        assert m["samples"] > 100
        assert m["fitted_rmse_per_m"] < .5*m["ideal_rmse_per_m"]
    model=load_calibration()
    for f in (model.forward,model.reverse):
        a=f.curvature(radians(25),radians(20),.5)
        assert a == pytest.approx(-f.curvature(radians(-25),radians(-20),.5))
        assert 0 < a < np.tan(radians(25))/3.6
        assert f.curvature(0,.2,.5)==0


def test_reduced_steering_limit_applies_to_search_and_smoothing():
    case=PLANNING_CASES["course-easy"]
    sim=TruckTrailerSimulator(case.scene)
    try:
        sim.reset(case.start)
        cap=radians(22)
        search=SearchConfig(steering_limit_rad=cap)
        plan=plan_path(sim,search_only=True,search_strategy="departure",search_config=search,max_nodes=30000)
        assert plan is not None
        assert max(abs(m.steering_rad) for m in plan.motions)<=cap+1e-9
        ref=generate_trajectory(plan,PlanningMap(sim),EnvelopeConfig(steering_limit_rad=cap))
        assert max(abs(p.steering_rad) for s in ref.segments for p in s.points)<=cap+1e-9
        assert abs(ref.segments[-1].points[-1].trailer_x-sim.target_pose[0])<=.05
    finally:
        sim.close()
