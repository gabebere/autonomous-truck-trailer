"""Local terminal recovery must preserve the physical docking geometry."""
from math import hypot, radians
import pytest

from truck_trailer.planning import PlanningMap, Pose, wrap
from truck_trailer.simulation import AccelerationCommand, InitialState, TruckTrailerSimulator
from truck_trailer.terminal_recovery import alignment_recovery


@pytest.mark.parametrize("runway", [0., 3.])
def test_alignment_recovers_to_target_with_steering_margin(runway):
    sim = TruckTrailerSimulator("course-hard")
    try:
        # Measured stopped configuration from the calibrated hard run.
        obs=sim.reset(InitialState(-13.618254, -.451008, -.00328608, -.00825897))
        result=alignment_recovery(sim, runway_m=runway)
        assert result is not None
        plan,ref=result
        assert [seg.direction for seg in ref.segments]==[1,-1]
        assert ref.minimum_clearance_m>=.2
        assert plan.points[0].tractor_x==pytest.approx(obs.tractor_x)
        assert max(abs(p.steering_rad) for q in ref.segments for p in q.points)<=radians(20)+1e-9
        assert all(abs(p.steering_rad)<1e-8 for p in ref.segments[-1].points)
        p=ref.segments[-1].points[-1]
        x,y,h=sim.target_pose
        assert hypot(p.trailer_x-x,p.trailer_y-y)<.01
        assert abs(wrap(p.trailer_heading-h))<radians(.2)
    finally:
        sim.close()


def test_do_not_replan_while_moving():
    sim=TruckTrailerSimulator("course-easy")
    try:
        sim.reset(InitialState(-13.6, 0., 0., 0.))
        for _ in range(30):
            o=sim.step(AccelerationCommand(.3,gear=1))
        assert abs(o.velocity)>.035
        assert alignment_recovery(sim) is None
    finally:
        sim.close()


def test_recovery_rejects_invalid_limits():
    sim=TruckTrailerSimulator("course-hard")
    try:
        with pytest.raises(ValueError):
            alignment_recovery(sim, runway_m=-1.)
        with pytest.raises(ValueError):
            alignment_recovery(sim, steering_limit_rad=radians(35))
    finally:
        sim.close()
