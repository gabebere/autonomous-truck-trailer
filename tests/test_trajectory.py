"""Spatial trajectory and speed-envelope regressions."""
from math import hypot, sin, cos, tan

import pytest

from truck_trailer.planning import (
    Motion, PLANNING_CASES, PlanningMap, Pose, STEERS, _advance, _path,
    _safe_end, plan_path, wrap,
)
from truck_trailer.simulation import InitialState, TruckTrailerSimulator
from truck_trailer.trajectory import EnvelopeConfig, generate_trajectory


def assert_reference_constraints(sim, plan, reference):
    world = PlanningMap(sim)
    cfg = reference.limits
    assert reference.segments
    first = reference.segments[0].points[0]
    last = reference.segments[-1].points[-1]
    assert hypot(first.tractor_x-plan.points[0].tractor_x, first.tractor_y-plan.points[0].tractor_y) < 1e-6
    assert hypot(last.trailer_x-plan.points[-1].trailer_x, last.trailer_y-plan.points[-1].trailer_y) < 1e-6
    assert abs(wrap(last.trailer_heading-plan.points[-1].trailer_heading)) < 1e-6
    for seg in reference.segments:
        assert seg.points[0].speed_limit_mps == seg.points[-1].speed_limit_mps == 0
        speed = cfg.forward_limit_mps if seg.direction > 0 else cfg.reverse_limit_mps
        for p in seg.points:
            assert 0 <= p.speed_limit_mps <= speed + 1e-9
            obs = sim.reset(InitialState(p.tractor_x,p.tractor_y,p.tractor_heading,p.trailer_heading))
            assert not obs.collision
        for a,b in zip(seg.points,seg.points[1:]):
            ds = b.s_m-a.s_m
            assert 0 < ds <= .15+1e-9
            vm = max(a.speed_limit_mps,b.speed_limit_mps)
            assert vm*abs(b.steering_rad-a.steering_rad)/ds <= cfg.steering_rate_radps+1e-8
            accel = cfg.acceleration_mps2 if seg.direction>0 else min(cfg.acceleration_mps2,cfg.reverse_acceleration_mps2)
            assert b.speed_limit_mps**2-a.speed_limit_mps**2 <= 2*accel*ds+1e-8
            for p in (a,b):
                stopping_space = p.speed_limit_mps*cfg.brake_build_up_s + p.speed_limit_mps**2/(2*cfg.braking_mps2)
                assert stopping_space <= seg.points[-1].s_m-p.s_m+1e-8
            assert a.speed_limit_mps**2-b.speed_limit_mps**2 <= 2*cfg.braking_mps2*ds+1e-8
            factor = max(abs(tan(p.steering_rad)/world.wheelbase) for p in (a,b))
            factor = max(factor, *(abs(sin(p.tractor_heading-p.trailer_heading)*cos(p.tractor_heading-p.trailer_heading)/world.hitch_length) for p in (a,b)))
            assert vm**2*factor <= cfg.lateral_acceleration_mps2+1e-8
            # Nodal steering is linear in distance, so the interval integration
            # uses the mean steering angle.
            predicted = _advance(Pose(a.tractor_x,a.tractor_y,a.tractor_heading,a.trailer_heading),
                                 seg.direction*ds, tan((a.steering_rad+b.steering_rad)/2)/world.wheelbase,
                                 world.hitch_length)
            assert hypot(predicted.tractor_x-b.tractor_x,predicted.tractor_y-b.tractor_y) < 1e-7
            assert abs(wrap(predicted.tractor_heading-b.tractor_heading)) < 1e-7
            assert abs(wrap(predicted.trailer_heading-b.trailer_heading)) < 1e-7
    for a,b in zip(reference.segments,reference.segments[1:]):
        p,q = a.points[-1],b.points[0]
        assert abs(p.s_m-q.s_m) < 1e-9
        assert hypot(p.tractor_x-q.tractor_x,p.tractor_y-q.tractor_y) < 1e-6
        assert abs(wrap(p.tractor_heading-q.tractor_heading)) < 1e-6
        assert abs(wrap(p.trailer_heading-q.trailer_heading)) < 1e-6


def test_spatial_smoothing_preserves_endpoints_and_speed_freedom():
    # Use a route containing several distinct steering angles.
    case = PLANNING_CASES["course-easy"]
    sim = TruckTrailerSimulator(case.scene)
    try:
        sim.reset(case.start)
        plan = plan_path(sim, search_only=True, search_strategy="departure", max_nodes=1000)
        assert plan is not None
        ref = generate_trajectory(plan, PlanningMap(sim))
        assert ref.moving_blends >= 1
        assert any(p.speed_limit_mps > 0 for seg in ref.segments for p in seg.points)
        assert_reference_constraints(sim, plan, ref)
    finally:
        sim.close()


def test_conversion_handles_straight_and_gear_changes():
    sim = TruckTrailerSimulator("bench")
    try:
        world = PlanningMap(sim)
        plan = _path(Pose(0,0,0,0), [Motion(5,0),Motion(-2,0)], world, 0)
        ref = generate_trajectory(plan, world)
        assert len(ref.segments) == 2
        assert [s.reason for s in ref.required_stops] == ["start","gear_change","finish"]
        assert_reference_constraints(sim, plan, ref)
    finally:
        sim.close()


def test_maneuver_course_requires_pullout_and_mixed_search():
    case = PLANNING_CASES["course-maneuver"]
    sim = TruckTrailerSimulator(case.scene)
    try:
        obs = sim.reset(case.start)
        world = PlanningMap(sim)
        start = Pose(obs.tractor_x,obs.tractor_y,obs.tractor_heading,obs.trailer_heading)
        assert all(_safe_end(start, Motion(-1.2, steer), world) is None for steer in STEERS)
        plan = plan_path(sim, search_only=True, search_strategy="mixed", max_nodes=8000)
        assert plan is not None and plan.expanded_nodes > 0
        assert plan.points[1].direction == 1 and plan.points[-1].direction == -1
        ref = generate_trajectory(plan,world)
        assert sum(stop.reason=="gear_change" for stop in ref.required_stops) == 1
        assert plan.length_m < 75.0
        assert ref.moving_blends > 0
        assert_reference_constraints(sim,plan,ref)
    finally:
        sim.close()


def test_rejected_blend_produces_explicit_stationary_steering_stop(monkeypatch):
    from truck_trailer import trajectory
    sim = TruckTrailerSimulator("bench")
    try:
        world = PlanningMap(sim)
        plan = _path(Pose(0,0,0,0), [Motion(3,0),Motion(3,.2)], world, 0)
        monkeypatch.setattr(trajectory, "_smoothed_run", lambda *args: None)
        ref = generate_trajectory(plan,world)
        assert ref.stationary_transitions == 1
        assert [s.reason for s in ref.required_stops] == ["start","steering_transition","finish"]
        stop = ref.required_stops[1]
        assert stop.minimum_steering_time_s == pytest.approx(.2/ref.limits.steering_rate_radps)
        assert_reference_constraints(sim,plan,ref)
    finally:
        sim.close()
