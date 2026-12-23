"""Physical pedal control, axle braking, and compatibility."""
from math import radians

import pytest

from truck_trailer.simulation import (
    AccelerationCommand, ControlCommand, FORWARD_ACCEL_LIMIT, REVERSE_ACCEL_LIMIT,
    SERVICE_BRAKE_LIMIT, TruckTrailerSimulator, WHEEL_SPINS,
)
from truck_trailer.longitudinal_benchmark import run_profile


@pytest.mark.parametrize("gear,limit", [(1,FORWARD_ACCEL_LIMIT),(-1,REVERSE_ACCEL_LIMIT)])
def test_accelerator_applies_torque_and_service_brake_stops(gear,limit):
    sim = TruckTrailerSimulator("bench")
    try:
        initial = sim.reset()
        first = sim.step(AccelerationCommand(acceleration_cmd=limit,gear=gear))
        assert abs(first.velocity-initial.velocity) < 0.02  # gradual buildup
        for _ in range(59):
            obs = sim.step(AccelerationCommand(acceleration_cmd=limit,gear=gear))
        assert gear*obs.velocity > .6
        assert gear*obs.velocity < (3 if gear==1 else 1)
        assert sim.longitudinal_telemetry.engaged_gear == gear
        assert all(gear*t > 0 for t in sim.longitudinal_telemetry.drive_torque_nm)
        # Brake wins even if the accelerator is pressed.
        for _ in range(5):
            obs = sim.step(AccelerationCommand(limit,SERVICE_BRAKE_LIMIT,0,gear))
        telemetry = sim.longitudinal_telemetry
        assert telemetry.drive_torque_nm == (0.,0.)
        assert all(t*wheel <= 0 for t,wheel in zip(telemetry.brake_torques_nm,obs.wheel_speeds))
        assert all(abs(t)>20 for t in telemetry.brake_torques_nm)
        for _ in range(100):
            obs = sim.step(AccelerationCommand(brake_cmd=SERVICE_BRAKE_LIMIT,gear=gear))
        assert abs(obs.velocity) < .03
        x = obs.tractor_x
        for _ in range(30):
            obs = sim.step(AccelerationCommand(brake_cmd=SERVICE_BRAKE_LIMIT,gear=gear))
        assert abs(obs.tractor_x-x) < .01
        assert not obs.collision
    finally:
        sim.close()


def test_gear_change_is_interlocked_until_near_zero_speed():
    sim = TruckTrailerSimulator("bench")
    try:
        for _ in range(60):
            obs = sim.step(AccelerationCommand(.6,gear=1))
        assert obs.velocity > 1
        obs = sim.step(AccelerationCommand(.4,gear=-1))
        assert sim.longitudinal_telemetry.engaged_gear == 1
        assert sim.longitudinal_telemetry.drive_torque_nm == (0.,0.)
        for _ in range(100):
            obs = sim.step(AccelerationCommand(brake_cmd=1.2,gear=-1))
        assert abs(obs.velocity) < .05
        for _ in range(60):
            obs = sim.step(AccelerationCommand(.4,gear=-1))
        assert sim.longitudinal_telemetry.engaged_gear == -1
        assert obs.velocity < -.15
    finally:
        sim.close()


def test_pedal_coasting_does_not_use_velocity_servo_and_steering_works():
    sim = TruckTrailerSimulator("bench")
    try:
        for _ in range(60):
            obs = sim.step(AccelerationCommand(.5,steering_cmd=radians(10)))
        assert obs.tractor_heading > .025
        assert obs.trailer_heading > 0
        speed = obs.velocity
        for _ in range(40):
            obs = sim.step(AccelerationCommand(gear=0,steering_cmd=radians(10)))
        assert obs.velocity > speed*.6
        assert sim.longitudinal_telemetry.drive_torque_nm == (0.,0.)
        assert sim.longitudinal_telemetry.engaged_gear == 0
        # The old controller may still send velocity setpoints.
        obs = sim.step(ControlCommand(velocity_cmd=.5))
        assert sim.longitudinal_telemetry.brake_torques_nm == (0.,)*6
    finally:
        sim.close()


@pytest.mark.parametrize("gear", [1,-1])
def test_measured_bench_profile(gear):
    history, result = run_profile(gear)
    assert not result["collision"]
    assert result["max_abs_speed_mps"] <= (3.05 if gear>0 else 1.05)
    assert abs(result["final_speed_mps"]) < .05
    assert result["phases"][-1]["stopping_time_s"] > 0
    assert result["phases"][-1]["stopping_distance_m"] > 0
    assert len(history)==241


def test_invalid_pedal_commands_are_rejected():
    sim = TruckTrailerSimulator("bench")
    try:
        for command in (AccelerationCommand(-.1), AccelerationCommand(brake_cmd=-.2),
                        AccelerationCommand(float("nan")), AccelerationCommand(gear=2)):
            with pytest.raises(ValueError):
                sim.step(command)
    finally:
        sim.close()


def test_rolling_resistance_excludes_static_scene_mass():
    speeds = []
    for scene in ("bench", "yard", "course-easy"):
        sim = TruckTrailerSimulator(scene)
        try:
            sim.reset()
            for _ in range(60):
                obs = sim.step(AccelerationCommand(.4, gear=-1))
            speeds.append(obs.velocity)
        finally:
            sim.close()
    assert speeds[0] < -.6
    assert speeds == pytest.approx([speeds[0]] * 3, abs=1e-6)
