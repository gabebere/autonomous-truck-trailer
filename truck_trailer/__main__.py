"""Run a scripted simulation or drive the tractor in the MuJoCo viewer."""

import argparse
from dataclasses import asdict
import json
from math import isfinite, radians
from pathlib import Path
from queue import Empty, SimpleQueue
from time import monotonic, sleep

from .simulation import (
    CONTROL_PERIOD,
    AccelerationCommand,
    FORWARD_ACCEL_LIMIT, REVERSE_ACCEL_LIMIT, SERVICE_BRAKE_LIMIT,
    SCENE_NAMES,
    STEERING_LIMIT,
    VELOCITY_LIMITS,
    ControlCommand,
    InitialState,
    TruckTrailerSimulator,
)


def drive_in_viewer(
    sim: TruckTrailerSimulator, start: InitialState, command: ControlCommand, *, playback_rate: float = 1.0,
) -> None:
    import mujoco.viewer

    keys = SimpleQueue()
    velocity, steering = command.velocity_cmd, command.steering_cmd
    frame_period = CONTROL_PERIOD / playback_rate if playback_rate else 0.0
    print("W/X speed up or down | A/D steer left or right | C center | S stop | R reset", flush=True)
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=keys.put) as viewer:
        while viewer.is_running():
            frame_start = monotonic()
            with viewer.lock():
                while True:
                    try:
                        key = keys.get_nowait()
                    except Empty:
                        break
                    if key == ord("W"):
                        velocity += 0.25
                    elif key == ord("X"):
                        velocity -= 0.25
                    elif key == ord("A"):
                        steering += radians(5)
                    elif key == ord("D"):
                        steering -= radians(5)
                    elif key == ord("C"):
                        steering = 0.0
                    elif key == ord("S"):
                        velocity = 0.0
                    elif key == ord("R"):
                        velocity = steering = 0.0
                        sim.reset(start)
                    minimum_speed, maximum_speed = VELOCITY_LIMITS
                    velocity = min(maximum_speed, max(minimum_speed, velocity))
                    steering = min(STEERING_LIMIT, max(-STEERING_LIMIT, steering))
                observation = sim.step(ControlCommand(velocity, steering))
                if observation.collision:
                    velocity = 0.0
            viewer.sync()
            remaining = frame_period - (monotonic() - frame_start)
            if remaining > 0:
                sleep(remaining)


def drive_pedals_in_viewer(sim: TruckTrailerSimulator, start: InitialState,
                           command: AccelerationCommand, *, playback_rate: float = 1.0) -> None:
    """Latched keyboard accelerator, brake, gear selector and steering."""
    import mujoco.viewer

    keys = SimpleQueue()
    accel, brake, steering, gear = (command.acceleration_cmd, command.brake_cmd,
                                   command.steering_cmd, command.gear)
    frame_period = CONTROL_PERIOD / playback_rate if playback_rate else 0.0
    print("W accelerator | X brake | Z coast | S full service brake | F forward | V reverse | N neutral",
          flush=True)
    print("A/D steer | C center | R reset. Stop before changing direction.", flush=True)
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=keys.put) as viewer:
        while viewer.is_running():
            frame_start = monotonic()
            with viewer.lock():
                while True:
                    try:
                        key = keys.get_nowait()
                    except Empty:
                        break
                    if key == ord("W"):
                        accel += 0.1
                        brake = 0.0
                    elif key == ord("X"):
                        accel = 0.0
                        brake += 0.2
                    elif key == ord("Z"):
                        accel = brake = 0.0
                    elif key == ord("S"):
                        accel, brake = 0.0, SERVICE_BRAKE_LIMIT
                    elif key in (ord("F"), ord("V"), ord("N")):
                        gear = {ord("F"):1, ord("V"):-1, ord("N"):0}[key]
                        accel = 0.0
                    elif key == ord("A"):
                        steering += radians(5)
                    elif key == ord("D"):
                        steering -= radians(5)
                    elif key == ord("C"):
                        steering = 0.0
                    elif key == ord("R"):
                        accel, brake, steering, gear = 0.0, 0.0, 0.0, 1
                        sim.reset(start)
                    accel = max(0.0, min(accel, FORWARD_ACCEL_LIMIT if gear > 0 else REVERSE_ACCEL_LIMIT))
                    brake = max(0.0, min(brake, SERVICE_BRAKE_LIMIT))
                    steering = min(STEERING_LIMIT, max(-STEERING_LIMIT, steering))
                observation = sim.step(AccelerationCommand(accel, brake, steering, gear))
                if observation.collision:
                    accel, brake = 0.0, SERVICE_BRAKE_LIMIT
            viewer.sync()
            remaining = frame_period - (monotonic() - frame_start)
            if remaining > 0:
                sleep(remaining)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENE_NAMES, default="yard")
    parser.add_argument("--seconds", type=float, default=5.0, help="Duration of a headless run")
    parser.add_argument("--velocity", type=float, default=0.0, help="Legacy signed target speed in m/s")
    parser.add_argument("--acceleration-mode", action="store_true", help="Use drive and service-brake torque instead of velocity control")
    parser.add_argument("--accel", type=float, default=0.0, help="Positive drive acceleration demand in m/s²")
    parser.add_argument("--brake", type=float, default=0.0, help="Positive service-brake demand in m/s²")
    parser.add_argument("--gear", choices=("forward","reverse","neutral"), default="forward")
    parser.add_argument("--steering-deg", type=float, default=0.0, help="Equivalent steer in degrees")
    parser.add_argument("--start-x", type=float, default=0.0, help="Initial tractor rear axle x in meters")
    parser.add_argument("--start-y", type=float, default=0.0, help="Initial tractor rear axle y in meters")
    parser.add_argument("--tractor-heading-deg", type=float, default=0.0)
    parser.add_argument("--trailer-heading-deg", type=float, default=0.0)
    parser.add_argument("--viewer", action="store_true", help="Open an interactive MuJoCo window")
    parser.add_argument("--playback-rate", type=float, default=1.0, help="Viewer speed, 0 for uncapped")
    parser.add_argument("--snapshot", type=Path, help="Save the final docking-camera frame as a PNG")
    args = parser.parse_args()
    if not isfinite(args.seconds) or args.seconds < 0:
        parser.error("--seconds must be finite and nonnegative")
    if not isfinite(args.playback_rate) or args.playback_rate < 0:
        parser.error("--playback-rate must be finite and nonnegative")
    if not all(isfinite(value) for value in (args.velocity, args.accel, args.brake, args.steering_deg)):
        parser.error("command values must be finite")

    start = InitialState(
        args.start_x, args.start_y, radians(args.tractor_heading_deg), radians(args.trailer_heading_deg),
    )
    if args.acceleration_mode:
        if args.velocity != 0 or args.accel < 0 or args.brake < 0:
            parser.error("acceleration mode uses nonnegative accel/brake demands, not --velocity")
        command = AccelerationCommand(args.accel, args.brake, radians(args.steering_deg),
                                      {"forward":1,"reverse":-1,"neutral":0}[args.gear])
    else:
        if args.accel != 0 or args.brake != 0 or args.gear != "forward":
            parser.error("--accel, --brake and --gear require --acceleration-mode")
        command = ControlCommand(args.velocity, radians(args.steering_deg))
    sim = TruckTrailerSimulator(args.scene)
    try:
        try:
            sim.reset(start)
        except ValueError as error:
            parser.error(str(error))
        if args.viewer:
            if isinstance(command, AccelerationCommand):
                drive_pedals_in_viewer(sim, start, command, playback_rate=args.playback_rate)
            else:
                drive_in_viewer(sim, start, command, playback_rate=args.playback_rate)
        else:
            for _ in range(round(args.seconds / CONTROL_PERIOD)):
                sim.step(command)
        result = {"observation": asdict(sim.observe()), "target_pose": sim.target_pose}
        if args.acceleration_mode:
            result["longitudinal"] = asdict(sim.longitudinal_telemetry)
        if args.snapshot:
            import cv2
            from .perception import detect_bay_marker

            frame = sim.capture_camera()
            if not cv2.imwrite(str(args.snapshot), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)):
                parser.error(f"could not write snapshot to {args.snapshot}")
            marker = detect_bay_marker(frame)
            result["bay_marker"] = asdict(marker) if marker else None
        print(json.dumps(result, indent=2))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
