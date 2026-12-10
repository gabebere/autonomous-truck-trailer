"""Repeatable docking challenges for the scripted baseline and future controllers."""

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import product
import json
from math import cos, degrees, hypot, isfinite, pi, radians

import cv2
import mujoco
import numpy as np

from .simulation import CONTROL_PERIOD, AccelerationCommand, ControlCommand, InitialState, Observation, TruckTrailerSimulator


TargetPose = tuple[float, float, float]
Controller = Callable[[Observation, TargetPose], ControlCommand | AccelerationCommand]
POSITION_TOLERANCE = 0.05
HEADING_TOLERANCE = radians(3)
ARTICULATION_LIMIT = radians(60)
STOP_SPEED = 0.05
HOLD_STEPS = round(1.0 / CONTROL_PERIOD)
BASELINE_DRIVE_SECONDS = 10.0
BASELINE_SECONDS = 12.0


@dataclass(frozen=True)
class Challenge:
    name: str
    scene: str
    start: InitialState


CHALLENGES = {
    case.name: case
    for case in (
        Challenge("straight", "yard", InitialState(tractor_x=-9)),
        Challenge("offset-left", "yard", InitialState(-9, 0.55, 0, radians(-4))),
        Challenge("offset-right", "yard", InitialState(-9, -0.55, 0, radians(4))),
        Challenge("angled", "yard", InitialState(-9.17, 1.9, radians(17), radians(12))),
        Challenge("narrow", "yard-narrow", InitialState(-9, 0.22)),
        Challenge("blocked", "yard-blocked", InitialState(1.5)),
    )
}


@dataclass(frozen=True)
class ChallengeResult:
    name: str
    status: str
    elapsed_s: float
    target_pose: TargetPose
    final_trailer_pose: tuple[float, float, float]
    position_error_m: float
    heading_error_deg: float
    peak_articulation_deg: float
    min_obstacle_clearance_m: float
    collision: bool


def scripted_reverse(observation: Observation, _target: TargetPose) -> ControlCommand:
    """Reverse at fixed speed for 10 s, then request zero speed."""
    velocity = -0.75 if observation.time < BASELINE_DRIVE_SECONDS - 1e-9 else 0.0
    return ControlCommand(velocity_cmd=velocity)


def _local_vertices(geom) -> np.ndarray:
    if geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX:
        return np.array(list(product((-1, 1), repeat=3))) * geom.size
    if geom.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        # Circumscribe the wheel so this planar metric is conservative.
        angles = np.arange(16) * pi / 8
        radius = geom.size[0] / cos(pi / 16)
        circle = np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))
        return np.column_stack((np.tile(circle, (2, 1)), np.repeat([-geom.size[1], geom.size[1]], 16)))
    raise ValueError(f"unsupported challenge collision shape: {geom.name}")


def _footprint(sim: TruckTrailerSimulator, geom_id: int, local_vertices: np.ndarray) -> np.ndarray:
    geom = sim.data.geom(geom_id)
    world = local_vertices @ geom.xmat.reshape(3, 3).T + geom.xpos
    return cv2.convexHull(np.ascontiguousarray(world[:, :2], dtype=np.float32))


def _polygon_clearance(first: np.ndarray, second: np.ndarray) -> float:
    area, _ = cv2.intersectConvexConvex(first, second)
    if area > 0:
        return 0.0
    return min(
        max(0.0, -cv2.pointPolygonTest(polygon, tuple(point), True))
        for points, polygon in ((first, second), (second, first))
        for point in points[:, 0]
    )


class _ObstacleClearance:
    def __init__(self, sim: TruckTrailerSimulator):
        self.sim = sim
        ground = sim.model.geom("ground").id
        self.vehicle = [
            (int(i), _local_vertices(sim.model.geom(int(i))))
            for i in np.flatnonzero(sim.model.geom_contype == 2)
        ]
        self.obstacles = [
            _footprint(sim, int(i), _local_vertices(sim.model.geom(int(i))))
            for i in np.flatnonzero(sim.model.geom_contype == 1) if i != ground
        ]
        self.obstacle_min = np.array([p[:, 0].min(axis=0) for p in self.obstacles])
        self.obstacle_max = np.array([p[:, 0].max(axis=0) for p in self.obstacles])

    def measure(self) -> float:
        parts = [_footprint(self.sim, i, vertices) for i, vertices in self.vehicle]
        part_min = np.array([p[:, 0].min(axis=0) for p in parts])
        part_max = np.array([p[:, 0].max(axis=0) for p in parts])
        gaps = np.maximum(part_min[:, None] - self.obstacle_max, self.obstacle_min - part_max[:, None])
        lower_bounds = np.hypot(*np.maximum(gaps, 0).transpose(2, 0, 1)).ravel()
        best = float("inf")
        for index in lower_bounds.argsort():
            if lower_bounds[index] >= best:
                break
            part, obstacle = divmod(int(index), len(self.obstacles))
            best = min(best, _polygon_clearance(parts[part], self.obstacles[obstacle]))
        return best


def _pose_errors(observation: Observation, target: TargetPose) -> tuple[float, float]:
    x, y, heading = target
    position = hypot(observation.trailer_x - x, observation.trailer_y - y)
    heading_error = (observation.trailer_heading - heading + pi) % (2 * pi) - pi
    return position, abs(heading_error)


def run_challenge(challenge: Challenge, controller: Controller, *, timeout_s: float = 35.0) -> ChallengeResult:
    """Run a controller until it docks, fails a constraint, or runs out of time."""
    if not isfinite(timeout_s) or timeout_s < CONTROL_PERIOD:
        raise ValueError("timeout_s must cover at least one control step")
    sim = TruckTrailerSimulator(challenge.scene)
    try:
        observation = sim.reset(challenge.start)
        target = sim.target_pose
        if target is None:
            raise ValueError("a docking challenge requires a target pose")
        clearance = _ObstacleClearance(sim)
        min_clearance = clearance.measure()
        peak_articulation = abs(observation.articulation_angle)
        position_error, heading_error = _pose_errors(observation, target)
        hold = 0
        status = "timeout"
        for _ in range(int(timeout_s / CONTROL_PERIOD + 1e-9)):
            previous = observation
            observation = sim.step(controller(previous, target))
            position_error, heading_error = _pose_errors(observation, target)
            min_clearance = min(min_clearance, clearance.measure())
            peak_articulation = max(peak_articulation, abs(observation.articulation_angle))
            if observation.collision:
                status = "collision"
                break
            if peak_articulation > ARTICULATION_LIMIT:
                status = "articulation_limit"
                break
            trailer_speed = hypot(
                observation.trailer_x - previous.trailer_x,
                observation.trailer_y - previous.trailer_y,
            ) / CONTROL_PERIOD
            tractor_speed = hypot(
                observation.tractor_x - previous.tractor_x,
                observation.tractor_y - previous.tractor_y,
            ) / CONTROL_PERIOD
            within_target = (
                position_error <= POSITION_TOLERANCE
                and heading_error <= HEADING_TOLERANCE
                and max(tractor_speed, trailer_speed) <= STOP_SPEED
            )
            hold = hold + 1 if within_target else 0
            if hold >= HOLD_STEPS:
                status = "docked"
                break
        return ChallengeResult(
            name=challenge.name,
            status=status,
            elapsed_s=observation.time,
            target_pose=target,
            final_trailer_pose=(observation.trailer_x, observation.trailer_y, observation.trailer_heading),
            position_error_m=position_error,
            heading_error_deg=degrees(heading_error),
            peak_articulation_deg=degrees(peak_articulation),
            min_obstacle_clearance_m=min_clearance,
            collision=observation.collision,
        )
    finally:
        sim.close()


def _run_with_lqr(challenge: Challenge) -> dict:
    """Plan the case, then score the LQR path follower on it like any other controller."""
    from .planned_paths import PlannedPathFollower, plan_case, plan_to_path

    plan = plan_case(challenge)
    if plan is None:
        return {"name": challenge.name, "status": "no_plan"}
    follower = PlannedPathFollower(plan_to_path(plan, challenge.name))
    return asdict(run_challenge(challenge, follower, timeout_s=2 * plan.length_m + 30))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the straight-reverse baseline on the docking challenges.")
    parser.add_argument("cases", nargs="*", metavar="CASE", help=f"choices: {', '.join(CHALLENGES)}")
    parser.add_argument("--viewer", action="store_true", help="Drive one selected challenge in the MuJoCo viewer")
    parser.add_argument("--playback-rate", type=float, default=1.0, help="Viewer speed, 0 for uncapped")
    parser.add_argument("--lqr", action="store_true",
                        help="Plan each case and follow it with the LQR controller instead of the baseline")
    args = parser.parse_args()
    if not isfinite(args.playback_rate) or args.playback_rate < 0:
        parser.error("--playback-rate must be finite and nonnegative")
    cases = args.cases or list(CHALLENGES)
    for name in cases:
        if name not in CHALLENGES:
            parser.error(f"unknown case {name!r}. Choose from {', '.join(CHALLENGES)}")
    if args.viewer:
        if len(cases) != 1:
            parser.error("--viewer requires exactly one case name")
        from .__main__ import drive_in_viewer

        case = CHALLENGES[cases[0]]
        sim = TruckTrailerSimulator(case.scene)
        try:
            sim.reset(case.start)
            if args.lqr:
                from .planned_paths import drive_plan
                from .planning import plan_path

                plan = plan_path(sim)
                if plan is None:
                    parser.exit(2, f"No path found for {case.name}.\n")
                result = drive_plan(sim, plan, viewer=True, playback_rate=args.playback_rate)
                print(json.dumps({"case": case.name, **result}, indent=2))
            else:
                drive_in_viewer(sim, case.start, ControlCommand(), playback_rate=args.playback_rate)
        finally:
            sim.close()
        return
    if args.lqr:
        results = [_run_with_lqr(CHALLENGES[name]) for name in cases]
    else:
        results = [
            asdict(run_challenge(CHALLENGES[name], scripted_reverse, timeout_s=BASELINE_SECONDS))
            for name in cases
        ]
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
