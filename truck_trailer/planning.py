"""Hybrid A* for a low-speed tractor and one on-axle passive trailer."""

import argparse
from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from itertools import count
import json
from math import ceil, cos, hypot, pi, radians, sin, tan
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .challenges import ARTICULATION_LIMIT, CHALLENGES, HEADING_TOLERANCE, POSITION_TOLERANCE
from .simulation import STEERING_LIMIT, TruckTrailerSimulator


MOTION_LENGTH = 1.2
SAMPLE_SPACING = 0.15
CLEARANCE_MARGIN = 0.06
STEERS = tuple(STEERING_LIMIT * n / 3 for n in (-3, -2, -1, 0, 1, 2, 3))
XY_RESOLUTION = 0.55
YAW_RESOLUTION = radians(6)
TRAILER_YAW_RESOLUTION = radians(4)


def wrap(angle: float) -> float:
    return (angle + pi) % (2 * pi) - pi


@dataclass(frozen=True)
class Pose:
    tractor_x: float
    tractor_y: float
    tractor_heading: float
    trailer_heading: float

    def trailer_xy(self, hitch_length: float) -> tuple[float, float]:
        return (
            self.tractor_x - hitch_length * cos(self.trailer_heading),
            self.tractor_y - hitch_length * sin(self.trailer_heading),
        )


@dataclass(frozen=True)
class Motion:
    distance_m: float
    steering_rad: float


@dataclass(frozen=True)
class PathPoint:
    s_m: float
    tractor_x: float
    tractor_y: float
    tractor_heading: float
    trailer_x: float
    trailer_y: float
    trailer_heading: float
    direction: int
    steering_rad: float


@dataclass(frozen=True)
class Plan:
    points: list[PathPoint]
    motions: list[Motion]
    length_m: float
    expanded_nodes: int


@dataclass(frozen=True)
class _Node:
    pose: Pose
    motion: Motion | None
    parent: "_Node | None"
    cost: float


class PlanningMap:
    """Static geometry derived from the MuJoCo scene's collision shapes."""

    def __init__(self, sim: TruckTrailerSimulator):
        self.wheelbase = float(sim.model.body("front_left_knuckle").pos[0])
        self.hitch_length = -float(sim.model.site("trailer_axle").pos[0])
        bed = sim.model.geom("trailer_bed")
        tire = sim.model.geom("front_left_tire")
        track_half = float(sim.model.body("front_left_knuckle").pos[1])
        self.tractor = [
            (float(geom.pos[0]), float(geom.size[0]), float(geom.size[1]))
            for geom in (sim.model.geom("tractor_frame"), sim.model.geom("tractor_cab"))
        ]
        front_radius = hypot(tire.size[0], tire.size[1])
        self.tractor += [
            (0.0, float(tire.size[0]), track_half + float(tire.size[1])),
            (self.wheelbase, front_radius, track_half + front_radius),
        ]
        self.trailer = (float(bed.pos[0]), float(bed.size[0]), float(bed.size[1]))
        ground_id = sim.model.geom("ground").id
        self.obstacles = [
            (float(sim.data.geom(int(i)).xpos[0]), float(sim.data.geom(int(i)).xpos[1]),
             float(sim.model.geom_size[i, 0]), float(sim.model.geom_size[i, 1]))
            for i in np.flatnonzero(sim.model.geom_contype == 1) if i != ground_id
        ]

    def is_clear(self, pose: Pose) -> bool:
        if abs(wrap(pose.tractor_heading - pose.trailer_heading)) > ARTICULATION_LIMIT:
            return False
        x, y = pose.tractor_x, pose.tractor_y
        return self._clear_body(x, y, pose.trailer_heading, self.trailer) and all(
            self._clear_body(x, y, pose.tractor_heading, shape) for shape in self.tractor
        )

    def _clear_body(self, x: float, y: float, heading: float, shape: tuple[float, float, float]) -> bool:
        offset, half_length, half_width = shape
        c, s = cos(heading), sin(heading)
        x += offset * c
        y += offset * s
        half_length += CLEARANCE_MARGIN
        half_width += CLEARANCE_MARGIN
        ac, a_s = abs(c), abs(s)
        extent_x = half_length * ac + half_width * a_s
        extent_y = half_length * a_s + half_width * ac
        for ox, oy, width_x, width_y in self.obstacles:
            dx, dy = ox - x, oy - y
            if abs(dx) > extent_x + width_x or abs(dy) > extent_y + width_y:
                continue
            if abs(dx * c + dy * s) > half_length + width_x * ac + width_y * a_s:
                continue
            if abs(-dx * s + dy * c) > half_width + width_x * a_s + width_y * ac:
                continue
            return False
        return True


def _advance(pose: Pose, distance: float, curvature: float, hitch_length: float) -> Pose:
    heading = pose.tractor_heading
    trailer = pose.trailer_heading
    mid_heading = heading + distance * curvature / 2
    mid_trailer = trailer + distance * sin(heading - trailer) / (2 * hitch_length)
    return Pose(
        pose.tractor_x + distance * cos(mid_heading),
        pose.tractor_y + distance * sin(mid_heading),
        wrap(heading + distance * curvature),
        wrap(trailer + distance * sin(mid_heading - mid_trailer) / hitch_length),
    )


def _samples(pose: Pose, motion: Motion, world: PlanningMap, *, spacing: float = SAMPLE_SPACING):
    steps = max(1, ceil(abs(motion.distance_m) / spacing))
    distance = motion.distance_m / steps
    curvature = tan(motion.steering_rad) / world.wheelbase
    for _ in range(steps):
        pose = _advance(pose, distance, curvature, world.hitch_length)
        yield pose, abs(distance)


def _safe_end(pose: Pose, motion: Motion, world: PlanningMap) -> Pose | None:
    for pose, _ in _samples(pose, motion, world):
        if not world.is_clear(pose):
            return None
    return pose


def _key(pose: Pose, direction: int) -> tuple[int, ...]:
    return (
        round(pose.tractor_x / XY_RESOLUTION), round(pose.tractor_y / XY_RESOLUTION),
        round(pose.tractor_heading / YAW_RESOLUTION), round(pose.trailer_heading / TRAILER_YAW_RESOLUTION),
        direction,
    )


def _heuristic(pose: Pose, goal: Pose) -> float:
    dx, dy = pose.tractor_x - goal.tractor_x, pose.tractor_y - goal.tractor_y
    yaw = abs(wrap(pose.tractor_heading - goal.tractor_heading))
    trailer_yaw = abs(wrap(pose.trailer_heading - goal.trailer_heading))
    return hypot(dx, dy) + 1.8 * abs(dy) + 2.9 * yaw + 4.3 * trailer_yaw


def _motions_to(node: _Node) -> list[Motion]:
    motions = []
    while node.parent is not None:
        motions.append(node.motion)
        node = node.parent
    return motions[::-1]


def _path(start: Pose, motions: list[Motion], world: PlanningMap, expanded: int) -> Plan | None:
    def point(pose: Pose, distance: float, direction: int, steering: float) -> PathPoint:
        tx, ty = pose.trailer_xy(world.hitch_length)
        return PathPoint(distance, pose.tractor_x, pose.tractor_y, pose.tractor_heading,
                         tx, ty, pose.trailer_heading, direction, steering)

    pose = start
    distance = 0.0
    points = [point(start, 0.0, 0, 0.0)]
    for motion in motions:
        direction = 1 if motion.distance_m > 0 else -1
        for pose, ds in _samples(pose, motion, world):
            if not world.is_clear(pose):
                return None
            distance += ds
            points.append(point(pose, distance, direction, motion.steering_rad))
    return Plan(points, motions, distance, expanded)


def _end_errors(pose: Pose, goal: Pose, world: PlanningMap) -> tuple[float, float]:
    x, y = pose.trailer_xy(world.hitch_length)
    goal_x, goal_y = goal.trailer_xy(world.hitch_length)
    return hypot(x - goal_x, y - goal_y), abs(wrap(pose.trailer_heading - goal.trailer_heading))


def _refine(prefix: Pose, seed: list[Motion], goal: Pose, world: PlanningMap) -> list[Motion] | None:
    """Adjust a short suffix while preserving its forward/reverse sequence."""
    directions = np.sign([m.distance_m for m in seed])
    initial = np.array([[abs(m.distance_m), m.steering_rad] for m in seed]).ravel()
    lower = [0.12, -STEERING_LIMIT] * len(seed)
    upper = np.column_stack((np.maximum(2.0, initial[::2] + 0.9), np.full(len(seed), STEERING_LIMIT))).ravel()

    def decode(params: np.ndarray) -> list[Motion]:
        return [Motion(float(sign * distance), float(steer))
                for sign, (distance, steer) in zip(directions, params.reshape(-1, 2))]

    def residual(params: np.ndarray) -> np.ndarray:
        pose = prefix
        # A fixed number of substeps makes the objective smooth as segment lengths vary.
        for motion in decode(params):
            ds = motion.distance_m / 10
            curvature = tan(motion.steering_rad) / world.wheelbase
            for _ in range(10):
                pose = _advance(pose, ds, curvature, world.hitch_length)
        return np.r_[
            pose.tractor_x - goal.tractor_x, pose.tractor_y - goal.tractor_y,
            3 * wrap(pose.tractor_heading - goal.tractor_heading),
            8 * wrap(pose.trailer_heading - goal.trailer_heading),
            0.012 * (params - initial),
        ]

    fit = least_squares(residual, initial, bounds=(lower, upper), max_nfev=32)
    refined = decode(fit.x)
    pose = prefix
    for motion in refined:
        pose = _safe_end(pose, motion, world)
        if pose is None:
            return None
    position, yaw = _end_errors(pose, goal, world)
    return refined if position <= POSITION_TOLERANCE and yaw <= HEADING_TOLERANCE else None


def plan_path(sim: TruckTrailerSimulator, *, max_nodes: int = 30_000) -> Plan | None:
    """Plan from the current pose to the scene's static trailer-axle target."""
    target = sim.target_pose
    if target is None:
        raise ValueError("planning requires a yard target")
    observation = sim.observe()
    start = Pose(observation.tractor_x, observation.tractor_y,
                 observation.tractor_heading, observation.trailer_heading)
    world = PlanningMap(sim)
    gx, gy, yaw = target
    goal = Pose(gx + world.hitch_length * cos(yaw), gy + world.hitch_length * sin(yaw), yaw, yaw)
    if not world.is_clear(start) or not world.is_clear(goal):
        return None
    errors = _end_errors(start, goal, world)
    if errors[0] <= POSITION_TOLERANCE and errors[1] <= HEADING_TOLERANCE:
        return _path(start, [], world, 0)

    distance = hypot(start.tractor_x - goal.tractor_x, start.tractor_y - goal.tractor_y)
    if distance <= 12:
        segments = max(4, ceil(distance / 1.25))
        seed = [Motion(-max(distance / segments, 0.15), 0.0)] * segments
        connector = _refine(start, seed, goal, world)
        if connector:
            return _path(start, connector, world, 0)
        along = ((start.tractor_x - goal.tractor_x) * cos(yaw)
                 + (start.tractor_y - goal.tractor_y) * sin(yaw))
        for pull in (2.5, 5.0, 8.0):
            reverse = pull + along
            if reverse <= 0:
                continue
            forward_count = max(2, ceil(pull / 2))
            reverse_count = max(3, ceil(reverse / 2))
            seed = ([Motion(pull / forward_count, 0.0)] * forward_count
                    + [Motion(-reverse / reverse_count, 0.0)] * reverse_count)
            connector = _refine(start, seed, goal, world)
            if connector:
                return _path(start, connector, world, 0)

    root = _Node(start, None, None, 0.0)
    serial = count()
    queue = [(_heuristic(start, goal), next(serial), root)]
    costs = {_key(start, 0): 0.0}
    refined_bins = set()
    expanded = 0
    while queue and expanded < max_nodes:
        _, _, node = heappop(queue)
        direction = (1 if node.motion.distance_m > 0 else -1) if node.motion else 0
        if node.cost > costs[_key(node.pose, direction)]:
            continue
        expanded += 1
        rating = _heuristic(node.pose, goal)
        if rating < 2.6 and node.motion:
            region = _key(node.pose, direction)
            if region not in refined_bins and len(refined_bins) < 50:
                refined_bins.add(region)
                prefix = node
                tail = []
                for _ in range(6):
                    if prefix.parent is None:
                        break
                    tail.append(prefix.motion)
                    prefix = prefix.parent
                if len(tail) >= 3:
                    refined = _refine(prefix.pose, tail[::-1], goal, world)
                    if refined:
                        return _path(start, _motions_to(prefix) + refined, world, expanded)
        for gear in (-1, 1):
            for steering in STEERS:
                motion = Motion(gear * MOTION_LENGTH, steering)
                pose = _safe_end(node.pose, motion, world)
                if pose is None:
                    continue
                if abs(pose.tractor_x - goal.tractor_x) > 45 or abs(pose.tractor_y - goal.tractor_y) > 18:
                    continue
                cost = node.cost + MOTION_LENGTH + 0.12 * abs(steering) + (0.8 if direction == -gear else 0.0)
                key = _key(pose, gear)
                if cost >= costs.get(key, float("inf")):
                    continue
                costs[key] = cost
                priority = cost + 2.8 * _heuristic(pose, goal)
                heappush(queue, (priority, next(serial), _Node(pose, motion, node, cost)))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CHALLENGES)
    parser.add_argument("--output", type=Path, help="Write the path and motion segments to JSON")
    parser.add_argument("--max-nodes", type=int, default=30_000)
    args = parser.parse_args()
    if args.max_nodes < 0:
        parser.error("--max-nodes must be nonnegative")
    challenge = CHALLENGES[args.case]
    sim = TruckTrailerSimulator(challenge.scene)
    try:
        sim.reset(challenge.start)
        plan = plan_path(sim, max_nodes=args.max_nodes)
    finally:
        sim.close()
    if plan is None:
        parser.exit(2, f"No path found for {args.case} within the planner's search limits.\n")
    payload = json.dumps(asdict(plan), indent=2)
    if args.output:
        args.output.write_text(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
