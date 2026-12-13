"""Hybrid A* for a low-speed tractor and one on-axle passive trailer."""

import argparse
from bisect import bisect_left
from dataclasses import asdict, dataclass, replace
from heapq import heappop, heappush
from itertools import count
import json
from math import atan, ceil, copysign, cos, hypot, isfinite, pi, radians, sin, sqrt, tan
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from scipy.optimize import least_squares, root

from .challenges import ARTICULATION_LIMIT, CHALLENGES, Challenge, HEADING_TOLERANCE, POSITION_TOLERANCE
from .simulation import InitialState, STEERING_LIMIT, TruckTrailerSimulator


MOTION_LENGTH = 1.2
SAMPLE_SPACING = 0.15
CLEARANCE_MARGIN = 0.06
STEERS = tuple(STEERING_LIMIT * n / 3 for n in (-3, -2, -1, 0, 1, 2, 3))
XY_RESOLUTION = 0.55
YAW_RESOLUTION = radians(6)
TRAILER_YAW_RESOLUTION = radians(4)
GUIDANCE_RESOLUTION = 0.75
PLANNING_CASES = CHALLENGES | {
    "lot-inner": Challenge("lot-inner", "parking-lot", InitialState(6, 0)),
    "lot-north": Challenge("lot-north", "parking-lot", InitialState(24, 7.5)),
    "lot-south": Challenge("lot-south", "parking-lot", InitialState(24, -7.5)),
    "lot-parallel": Challenge("lot-parallel", "parking-lot", InitialState(17.9, 12.4, pi / 2, pi / 2)),
    "course-easy": Challenge("course-easy", "course-easy", InitialState(-10.5, 15.1, pi, pi)),
    "course-easy-aligned": Challenge("course-easy-aligned", "course-easy", InitialState(6, 0.22)),
    "course-medium": Challenge("course-medium", "course-medium", InitialState(17.9, 12.4, pi / 2, pi / 2)),
    "course-hard": Challenge("course-hard", "course-hard", InitialState(158.32337649086315, 15.0, 0.0, 0.02351357418295441)),
    "course-maneuver": Challenge("course-maneuver", "course-maneuver", InitialState(-6, 9.5)),
}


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
class SearchConfig:
    """Tunable parameters for the goal-to-start Hybrid A* search."""
    motion_length: float = 4.8
    steering_steps: int = 3  # steps on either side of zero (seven total)
    xy_resolution: float = XY_RESOLUTION
    tractor_yaw_resolution: float = YAW_RESOLUTION
    trailer_yaw_resolution: float = TRAILER_YAW_RESOLUTION
    heuristic_weight: float = 6.0
    preferred_clearance: float = 1.5
    clearance_weight: float = 0.0
    articulation_weight: float = 0.0
    optimize_quality: bool = False
    gear_change_penalty: float = 40.0
    steering_limit_rad: float = STEERING_LIMIT  # equivalent kinematic angle

    def __post_init__(self):
        values = (self.motion_length, self.xy_resolution, self.tractor_yaw_resolution,
                  self.trailer_yaw_resolution, self.heuristic_weight, self.preferred_clearance)
        if (not all(isfinite(v) and v > 0 for v in values) or self.steering_steps < 1
                or self.motion_length < SAMPLE_SPACING):
            raise ValueError("positive search parameters required; motion length must be at least 0.15 m")
        if not all(isfinite(v) and v >= 0 for v in (self.clearance_weight, self.articulation_weight, self.gear_change_penalty)):
            raise ValueError("quality weights and gear change penalty must be nonnegative")
        if not isfinite(self.steering_limit_rad) or not 0 < self.steering_limit_rad <= STEERING_LIMIT:
            raise ValueError("invalid planning steering limit")
        if self.optimize_quality and self.clearance_weight == self.articulation_weight == 0:
            raise ValueError("quality comparison requires a positive quality weight")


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
        self.bounds = sim.parking_bounds

    def is_clear(self, pose: Pose) -> bool:
        if abs(wrap(pose.tractor_heading - pose.trailer_heading)) > ARTICULATION_LIMIT:
            return False
        x, y = pose.tractor_x, pose.tractor_y
        if self.bounds:
            left, right, bottom, top = self.bounds
            if not (left < x < right and bottom < y < top):
                return False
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

    def clearance(self, pose: Pose, cap: float = float("inf")) -> float:
        """Conservative separation bound for the unpadded vehicle envelopes.

        For each rectangle pair, the largest separating-axis projection gap
        is a lower bound on Euclidean separation. Return the minimum over all
        pairs. The existing independent padded collision test remains mandatory.
        """
        best = cap
        for heading, shapes in ((pose.tractor_heading, self.tractor),
                                (pose.trailer_heading, (self.trailer,))):
            c, s = cos(heading), sin(heading)
            ac, a_s = abs(c), abs(s)
            for offset, hl, hw in shapes:
                x = pose.tractor_x + offset * c
                y = pose.tractor_y + offset * s
                ex, ey = hl * ac + hw * a_s, hl * a_s + hw * ac
                for ox, oy, hx, hy in self.obstacles:
                    dx, dy = ox - x, oy - y
                    gap = max(abs(dx) - ex - hx, abs(dy) - ey - hy)
                    if gap >= best:
                        continue
                    gap = max(gap, abs(dx*c + dy*s) - hl - hx*ac - hy*a_s,
                              abs(-dx*s + dy*c) - hw - hx*a_s - hy*ac)
                    if gap < best:
                        best = max(0.0, gap)
                        if best == 0:
                            return best
        return best


def _quality_density(pose: Pose, world: PlanningMap, config: SearchConfig) -> float:
    cost = 0.0
    if config.clearance_weight:
        clearance = world.clearance(pose, config.preferred_clearance)
        deficit = (config.preferred_clearance - clearance) / config.preferred_clearance
        cost += config.clearance_weight * deficit ** 2
    if config.articulation_weight:
        beta = abs(wrap(pose.tractor_heading - pose.trailer_heading))
        cost += config.articulation_weight * (beta / ARTICULATION_LIMIT) ** 2
    return cost


def _quality_end(pose: Pose, motion: Motion, world: PlanningMap,
                 config: SearchConfig) -> tuple[Pose | None, float]:
    """Check all motion samples and integrate the soft quality cost."""
    penalty = 0.0
    for pose, ds in _samples(pose, motion, world):
        if not world.is_clear(pose):
            return None, 0.0
        penalty += ds * _quality_density(pose, world, config)
    return pose, penalty


def path_quality(plan: Plan, world: PlanningMap, config: SearchConfig) -> dict:
    """Distance-weighted path metrics, measured on stored geometric samples."""
    clearances, betas, distances = [], [], []
    penalty = 0.0
    for i, point in enumerate(plan.points):
        pose = Pose(point.tractor_x, point.tractor_y, point.tractor_heading, point.trailer_heading)
        ds = point.s_m - plan.points[i-1].s_m if i else 0.0
        clearance = world.clearance(pose)
        clearances.append(clearance)
        betas.append(abs(wrap(pose.tractor_heading - pose.trailer_heading)))
        distances.append(ds)
        penalty += ds * (config.clearance_weight * max(0.0, 1 - clearance / config.preferred_clearance)**2
                         + config.articulation_weight * (betas[-1] / ARTICULATION_LIMIT)**2)
    length = plan.length_m
    steering_cost = 0.12 * sum(abs(m.steering_rad) for m in plan.motions)
    gear_changes = sum(a.distance_m*b.distance_m < 0 for a,b in zip(plan.motions, plan.motions[1:]))
    return {
        "gear_changes": gear_changes,
        "gear_change_cost": config.gear_change_penalty * gear_changes,
        "min_planned_clearance_m": min(clearances),
        "mean_planned_clearance_m": sum(c*ds for c, ds in zip(clearances, distances)) / length if length else clearances[0],
        "below_preferred_clearance_m": sum(ds for c, ds in zip(clearances, distances) if c < config.preferred_clearance),
        "peak_articulation_rad": max(betas),
        "quality_objective": length + steering_cost + penalty + config.gear_change_penalty * gear_changes,
        "steering_variation_rad": sum(abs(b.steering_rad - a.steering_rad)
                                      for a, b in zip(plan.motions, plan.motions[1:])),
    }


class _YardGuidance:
    """A two-dimensional distance field used to guide the articulated search."""

    def __init__(self, world: PlanningMap, goal: Pose):
        left, right, bottom, top = world.bounds
        self.origin = (left, bottom)
        x = np.arange(left, right, GUIDANCE_RESOLUTION)
        y = np.arange(bottom, top, GUIDANCE_RESOLUTION)
        blocked = np.zeros((len(y), len(x)), dtype=bool)
        for ox, oy, half_x, half_y in world.obstacles:
            blocked |= ((abs(x[None, :] - ox) <= half_x + 1.2)
                        & (abs(y[:, None] - oy) <= half_y + 1.2))
        self.costs = self._distance_field(blocked, goal.tractor_x, goal.tractor_y)
        self.trailer_costs = self._distance_field(blocked, *goal.trailer_xy(world.hitch_length))
        self.hitch_length = world.hitch_length

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        left, bottom = self.origin
        return round((y - bottom) / GUIDANCE_RESOLUTION), round((x - left) / GUIDANCE_RESOLUTION)

    def _distance_field(self, blocked: np.ndarray, x: float, y: float) -> np.ndarray:
        rows, columns = blocked.shape
        start = self._cell(x, y)
        costs = np.full_like(blocked, float("inf"), dtype=float)
        if blocked[start]:
            return costs
        costs[start] = 0.0
        queue = [(0.0, *start)]
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        while queue:
            cost, row, col = heappop(queue)
            if cost > costs[row, col]:
                continue
            for dy, dx in moves:
                r, c = row + dy, col + dx
                if not (0 <= r < rows and 0 <= c < columns) or blocked[r, c]:
                    continue
                if dx and dy and (blocked[row, c] or blocked[r, col]):
                    continue
                revised = cost + GUIDANCE_RESOLUTION * (sqrt(2) if dx and dy else 1)
                if revised < costs[r, c]:
                    costs[r, c] = revised
                    heappush(queue, (revised, r, c))
        return costs

    def estimate(self, pose: Pose, goal: Pose) -> float:
        base = hypot(pose.tractor_x - goal.tractor_x, pose.tractor_y - goal.tractor_y)
        distances = [base]
        for costs, (x, y) in (
            (self.costs, (pose.tractor_x, pose.tractor_y)),
            (self.trailer_costs, pose.trailer_xy(self.hitch_length)),
        ):
            row, col = self._cell(x, y)
            if 0 <= row < costs.shape[0] and 0 <= col < costs.shape[1] and isfinite(costs[row, col]):
                distances.append(float(costs[row, col]))
        alignment = abs(wrap(pose.tractor_heading - goal.tractor_heading))
        trailer_alignment = abs(wrap(pose.trailer_heading - goal.trailer_heading))
        return max(distances) + min(1.0, 8.0 / max(base, 0.1)) * (2.9 * alignment + 4.3 * trailer_alignment)


def _advance(pose: Pose, distance: float, curvature: float, hitch_length: float) -> Pose:
    heading = pose.tractor_heading
    trailer = pose.trailer_heading
    half_turn = distance * curvature / 2
    mid_heading = heading + half_turn
    travel = distance * (sin(half_turn) / half_turn) if half_turn else distance
    # Implicit midpoint keeps this integration reversible when a departure is
    # used backward as a parking route.
    next_trailer = trailer
    for _ in range(5):
        next_trailer = trailer + distance * sin(mid_heading - (trailer + next_trailer) / 2) / hitch_length
    return Pose(
        pose.tractor_x + travel * cos(mid_heading),
        pose.tractor_y + travel * sin(mid_heading),
        wrap(heading + 2 * half_turn),
        wrap(next_trailer),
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


def _split_motion(distance: float, steering: float) -> list[Motion]:
    if distance < 0.12:
        return []
    segments = ceil(distance / 2.5)
    return [Motion(distance / segments, steering)] * segments


def _aisle_connector(start: Pose, goal: Pose, world: PlanningMap) -> list[Motion] | None:
    """Try reverse lane changes derived from the start and docking-axis offset."""
    dx, dy = start.tractor_x - goal.tractor_x, start.tractor_y - goal.tractor_y
    yaw = goal.tractor_heading
    along = dx * cos(yaw) + dy * sin(yaw)
    lateral = -dx * sin(yaw) + dy * cos(yaw)
    if along <= 12.0 or abs(lateral) < 1.0:
        return None
    for radius_factor in (1.025, 1.36):
        radius = radius_factor * world.wheelbase / tan(STEERING_LIMIT)
        steering = copysign(atan(world.wheelbase / radius), lateral)
        for degrees in (35, 45, 25):
            angle = radians(degrees)
            diagonal = (abs(lateral) - 2 * radius * (1 - cos(angle))) / sin(angle)
            if diagonal < 0:
                continue
            advance = 2 * radius * sin(angle) + diagonal * cos(angle)
            for lead in (7.0, 10.0, 4.0, 13.0):
                tail = along - lead - advance
                if tail < 0.5:
                    continue
                departure = (
                    _split_motion(lead, 0.0)
                    + _split_motion(radius * angle, steering)
                    + _split_motion(diagonal, 0.0)
                    + _split_motion(radius * angle, -steering)
                    + _split_motion(tail, 0.0)
                )
                if _path(goal, departure, world, 0) is None:
                    continue
                incoming = [Motion(-motion.distance_m, motion.steering_rad) for motion in reversed(departure)]
                refined = _refine(start, incoming, goal, world)
                if refined:
                    return refined
    return None


def _parallel_connector(start: Pose, goal: Pose, world: PlanningMap) -> list[Motion] | None:
    """Fit a forward departure via the south aisle, then reverse it."""
    if (
        abs(wrap(start.tractor_heading - pi / 2)) > radians(5)
        or abs(wrap(start.trailer_heading - pi / 2)) > radians(5)
        or abs(goal.tractor_heading) > 1e-6
        or start.tractor_y < 8
    ):
        return None
    radius, offset, lead = 6.4, 9.0, 7.0
    angle = radians(35)
    diagonal = (offset - 2 * radius * (1 - cos(angle))) / sin(angle)
    aisle_end = goal.tractor_x + lead + 2 * radius * sin(angle) + diagonal * cos(angle)
    bend, bend_back, oversteer = 9.0, 6.35, radians(130)
    bend_end_y = goal.tractor_y - offset + bend - (bend + bend_back) * cos(oversteer)
    steer = atan(world.wheelbase / radius)
    south_aisle = (
        _split_motion(lead, 0.0)
        + _split_motion(radius * angle, -steer)
        + _split_motion(diagonal, 0.0)
        + _split_motion(radius * angle, steer)
        + _split_motion(12.5 - aisle_end, 0.0)
    )
    turn = _split_motion(bend * oversteer, atan(world.wheelbase / bend))
    seed = (
        south_aisle
        + turn
        + _split_motion(bend_back * (oversteer - pi / 2), -atan(world.wheelbase / bend_back))
        + _split_motion(start.tractor_y - bend_end_y, 0.0)
    )
    initial = np.array([(motion.distance_m, motion.steering_rad) for motion in seed]).ravel()
    # Fit the approach length, bend curvature, and final segment to the exact start pose.
    adjustable = [0, 2 * (len(south_aisle) + len(turn) // 2) + 1, len(initial) - 2, len(initial) - 1]

    def decode(params):
        return [Motion(float(distance), float(steering)) for distance, steering in params.reshape(-1, 2)]

    def expand(values):
        params = initial.copy()
        params[adjustable] = values
        return params

    def residual(values):
        pose = goal
        for motion in decode(expand(values)):
            for sample, _ in _samples(pose, motion, world):
                pose = sample
        return (
            pose.tractor_x - start.tractor_x, pose.tractor_y - start.tractor_y,
            4 * wrap(pose.tractor_heading - start.tractor_heading),
            4 * wrap(pose.trailer_heading - start.trailer_heading),
        )

    fit = root(residual, initial[adjustable], tol=1e-10)
    departure = decode(expand(fit.x))
    if not fit.success or any(move.distance_m < 0.12 or abs(move.steering_rad) > STEERING_LIMIT for move in departure):
        return None
    incoming = [Motion(-move.distance_m, move.steering_rad) for move in reversed(departure)]
    candidate = _path(start, incoming, world, 0)
    if candidate is None:
        return None
    ending = candidate.points[-1]
    final = Pose(ending.tractor_x, ending.tractor_y, ending.tractor_heading, ending.trailer_heading)
    position, angle = _end_errors(final, goal, world)
    return incoming if position <= POSITION_TOLERANCE and angle <= HEADING_TOLERANCE else None


def _turnaround_connector(start: Pose, goal: Pose, world: PlanningMap) -> list[Motion] | None:
    """Fit a countersteered U-turn from the bay, then reverse the departure."""
    heading = wrap(start.tractor_heading - goal.tractor_heading)
    if (abs(abs(heading) - pi) > 1e-6
            or abs(wrap(start.trailer_heading - start.tractor_heading)) > radians(5)):
        return None
    dx, dy = start.tractor_x - goal.tractor_x, start.tractor_y - goal.tractor_y
    along = dx * cos(goal.tractor_heading) + dy * sin(goal.tractor_heading)
    lateral = -dx * sin(goal.tractor_heading) + dy * cos(goal.tractor_heading)
    if abs(lateral) < 8.0:
        return None
    side = copysign(1.0, lateral)
    minimum_radius = world.wheelbase / tan(STEERING_LIMIT)
    for counter_radius in (minimum_radius * 1.045, 8.0, 10.0):
        def decode(params):
            lead, radius, overshoot = params
            return [
                Motion(float(lead), 0.0),
                Motion(float(radius * (pi + overshoot)), side * atan(world.wheelbase / radius)),
                Motion(float(counter_radius * overshoot), -side * atan(world.wheelbase / counter_radius)),
            ]

        def residual(params):
            pose = goal
            for motion in decode(params):
                for pose, _ in _samples(pose, motion, world):
                    pass
            return (pose.tractor_x - start.tractor_x,
                    pose.tractor_y - start.tractor_y,
                    8 * wrap(pose.trailer_heading - start.trailer_heading))

        radius_guess = max(minimum_radius + 0.5, abs(lateral) / 2 + 2)
        lead_guess = max(0.25, along + (radius_guess + counter_radius) * sin(0.7))
        fit = least_squares(residual, [lead_guess, radius_guess, 0.7],
                            bounds=([0.12, minimum_radius, 0.05], [max(lead_guess + 20, 80),
                                                                  max(radius_guess + 20, 40), 1.6]),
                            max_nfev=80, ftol=1e-12, xtol=1e-12, gtol=1e-12)
        if not fit.success or max(abs(v) for v in residual(fit.x)) > 1e-7:
            continue
        departure = decode(fit.x)
        if _path(goal, departure, world, 0) is None:
            continue
        incoming = [Motion(-m.distance_m, m.steering_rad) for m in reversed(departure)]
        candidate = _path(start, incoming, world, 0)
        if candidate is None:
            continue
        last = candidate.points[-1]
        final = Pose(last.tractor_x, last.tractor_y, last.tractor_heading, last.trailer_heading)
        position, yaw = _end_errors(final, goal, world)
        if position <= POSITION_TOLERANCE and yaw <= HEADING_TOLERANCE:
            return incoming
    return None


def _departure_key(pose: Pose, config: SearchConfig) -> tuple[int, ...]:
    # The departure search uses one gear. Preserve both heading coordinates.
    return (round(pose.tractor_x / config.xy_resolution),
            round(pose.tractor_y / config.xy_resolution),
            round(pose.tractor_heading / config.tractor_yaw_resolution),
            round(pose.trailer_heading / config.trailer_yaw_resolution))


def _departure_refine(prefix: Pose, seed: list[Motion], target: Pose,
                      world: PlanningMap, steering_limit: float = STEERING_LIMIT) -> list[Motion] | None:
    """Refine only the searched suffix; fit the full four-dimensional endpoint."""
    directions = np.sign([m.distance_m for m in seed])
    initial = np.array([[abs(m.distance_m), m.steering_rad] for m in seed]).ravel()
    lower = [0.15, -steering_limit] * len(seed)
    upper = np.column_stack((np.maximum(3.0, initial[::2] + 1.4),
                             np.full(len(seed), steering_limit))).ravel()

    def decode(params):
        return [Motion(float(sign * d), float(a)) for sign, (d, a) in zip(directions, params.reshape(-1, 2))]

    def residual(params):
        pose = prefix
        for motion in decode(params):
            for pose, _ in _samples(pose, motion, world):
                pass
        return np.array([pose.tractor_x - target.tractor_x,
                         pose.tractor_y - target.tractor_y,
                         4 * wrap(pose.tractor_heading - target.tractor_heading),
                         8 * wrap(pose.trailer_heading - target.trailer_heading)])

    fit = least_squares(residual, initial, bounds=(lower, upper), max_nfev=55,
                        gtol=1e-10, ftol=1e-10, xtol=1e-10)
    if np.max(np.abs(residual(fit.x))) > 1e-6:
        return None
    refined = decode(fit.x)
    pose = prefix
    for motion in refined:
        pose = _safe_end(pose, motion, world)
        if pose is None:
            return None
    return refined


def _reverse_path(departure: Plan) -> Plan:
    """Recover the time reversal of validated samples without reintegrating."""
    points = []
    for index in range(len(departure.points) - 1, -1, -1):
        first = index == len(departure.points) - 1
        points.append(replace(
            departure.points[index],
            s_m=departure.length_m - departure.points[index].s_m,
            direction=0 if first else -departure.points[index + 1].direction,
            steering_rad=0.0 if first else departure.points[index + 1].steering_rad,
        ))
    motions = [Motion(-m.distance_m, m.steering_rad) for m in reversed(departure.motions)]
    return Plan(points, motions, departure.length_m, departure.expanded_nodes)


def _departure_search(dock: Pose, start: Pose, world: PlanningMap, max_nodes: int,
                      config: SearchConfig, *, mixed: bool = False) -> tuple[Plan | None, int]:
    """Search from the dock, then reverse the sampled articulated route.

    The optional mixed mode expands both gears and keeps gear in the state key.

    This searches generic constant-steering primitives rather than using
    any of the predefined geometric maneuver connectors.
    """
    if max_nodes == 0:
        return None, 0
    guidance = _YardGuidance(world, start)

    def heuristic(pose):
        distance = hypot(pose.tractor_x - start.tractor_x,
                         pose.tractor_y - start.tractor_y)
        alignment = abs(wrap(pose.tractor_heading - start.tractor_heading))
        articulation = abs(wrap(pose.tractor_heading - pose.trailer_heading))
        return (guidance.estimate(pose, start) + 1.5 * articulation
                + (4.0 * alignment if distance < 20.0 else 0.0))

    root = _Node(dock, None, None, 0.0)
    serial = count()
    queue = [(heuristic(dock), next(serial), root)]
    def key(pose, gear):
        base = _departure_key(pose, config)
        return (*base, gear) if mixed else base

    costs = {key(dock, 0): 0.0}
    steers = tuple(config.steering_limit_rad * n / config.steering_steps
                   for n in range(-config.steering_steps, config.steering_steps + 1))
    expanded, refinements = 0, 0
    while queue and expanded < max_nodes:
        _, _, node = heappop(queue)
        gear = 0 if node.motion is None else (1 if node.motion.distance_m > 0 else -1)
        if node.cost > costs[key(node.pose, gear)]:
            continue
        expanded += 1
        if _heuristic(node.pose, start) < (6.0 if mixed else 7.0) and node.motion and refinements < (150 if mixed else 250):
            refinements += 1
            prefix, tail = node, []
            for _ in range(9):
                if prefix.parent is None:
                    break
                tail.append(prefix.motion)
                prefix = prefix.parent
            if len(tail) >= 3:
                refined = _departure_refine(prefix.pose, tail[::-1], start, world, config.steering_limit_rad)
                if refined:
                    path = _path(dock, _motions_to(prefix) + refined, world, expanded)
                    if path is not None:
                        return _reverse_path(path), expanded
        for direction in ((1, -1) if mixed else (1,)):
            for steering in steers:
                motion = Motion(direction * config.motion_length, steering)
                if config.clearance_weight or config.articulation_weight:
                    pose, penalty = _quality_end(node.pose, motion, world, config)
                else:
                    pose, penalty = _safe_end(node.pose, motion, world), 0.0
                if pose is None:
                    continue
                cost = node.cost + config.motion_length + 0.12 * abs(steering) + penalty
                if mixed:
                    cost += (config.gear_change_penalty if gear == -direction else 0.0) + (0.1 * config.motion_length if direction < 0 else 0.0)
                state_key = key(pose, direction)
                if cost >= costs.get(state_key, float("inf")):
                    continue
                costs[state_key] = cost
                priority = cost + config.heuristic_weight * heuristic(pose)
                heappush(queue, (priority, next(serial), _Node(pose, motion, node, cost)))
    return None, expanded


def _quality_search(dock: Pose, start: Pose, world: PlanningMap, max_nodes: int,
                    config: SearchConfig) -> tuple[Plan | None, int]:
    """Compare baseline, moderate and full soft-cost searches on a common objective.

    The total node budget is shared. Return the lowest-cost candidate whose
    sampled minimum clearance is no smaller than the baseline's, if present.
    Every candidate is independently fitted to the same exact endpoint.
    """
    if max_nodes == 0:
        return None, 0
    profiles = (
        replace(config, clearance_weight=0.0, articulation_weight=0.0, optimize_quality=False),
        replace(config, clearance_weight=0.6 * config.clearance_weight,
                articulation_weight=0.8 * config.articulation_weight,
                preferred_clearance=0.8 * config.preferred_clearance, optimize_quality=False),
        replace(config, optimize_quality=False),
    )
    candidates = []
    expanded = 0
    baseline_clearance = None
    for index, profile in enumerate(profiles):
        remaining = max_nodes - expanded
        if remaining <= 0:
            break
        # Bound the exploratory trials, leaving the remaining budget for a
        # normal search if none of the short trials produces a feasible route.
        budget = min(1000, max(1, remaining // (len(profiles) - index)))
        plan, count = _departure_search(dock, start, world, budget, profile)
        expanded += count
        if plan is None:
            continue
        metrics = path_quality(plan, world, config)
        if index == 0:
            baseline_clearance = metrics["min_planned_clearance_m"]
        candidates.append((metrics, plan))
    if not candidates and expanded < max_nodes:
        plan, count = _departure_search(dock, start, world, max_nodes - expanded, profiles[-1])
        expanded += count
        if plan is not None:
            candidates.append((path_quality(plan, world, config), plan))
    if not candidates:
        return None, expanded
    eligible = [(m, p) for m, p in candidates
                if baseline_clearance is None or m["min_planned_clearance_m"] >= baseline_clearance - 1e-9]
    _, best = min(eligible, key=lambda item: item[0]["quality_objective"])
    return replace(best, expanded_nodes=expanded), expanded


def plan_path(sim: TruckTrailerSimulator, *, max_nodes: int = 30_000, search_only: bool = False,
              search_strategy: str = "auto", search_config: SearchConfig | None = None,
              legacy_motion_length: float = MOTION_LENGTH) -> Plan | None:
    """Plan from the current pose to the scene's static trailer-axle target."""
    if not isfinite(legacy_motion_length) or legacy_motion_length < SAMPLE_SPACING:
        raise ValueError("legacy motion length must be at least 0.15 m")
    if search_strategy not in ("auto", "legacy", "departure", "mixed"):
        raise ValueError("unknown search strategy")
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

    if search_config is not None and search_config.steering_limit_rad < STEERING_LIMIT:
        if not world.bounds or search_strategy == "legacy":
            raise ValueError("reduced steering bound requires bounded departure or mixed search")
        search_only = True
        if search_strategy == "auto":
            search_strategy = "departure"

    quality_requested = search_config is not None and (
        search_config.optimize_quality or search_config.clearance_weight or search_config.articulation_weight)
    if quality_requested:
        if not world.bounds or search_strategy == "legacy":
            raise ValueError("quality costs require departure search on a bounded map")
        search_only = True
        if search_strategy != "mixed":
            search_strategy = "departure"

    distance = hypot(start.tractor_x - goal.tractor_x, start.tractor_y - goal.tractor_y)
    if not search_only and distance <= 12:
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

    if not search_only and world.bounds:
        connector = (_turnaround_connector(start, goal, world)
                     or _parallel_connector(start, goal, world)
                     or _aisle_connector(start, goal, world))
        if connector:
            return _path(start, connector, world, 0)
    expanded = 0
    if world.bounds and search_strategy != "legacy":
        budget = max_nodes if search_strategy in ("departure", "mixed") else (max_nodes * 4 + 4) // 5
        config = search_config or SearchConfig()
        if search_strategy == "mixed":
            if config.optimize_quality:
                raise ValueError("quality portfolio currently supports forward-only departure search")
            plan, expanded = _departure_search(goal, start, world, budget, config, mixed=True)
        else:
            search = _quality_search if config.optimize_quality else _departure_search
            plan, expanded = search(goal, start, world, budget, config)
        if plan is not None or search_strategy in ("departure", "mixed"):
            return plan
    elif search_strategy in ("departure", "mixed"):
        raise ValueError("departure search needs a bounded map")
    result = _search(start, goal, world, max_nodes - expanded, motion_length=legacy_motion_length)
    return _path(start, result[0], world, result[1] + expanded) if result else None


def _search(start: Pose, goal: Pose, world: PlanningMap, max_nodes: int, *,
            motion_length: float = MOTION_LENGTH) -> tuple[list[Motion], int] | None:
    root = _Node(start, None, None, 0.0)
    guidance = _YardGuidance(world, goal) if world.bounds else None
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
                        return _motions_to(prefix) + refined, expanded
        for gear in (-1, 1):
            for steering in STEERS:
                motion = Motion(gear * motion_length, steering)
                pose = _safe_end(node.pose, motion, world)
                if pose is None:
                    continue
                if not world.bounds and (
                    abs(pose.tractor_x - goal.tractor_x) > 45 or abs(pose.tractor_y - goal.tractor_y) > 18
                ):
                    continue
                cost = node.cost + motion_length + 0.12 * abs(steering) + (0.8 if direction == -gear else 0.0)
                key = _key(pose, gear)
                if cost >= costs.get(key, float("inf")):
                    continue
                costs[key] = cost
                estimate = guidance.estimate(pose, goal) if guidance else _heuristic(pose, goal)
                priority = cost + (4.0 if guidance else 2.8) * estimate
                heappush(queue, (priority, next(serial), _Node(pose, motion, node, cost)))
    return None

def _preview(sim: TruckTrailerSimulator, plan: Plan) -> None:
    import mujoco.viewer

    distances = [point.s_m for point in plan.points]
    print("Reference-pose preview. Press Control-C or close the viewer to exit.", flush=True)
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        if sim.parking_bounds:
            left, right, bottom, top = sim.parking_bounds
            with viewer.lock():
                viewer.cam.lookat[:] = ((left + right) / 2, (bottom + top) / 2, 0)
                viewer.cam.azimuth = 90
                viewer.cam.elevation = -70
                viewer.cam.distance = 1.25 * max(right - left, top - bottom)
        start = monotonic()
        previous = -1
        while viewer.is_running():
            index = bisect_left(distances, min(distances[-1], 4.0 * (monotonic() - start)))
            if index != previous:
                point = plan.points[index]
                with viewer.lock():
                    sim.reset(InitialState(
                        point.tractor_x, point.tractor_y, point.tractor_heading, point.trailer_heading,
                    ))
                previous = index
            viewer.sync()
            sleep(0.02)


def add_search_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--search-strategy", choices=("auto", "legacy", "departure", "mixed"), default="auto",
                        help="Departure searches forward from the dock; mixed also expands reverse; legacy searches directly")
    parser.add_argument("--motion-length", type=float, default=4.8, help="Departure primitive length in meters")
    parser.add_argument("--legacy-motion-length", type=float, default=MOTION_LENGTH,
                        help="Direct search primitive length for controlled comparisons")
    parser.add_argument("--steering-limit-deg", type=float, default=30.,
                        help="Limit equivalent kinematic steering for departure or mixed search")
    parser.add_argument("--steering-steps", type=int, default=3, help="Steering samples on each side of zero")
    parser.add_argument("--xy-resolution", type=float, default=XY_RESOLUTION)
    parser.add_argument("--tractor-yaw-resolution", type=float, default=6.0, help="Heading bin width in degrees")
    parser.add_argument("--trailer-yaw-resolution", type=float, default=4.0, help="Heading bin width in degrees")
    parser.add_argument("--heuristic-weight", type=float, default=6.0)
    parser.add_argument("--gear-change-penalty", type=float, default=40.0,
                        help="Mixed search cost per change in direction, in equivalent meters")
    parser.add_argument("--quality", action="store_true", help="Compare baseline and two quality-cost searches")
    parser.add_argument("--preferred-clearance", type=float, default=None,
                        help="Soft clearance target in meters")
    parser.add_argument("--clearance-weight", type=float, default=None,
                        help="Penalty per meter for moving close to obstacles")
    parser.add_argument("--articulation-weight", type=float, default=None,
                        help="Penalty per meter for high articulation")


def config_from_args(args) -> SearchConfig:
    if not isfinite(args.legacy_motion_length) or args.legacy_motion_length < SAMPLE_SPACING:
        raise ValueError("legacy motion length must be at least 0.15 m")
    return SearchConfig(args.motion_length, args.steering_steps, args.xy_resolution,
                        radians(args.tractor_yaw_resolution), radians(args.trailer_yaw_resolution),
                        args.heuristic_weight,
                        args.preferred_clearance if args.preferred_clearance is not None else (2.5 if args.quality else 1.5),
                        args.clearance_weight if args.clearance_weight is not None else (10.0 if args.quality else 0.0),
                        args.articulation_weight if args.articulation_weight is not None else (1.0 if args.quality else 0.0),
                        args.quality, args.gear_change_penalty, radians(args.steering_limit_deg))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PLANNING_CASES)
    parser.add_argument("--output", type=Path, help="Write the path and motion segments to JSON")
    parser.add_argument("--preview", action="store_true", help="Play the reference poses in MuJoCo")
    parser.add_argument("--max-nodes", type=int, default=30_000)
    parser.add_argument("--search-only", action="store_true", help="Skip the initial geometric connectors and test Hybrid A*")
    add_search_arguments(parser)
    parser.add_argument("--lqr", action="store_true",
                        help="Drive the plan in MuJoCo with the LQR path follower (with --preview: in the viewer)")
    parser.add_argument("--playback-rate", type=float, default=1.0, help="LQR viewer speed, 0 for uncapped")
    args = parser.parse_args()
    if args.max_nodes < 0:
        parser.error("--max-nodes must be nonnegative")
    if not isfinite(args.playback_rate) or args.playback_rate < 0:
        parser.error("--playback-rate must be finite and nonnegative")
    try:
        config = config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    challenge = PLANNING_CASES[args.case]
    sim = TruckTrailerSimulator(challenge.scene)
    try:
        sim.reset(challenge.start)
        plan = plan_path(sim, max_nodes=args.max_nodes, search_only=args.search_only,
                         search_strategy=args.search_strategy, search_config=config,
                         legacy_motion_length=args.legacy_motion_length)
        if plan is None:
            parser.exit(2, f"No path found for {args.case} within the planner's search limits.\n")
        payload = json.dumps(asdict(plan), indent=2)
        if args.output:
            args.output.write_text(payload + "\n")
        elif not args.preview and not args.lqr:
            print(payload)
        if args.lqr:
            from .planned_paths import drive_plan  # imported here: it depends on this module
            result = drive_plan(sim, plan, viewer=args.preview, playback_rate=args.playback_rate)
            print(json.dumps({"case": args.case, **result}, indent=2))
        elif args.preview:
            try:
                _preview(sim, plan)
            except KeyboardInterrupt:
                pass
    finally:
        sim.close()


if __name__ == "__main__":
    main()
