"""Spatial steering and speed-envelope generation, separate from feedback control.

The output has no timestamps or prescribed speed. A controller chooses velocity
within the envelope and honors the required stops at changes of gear or
stationary steering transitions.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from math import ceil, cos, hypot, isfinite, radians, sin, sqrt, tan
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .planning import (Motion, PathPoint, Plan, PlanningMap, Pose, PLANNING_CASES,
                       SAMPLE_SPACING, _advance, _preview, add_search_arguments,
                       config_from_args, plan_path, wrap)
from .simulation import (InitialState, STEERING_LIMIT, STEERING_RATE,
                         TruckTrailerSimulator, VELOCITY_LIMITS)


@dataclass(frozen=True)
class EnvelopeConfig:
    blend_m: float = 0.8
    forward_limit_mps: float = VELOCITY_LIMITS[1]
    reverse_limit_mps: float = -VELOCITY_LIMITS[0]
    acceleration_mps2: float = 0.4
    braking_mps2: float = 0.5
    lateral_acceleration_mps2: float = 0.5
    steering_rate_radps: float = STEERING_RATE
    reverse_acceleration_mps2: float = 0.25
    brake_build_up_s: float = 0.4
    steering_limit_rad: float = STEERING_LIMIT # equivalent kinematic angle

    def __post_init__(self):
        if (not all(isfinite(v) and v > 0 for k,v in asdict(self).items() if k != "brake_build_up_s")
                or not isfinite(self.brake_build_up_s) or self.brake_build_up_s < 0):
            raise ValueError("envelope parameters must be finite and positive")
        if (self.forward_limit_mps > VELOCITY_LIMITS[1] or
                self.reverse_limit_mps > -VELOCITY_LIMITS[0] or
                self.steering_rate_radps > STEERING_RATE + 1e-12 or
                self.steering_limit_rad > STEERING_LIMIT + 1e-12):
            raise ValueError("envelope exceeds simulator speed or steering-rate limits")


@dataclass(frozen=True)
class ReferencePoint:
    s_m: float
    tractor_x: float
    tractor_y: float
    tractor_heading: float
    trailer_x: float
    trailer_y: float
    trailer_heading: float
    steering_rad: float
    speed_limit_mps: float  # magnitude; segment direction supplies the sign


@dataclass(frozen=True)
class ReferenceSegment:
    direction: int
    method: str
    points: list[ReferencePoint]


@dataclass(frozen=True)
class RequiredStop:
    s_m: float
    reason: str
    steering_before_rad: float
    steering_after_rad: float
    minimum_steering_time_s: float


@dataclass(frozen=True)
class SpatialTrajectory:
    segments: list[ReferenceSegment]
    required_stops: list[RequiredStop]
    length_m: float
    original_length_m: float
    moving_blends: int
    stationary_transitions: int
    minimum_clearance_m: float | None
    limits: EnvelopeConfig


def _pose(point):
    return Pose(point.tractor_x, point.tractor_y, point.tractor_heading, point.trailer_heading)


def _gear_runs(plan):
    """Use the controls of each ending interval to split at gear changes."""
    start = 0
    for i in range(1, len(plan.points)):
        if i == len(plan.points) - 1 or plan.points[i+1].direction != plan.points[i].direction:
            yield plan.points[start:i+1], plan.points[i].direction
            start = i


def _blocks(points):
    groups = []
    for a, b in zip(points, points[1:]):
        ds = b.s_m - a.s_m
        if ds <= 0:
            raise ValueError("plan points must have increasing distance")
        steer = b.steering_rad
        if groups and abs(groups[-1][1] - steer) < 1e-10:
            groups[-1] = (groups[-1][0] + ds, steer)
        else:
            groups.append((ds, steer))
    return groups


def _ramp_samples(anchor, lengths, steers, blend, world, counts=None):
    """Integrate a piecewise-linear steering profile in forward distance."""
    ends = np.r_[0.0, np.cumsum(lengths)]
    knots = [(0., float(steers[0]))]
    for i in range(len(steers)-1):
        half = min(blend/2, .4*lengths[i], .4*lengths[i+1])
        knots.extend([(ends[i+1]-half, float(steers[i])),
                      (ends[i+1]+half, float(steers[i+1]))])
    knots.append((ends[-1], float(steers[-1])))
    pose = anchor
    samples = [(0., pose, knots[0][1])]
    for index, ((a, da), (b, db)) in enumerate(zip(knots, knots[1:])):
        if b-a < 1e-10:
            continue
        n = int(counts[index]) if counts is not None else max(1, ceil((b-a)/SAMPLE_SPACING))
        ds = (b-a)/n
        for i in range(n):
            middle = da+(db-da)*(i+.5)/n
            pose = _advance(pose, ds, tan(middle)/world.wheelbase, world.hitch_length)
            samples.append((a+(i+1)*ds, pose, da+(db-da)*(i+1)/n))
    return samples


def _smoothed_run(points, direction, world, config):
    """Fit a whole gear run in the stable forward integration direction."""
    blocks = _blocks(points)
    if len(blocks) < 2:
        return None
    # For a reverse driving run, solve from its end and reverse the result.
    # No unstable long reverse integration is needed.
    anchor = _pose(points[0] if direction > 0 else points[-1])
    target = _pose(points[-1] if direction > 0 else points[0])
    if direction < 0:
        blocks = blocks[::-1]
    lengths = np.array([b[0] for b in blocks])
    steers = np.array([b[1] for b in blocks])
    count = len(blocks)
    # Small distributed adjustments; preserve the rest of the searched controls.
    selected = np.unique(np.r_[np.linspace(0, count-1, min(count, 6), dtype=int),
                               np.arange(max(0, count-4), count)])
    initial = np.r_[lengths[selected], steers[selected]]
    length_room = np.minimum(.65, .2*lengths[selected])
    steer_room = radians(7)
    lower = np.r_[np.maximum(.05, lengths[selected]-length_room),
                  np.maximum(-config.steering_limit_rad, steers[selected]-steer_room)]
    upper = np.r_[lengths[selected]+length_room,
                  np.minimum(config.steering_limit_rad, steers[selected]+steer_room)]

    def decode(values):
        ds, angles = lengths.copy(), steers.copy()
        ds[selected], angles[selected] = np.split(values, 2)
        return ds, angles

    original_clearance = min(world.clearance(_pose(p)) for p in points)
    upper_lengths = lengths.copy()
    upper_lengths[selected] += length_room
    for blend in (config.blend_m, config.blend_m/2, config.blend_m/4):
        # Fixed subdivisions make the numerical endpoint differentiable as
        # the optimizer varies lengths. Counts cover each interval's upper bound.
        counts = [max(1, ceil(upper_lengths[i//2]/SAMPLE_SPACING))
                  if i % 2 == 0 else max(1, ceil(blend/SAMPLE_SPACING))
                  for i in range(2*count-1)]
        def endpoint(values):
            ds, angles = decode(values)
            end = _ramp_samples(anchor, ds, angles, blend, world, counts)[-1][1]
            return np.array([end.tractor_x-target.tractor_x, end.tractor_y-target.tractor_y,
                             4*wrap(end.tractor_heading-target.tractor_heading),
                             8*wrap(end.trailer_heading-target.trailer_heading)])

        fit = least_squares(endpoint, initial, bounds=(lower, upper), method="dogbox", max_nfev=75,
                            ftol=1e-10, xtol=1e-10, gtol=1e-10)
        if np.max(np.abs(endpoint(fit.x))) > 1e-6:
            continue
        samples = _ramp_samples(anchor, *decode(fit.x), blend, world, counts)
        if any(not world.is_clear(pose) for _, pose, _ in samples):
            continue
        if min(world.clearance(pose) for _, pose, _ in samples) < original_clearance - .02:
            continue
        length = samples[-1][0]
        if direction < 0:
            samples = [(length-d, pose, steer) for d, pose, steer in reversed(samples)]
        return samples
    return None


def _constant_runs(points):
    """Fallback: preserve original poses, with a stop at each steering jump."""
    start = 0
    for i in range(1, len(points)):
        steer = points[i].steering_rad
        if i == len(points)-1 or abs(points[i+1].steering_rad-steer) > 1e-10:
            piece = points[start:i+1]
            yield [(p.s_m-piece[0].s_m, _pose(p), steer) for p in piece]
            start = i


def _speed_envelope(samples, direction, world, cfg):
    """Unsigned nodal upper bounds; no speed or time is assigned."""
    ds = np.array([x[0] for x in samples])
    steer = np.array([x[2] for x in samples])
    limit = np.full(len(samples), cfg.forward_limit_mps if direction > 0 else cfg.reverse_limit_mps)
    beta = np.array([wrap(p.tractor_heading-p.trailer_heading) for _, p, _ in samples])
    tractor_curvature = np.abs(np.tan(steer)/world.wheelbase)
    # Trailer lateral acceleration referred to tractor speed squared.
    trailer_factor = np.abs(np.sin(beta)*np.cos(beta)/world.hitch_length)
    factor = np.maximum(tractor_curvature, trailer_factor)
    for i in range(len(samples)-1):
        step = ds[i+1]-ds[i]
        if step <= 0:
            raise ValueError("sample distances must increase within each segment")
        slope = abs(steer[i+1]-steer[i])/step
        if slope > 1e-12:
            limit[i:i+2] = np.minimum(limit[i:i+2], cfg.steering_rate_radps/slope)
        curvature = max(factor[i:i+2])
        if curvature > 1e-12:
            limit[i:i+2] = np.minimum(limit[i:i+2], sqrt(cfg.lateral_acceleration_mps2/curvature))
    # Conservative braking space for the finite build-up after the brake is
    # requested. This is a stop-distance envelope, not an actual control law.
    remaining = ds[-1]-ds
    b_tau = cfg.braking_mps2*cfg.brake_build_up_s
    limit = np.minimum(limit, np.sqrt(b_tau*b_tau+2*cfg.braking_mps2*remaining)-b_tau)
    limit[0] = limit[-1] = 0.
    accel_limit = cfg.acceleration_mps2 if direction > 0 else min(cfg.acceleration_mps2,cfg.reverse_acceleration_mps2)
    for i in range(1, len(samples)):
        limit[i] = min(limit[i], sqrt(limit[i-1]**2+2*accel_limit*(ds[i]-ds[i-1])))
    for i in range(len(samples)-2, -1, -1):
        limit[i] = min(limit[i], sqrt(limit[i+1]**2+2*cfg.braking_mps2*(ds[i+1]-ds[i])))
    return limit


def generate_trajectory(plan: Plan, world: PlanningMap, config: EnvelopeConfig = EnvelopeConfig()) -> SpatialTrajectory:
    """Build a path reference and admissible speed envelope from a validated plan.

    Moving blends are accepted only after endpoint, collision and sampled
    clearance checks. The fallback preserves the exact original geometry.
    """
    if not plan.points or any(not world.is_clear(_pose(p)) for p in plan.points):
        raise ValueError("input plan must contain clear, valid configurations")
    for a,b in zip(plan.points, plan.points[1:]):
        if b.direction not in (-1,1) or not 0 < b.s_m-a.s_m <= SAMPLE_SPACING+1e-9:
            raise ValueError("invalid plan direction or sample spacing")
        if not isfinite(b.steering_rad) or abs(b.steering_rad) > config.steering_limit_rad+1e-9:
            raise ValueError("input plan exceeds steering bounds")
    segments, stops = [], []
    distance, blends, stationary = 0., 0, 0
    previous_direction, previous_steer = None, 0.
    minimum_clearance = float("inf")
    for points, direction in _gear_runs(plan):
        smooth = _smoothed_run(points, direction, world, config)
        if smooth:
            runs = [(smooth, "moving_blend")]
            blends += 1
        else:
            runs = [(piece, "constant_steering") for piece in _constant_runs(points)]
        for samples, method in runs:
            before, after = previous_steer, samples[0][2]
            reason = ("start" if previous_direction is None else
                      "gear_change" if previous_direction != direction else "steering_transition")
            stops.append(RequiredStop(distance, reason, before, after,
                                      abs(after-before)/config.steering_rate_radps))
            if reason == "steering_transition":
                stationary += 1
            caps = _speed_envelope(samples, direction, world, config)
            reference = []
            for (ds,p,steer), cap in zip(samples, caps):
                x,y = p.trailer_xy(world.hitch_length)
                minimum_clearance = min(minimum_clearance, world.clearance(p))
                reference.append(ReferencePoint(distance+ds, p.tractor_x, p.tractor_y,
                                                 p.tractor_heading, x, y, p.trailer_heading,
                                                 steer, float(cap)))
            segments.append(ReferenceSegment(direction, method, reference))
            distance = reference[-1].s_m
            previous_direction, previous_steer = direction, after if len(samples)==1 else samples[-1][2]
    if not segments:
        minimum_clearance = world.clearance(_pose(plan.points[0]))
    stops.append(RequiredStop(distance, "finish", previous_steer, previous_steer, 0.))
    return SpatialTrajectory(segments, stops, distance, plan.length_m, blends, stationary,
                             minimum_clearance if isfinite(minimum_clearance) else None, config)


def summary(reference):
    points = [p for segment in reference.segments for p in segment.points]
    return {"length_m": reference.length_m, "original_length_m": reference.original_length_m,
            "segments": len(reference.segments), "moving_blends": reference.moving_blends,
            "stationary_transitions": reference.stationary_transitions,
            "gear_changes": sum(s.reason == "gear_change" for s in reference.required_stops),
            "minimum_clearance_m": reference.minimum_clearance_m,
            "maximum_speed_limit_mps": max((p.speed_limit_mps for p in points), default=0.)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PLANNING_CASES)
    parser.add_argument("--output", type=Path, required=True, help="Write spatial reference JSON")
    parser.add_argument("--plan", type=Path, help="Use an existing plan JSON instead of searching")
    parser.add_argument("--preview", action="store_true", help="Preview spatial reference poses, not timing")
    parser.add_argument("--max-nodes", type=int, default=30_000)
    parser.add_argument("--blend-distance", type=float, default=.8)
    parser.add_argument("--forward-speed-limit", type=float, default=VELOCITY_LIMITS[1])
    parser.add_argument("--reverse-speed-limit", type=float, default=-VELOCITY_LIMITS[0])
    parser.add_argument("--acceleration-limit", type=float, default=.4)
    parser.add_argument("--braking-limit", type=float, default=.5)
    parser.add_argument("--lateral-acceleration-limit", type=float, default=.5)
    parser.add_argument("--steering-rate", type=float, default=45., help="degrees/s")
    parser.add_argument("--reverse-acceleration-limit", type=float, default=.25)
    parser.add_argument("--brake-build-up", type=float, default=.4, help="Stop-distance allowance in seconds")
    add_search_arguments(parser)
    args = parser.parse_args()
    try:
        config = EnvelopeConfig(args.blend_distance, args.forward_speed_limit, args.reverse_speed_limit,
                                args.acceleration_limit, args.braking_limit, args.lateral_acceleration_limit,
                                radians(args.steering_rate), args.reverse_acceleration_limit, args.brake_build_up,
                                radians(args.steering_limit_deg))
        search = config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    case = PLANNING_CASES[args.case]
    sim = TruckTrailerSimulator(case.scene)
    try:
        obs = sim.reset(case.start)
        if args.plan:
            data = json.loads(args.plan.read_text())
            plan = Plan([PathPoint(**p) for p in data["points"]],
                        [Motion(**m) for m in data["motions"]], data["length_m"], data["expanded_nodes"])
        else:
            plan = plan_path(sim, max_nodes=args.max_nodes, search_only=True,
                             search_strategy=args.search_strategy, search_config=search,
                             legacy_motion_length=args.legacy_motion_length)
        if plan is None:
            parser.exit(2, "No path found.\n")
        world = PlanningMap(sim)
        if not plan.points:
            parser.exit(2, "Plan is empty.\n")
        first, last = plan.points[0], plan.points[-1]
        target_x, target_y, target_heading = sim.target_pose
        if (hypot(first.tractor_x-obs.tractor_x, first.tractor_y-obs.tractor_y) > .00001
                or abs(wrap(first.tractor_heading-obs.tractor_heading)) > .00001
                or abs(wrap(first.trailer_heading-obs.trailer_heading)) > .00001
                or hypot(last.trailer_x-target_x,last.trailer_y-target_y) > .05
                or abs(wrap(last.trailer_heading-target_heading)) > radians(3)):
            parser.exit(2, "Input plan does not match this case's start and target.\n")
        try:
            reference = generate_trajectory(plan, world, config)
        except ValueError as exc:
            parser.exit(2, f"{exc}\n")
        args.output.write_text(json.dumps(asdict(reference), indent=2)+"\n")
        print(json.dumps(summary(reference), indent=2))
        if args.preview and reference.segments:
            pts = []
            for seg in reference.segments:
                for p in seg.points[1:] if pts else seg.points:
                    pts.append(PathPoint(p.s_m,p.tractor_x,p.tractor_y,p.tractor_heading,
                                         p.trailer_x,p.trailer_y,p.trailer_heading,
                                         seg.direction if pts else 0,p.steering_rad))
            _preview(sim, Plan(pts, [], reference.length_m, plan.expanded_nodes))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
