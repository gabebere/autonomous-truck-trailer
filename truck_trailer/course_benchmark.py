"""Repeatable geometric tests for the three static obstacle courses."""

import argparse
from dataclasses import asdict, replace
import json
from math import atan, copysign, cos, degrees, hypot, pi, sin
from pathlib import Path
from time import perf_counter

from .planning import (Motion, PLANNING_CASES, Plan, PlanningMap, Pose, _path,
                       add_search_arguments, config_from_args, path_quality, plan_path, wrap)
from .simulation import COURSE_NAMES, MANEUVER_COURSE, InitialState, TruckTrailerSimulator


def hard_course_witness(sim: TruckTrailerSimulator) -> Plan:
    """Construct a known geometric reference, independent of the tested search.

    Integrate a forward departure from the bay, then reverse its *samples*.
    This avoids accumulating numerical error in an unstable long reverse
    integration. The witness is never supplied to the path planner.
    """
    if sim.scene != "course-hard":
        raise ValueError("the witness is defined only for course-hard")
    world = PlanningMap(sim)
    gx, gy, yaw = sim.target_pose
    goal = Pose(gx + world.hitch_length * cos(yaw), gy + world.hitch_length * sin(yaw), yaw, yaw)

    def lane_change(offset: float) -> list[Motion]:
        radius, angle = 12.0, pi / 4
        steer = copysign(atan(world.wheelbase / radius), offset)
        diagonal = (abs(offset) - 2 * radius * (1 - cos(angle))) / sin(angle)
        return [Motion(radius * angle, steer), Motion(diagonal, 0), Motion(radius * angle, -steer)]

    departure = [Motion(12, 0), *lane_change(15), Motion(18, 0),
                 *lane_change(-30), Motion(16, 0), *lane_change(30), Motion(24, 0)]
    forward = _path(goal, departure, world, 0)
    if forward is None:
        raise ValueError("the hard-course witness no longer fits the map")
    points = []
    for index in range(len(forward.points) - 1, -1, -1):
        point = forward.points[index]
        first = index == len(forward.points) - 1
        points.append(replace(point, s_m=forward.length_m - point.s_m,
                              direction=0 if first else -1,
                              steering_rad=0.0 if first else forward.points[index + 1].steering_rad))
    return Plan(points, [Motion(-m.distance_m, m.steering_rad) for m in reversed(departure)],
                forward.length_m, 0)


def validate_samples(sim: TruckTrailerSimulator, plan: Plan) -> dict:
    """Check static contact at each reference pose, independent of search."""
    for point in plan.points:
        sim.reset(InitialState(point.tractor_x, point.tractor_y,
                               point.tractor_heading, point.trailer_heading))
    x, y, heading = sim.target_pose
    last = plan.points[-1]
    return {
        "length_m": plan.length_m,
        "samples": len(plan.points),
        "terminal_position_error_m": hypot(last.trailer_x - x, last.trailer_y - y),
        "terminal_heading_error_deg": abs(degrees(wrap(last.trailer_heading - heading))),
        "peak_articulation_deg": max(abs(degrees(wrap(p.tractor_heading - p.trailer_heading)))
                                     for p in plan.points),
        "static_contact_check": "pass",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auto", "search-only", "both"), default="both")
    parser.add_argument("--max-nodes", type=int, default=30_000)
    parser.add_argument("--output-dir", type=Path, help="Save report and successful paths as JSON")
    parser.add_argument("--case", choices=(*COURSE_NAMES, MANEUVER_COURSE), action="append", help="Repeat to select courses")
    parser.add_argument("--preview-witness", action="store_true", help="Preview the hard-course geometric witness")
    parser.add_argument("--lqr", action="store_true",
                        help="Also drive each found plan with Adam's LQR and score the actual MuJoCo run")
    add_search_arguments(parser)
    args = parser.parse_args()
    if args.max_nodes < 0:
        parser.error("--max-nodes must be nonnegative")
    try:
        config = config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    def save(name, plan):
        if args.output_dir:
            (args.output_dir / f"{name}.json").write_text(json.dumps(asdict(plan), indent=2) + "\n")

    results = []
    for name in args.case or COURSE_NAMES:
        case = PLANNING_CASES[name]
        sim = TruckTrailerSimulator(case.scene)
        try:
            for mode in (("auto", "search-only") if args.mode == "both" else (args.mode,)):
                sim.reset(case.start)
                start = perf_counter()
                plan = plan_path(sim, max_nodes=args.max_nodes, search_only=mode == "search-only",
                                 search_strategy=args.search_strategy, search_config=config,
                                 legacy_motion_length=args.legacy_motion_length)
                row = {"case": name, "mode": mode, "search_strategy": args.search_strategy,
                       "seconds": perf_counter() - start,
                       "node_budget": args.max_nodes, "legacy_motion_length_m": args.legacy_motion_length,
                       "status": "found" if plan else "not_found"}
                if args.search_strategy != "legacy":
                    row["departure_config"] = asdict(config)
                if plan:
                    row.update(expanded_nodes=plan.expanded_nodes, **validate_samples(sim, plan))
                    row.update(path_quality(plan, PlanningMap(sim), config))
                    save(f"{name}-{mode}", plan)
                    if args.lqr:
                        from .challenges import run_challenge
                        from .planned_paths import PlannedPathFollower, plan_to_path
                        import numpy as np
                        follower = PlannedPathFollower(plan_to_path(plan, name))
                        result = run_challenge(case, follower, timeout_s=2 * plan.length_m + 30)
                        closed_loop = asdict(result)
                        if follower.errors:
                            errors = np.asarray(follower.errors)
                            closed_loop.update(
                                tracking_rms_m=float(np.sqrt(np.mean(errors[:, 0] ** 2))),
                                tracking_max_m=float(np.abs(errors[:, 0]).max()))
                        row["lqr"] = closed_loop
                results.append(row)
                print(json.dumps(row), flush=True)
            if name == "course-hard":
                witness = hard_course_witness(sim)
                row = {"case": name, "mode": "independent-witness", "status": "verified",
                       **validate_samples(sim, witness)}
                results.append(row)
                save("course-hard-witness", witness)
                print(json.dumps(row), flush=True)
                if args.preview_witness:
                    from .planning import _preview
                    _preview(sim, witness)
        finally:
            sim.close()
    if args.output_dir:
        (args.output_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
