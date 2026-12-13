"""Run the experimental pedal NMPC against actual MuJoCo course physics."""
import argparse
from collections import Counter
from dataclasses import asdict
import csv
import json
from math import degrees, hypot
from pathlib import Path
from time import perf_counter

import numpy as np

from .challenges import (ARTICULATION_LIMIT, HEADING_TOLERANCE, HOLD_STEPS,
                         POSITION_TOLERANCE, STOP_SPEED, _ObstacleClearance, _pose_errors)
from .nmpc import NMPCController, NMPCConfig
from .planning import PLANNING_CASES, Motion, PathPoint, Plan, PlanningMap, SearchConfig, plan_path
from .simulation import CONTROL_PERIOD, TruckTrailerSimulator
from .trajectory import generate_trajectory, summary


def run(case_name, output_dir, plan_file=None, timeout=None, config=NMPCConfig(), preview=False):
    case = PLANNING_CASES[case_name]
    sim = TruckTrailerSimulator(case.scene)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    viewer = None
    try:
        obs = sim.reset(case.start)
        if plan_file:
            data = json.loads(Path(plan_file).read_text())
            plan = Plan([PathPoint(**p) for p in data["points"]],
                        [Motion(**m) for m in data["motions"]], data["length_m"], data["expanded_nodes"])
        else:
            search = SearchConfig(preferred_clearance=2.5, clearance_weight=10,
                                  articulation_weight=1, optimize_quality=True) if case_name in (
                                      "course-easy", "course-medium", "course-hard") else SearchConfig()
            plan = plan_path(sim, search_only=True, search_config=search,
                             search_strategy="mixed" if case_name == "course-maneuver" else "auto")
        if plan is None:
            raise RuntimeError("planner did not find a path")
        (output_dir / "plan.json").write_text(json.dumps(asdict(plan), indent=2))
        reference = generate_trajectory(plan, PlanningMap(sim))
        (output_dir / "reference.json").write_text(json.dumps(asdict(reference), indent=2))
        print(case_name, summary(reference), flush=True)
        ctrl = NMPCController(reference, config)
        clearance = _ObstacleClearance(sim)
        min_clearance = clearance.measure()
        peak_art = abs(obs.articulation_angle)
        peak_speed = abs(obs.velocity)
        target = sim.target_pose
        hold = 0
        status = "timeout"
        timeout = timeout or max(40., reference.length_m / .65 + 65.)
        print("timeout", timeout, flush=True)
        start = perf_counter()
        if preview:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
        with (output_dir / "history.csv").open("w", newline="") as f:
            writer = None
            for k in range(round(timeout / CONTROL_PERIOD)):
                cmd = ctrl.command(obs, sim.longitudinal_telemetry)
                previous = obs
                obs = sim.step(cmd)
                position, heading = _pose_errors(obs, target)
                peak_art = max(peak_art, abs(obs.articulation_angle))
                peak_speed = max(peak_speed, abs(obs.velocity))
                min_clearance = min(min_clearance, clearance.measure())
                ts = hypot(obs.trailer_x-previous.trailer_x, obs.trailer_y-previous.trailer_y)/CONTROL_PERIOD
                cs = hypot(obs.tractor_x-previous.tractor_x, obs.tractor_y-previous.tractor_y)/CONTROL_PERIOD
                row = dict(time_s=obs.time, tractor_x=obs.tractor_x, tractor_y=obs.tractor_y,
                           tractor_heading=obs.tractor_heading, trailer_x=obs.trailer_x, trailer_y=obs.trailer_y,
                           trailer_heading=obs.trailer_heading, velocity_mps=obs.velocity,
                           steering_rad=obs.steering_angle, acceleration_cmd=cmd.acceleration_cmd,
                           brake_cmd=cmd.brake_cmd, steering_cmd=cmd.steering_cmd, gear=cmd.gear,
                           segment=ctrl.index, position_error_m=position, heading_error_deg=degrees(heading),
                           articulation_deg=degrees(obs.articulation_angle), clearance_m=min_clearance)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
                writer.writerow(row)
                if k % round(10/CONTROL_PERIOD)==0:
                    print(f"{obs.time:6.1f}s seg {ctrl.index}/{len(reference.segments)} v={obs.velocity:.2f} err={position:.3f} heading={degrees(heading):.2f} art={degrees(obs.articulation_angle):.1f} clearance={min_clearance:.3f}",flush=True)
                    f.flush()
                if viewer is not None:
                    if not viewer.is_running():
                        status="viewer_closed"; break
                    viewer.sync()
                    import time
                    time.sleep(CONTROL_PERIOD)
                if obs.collision:
                    status="collision"; break
                if peak_art > ARTICULATION_LIMIT:
                    status="articulation_limit"; break
                hold = hold+1 if position<=POSITION_TOLERANCE and heading<=HEADING_TOLERANCE and max(ts,cs)<=STOP_SPEED else 0
                if hold>=HOLD_STEPS:
                    status="docked"; break
        result = dict(case=case_name, status=status, elapsed_s=obs.time, wall_s=perf_counter()-start,
                      position_error_m=position, heading_error_deg=degrees(heading),
                      peak_articulation_deg=degrees(peak_art), min_clearance_m=min_clearance, collision=obs.collision,
                      peak_speed_mps=peak_speed, final_speed_mps=obs.velocity, segment=ctrl.index,
                      reference=summary(reference), config=asdict(config), solve_count=len(ctrl.solve_times),
                      solve_mean_ms=1000*float(np.mean(ctrl.solve_times)) if ctrl.solve_times else None,
                      solve_p95_ms=1000*float(np.percentile(ctrl.solve_times,95)) if ctrl.solve_times else None,
                      solver_statuses=dict(Counter(ctrl.solve_statuses)), fallbacks=ctrl.fallbacks)
        (output_dir / "result.json").write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2),flush=True)
        return result
    finally:
        if viewer is not None:
            viewer.close()
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PLANNING_CASES)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--preview", action="store_true")
    args=parser.parse_args()
    run(args.case,args.output_dir,args.plan,args.timeout,preview=args.preview)


if __name__ == "__main__":
    main()
