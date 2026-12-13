# Collision-checked terminal recovery

This optional experiment builds on the calibrated pedal NMPC. It changes neither MuJoCo physics nor Adam's LQR. The global Hybrid A* planner and its saved, steering-limited test routes remain unchanged.

## Why recovery is necessary

The previous calibrated tests reached the docking aisle without contact, but stopped before the 5 cm target. The final position error was not just distance along the path. In the hard run the trailer center was about 0.385 m to one side of the target line, with only 2.9 m of longitudinal distance left. The tractor and passive trailer cannot translate sideways. The remaining reverse movement is insufficient to correct these small but important pose errors. Increasing the tracking or progress weights did not solve this reliably.

The solution is a local alignment recovery. Move forward far enough to align both axles, stop, engage reverse, and dock along a straight reference. The same NMPC computes all accelerator, brake and steering commands.

## Implementation

The benchmark enables recovery with `--terminal-recovery`. It detects a near-zero-speed stall for four seconds in the final segment, within 4 m of the target, with heading error less than 8 degrees, and with measured clearance greater than 0.25 m. The vehicle must be outside the final position tolerance. It attempts no more than two recoveries. A failed planning attempt is recorded.

`truck_trailer/terminal_recovery.py` fits five bounded constant-curvature forward primitives from the **live measured configuration** to an aligned staging pose. It tries staging distances from 6 to 18 m. This is a local numerical path fit, not a second global Hybrid A* search. A candidate must pass the sampled full-rig collision check, endpoint check, and at least 0.2 m planned clearance. Smoothing preserves the 20-degree equivalent geometric steering limit (or the more restrictive existing limit).

For corrections with greater than 0.25 m trailer cross-track error, more than 4 degrees of articulation, or a repeated recovery, append a 3 m straight forward alignment section when feasible. If the extra space is unavailable, test the shorter maneuver. A straight reverse segment finishes the path.

The recovery controller reduces its forward and reverse speed reference caps to 0.6 and 0.5 m/s, respectively. A staging point is not a docking target. For a checked straight reverse segment only, the NMPC can initiate the reverse segment up to 1.5 m before staging when both axles have small lateral errors, their headings agree with the reference, and speed is near zero. This does not relax the final docking tolerance or bypass the physical gear interlock.

The closed-loop benchmark runs the recovery **without resetting the simulator**. It adds a bounded time allowance for each planned recovery and stores its trigger time, initial error, generated plan and reference. The normal target remains 5 cm position, 3 degrees heading, and both axle speeds at most 0.05 m/s for one second. Collision or articulation above 60 degrees still fails a run.

The local planner checks sampled nominal clearance, not a robust collision tube. The controller remains experimental software-in-the-loop and does not guarantee collision avoidance.

## Run

```bash
python -m truck_trailer.nmpc_benchmark course-hard \
  --plan docs/benchmarks/calibrated/course-hard.json.gz \
  --terminal-recovery --output-dir results/recovery/hard
```

Replace `course-hard` with `course-easy`, `course-medium`, or `course-maneuver` in both the case and plan path. Use `mjpython` and `--preview` on macOS to visualize the motion. The previous calibrated benchmark remains available by omitting `--terminal-recovery`.

## Measured complete-course results

Every test starts at the original course initial state. The calibrated reference paths are the saved search-only fixtures, and the simulator is not reset during recovery.

| Course | Calibrated error without recovery | Final error with recovery | Heading error | Minimum measured clearance | Recovery attempts | Simulation time |
|---|---:|---:|---:|---:|---:|---:|
| Easy | 1.425 m | 3.20 cm | 0.111° | 0.296 m | 1 | 143.05 s |
| Medium | 2.028 m | 1.22 cm | 0.060° | 0.481 m | 2 | 228.65 s |
| Hard | 2.908 m | 3.71 cm | 0.049° | 0.962 m | 1 | 364.10 s |
| Maneuver | 0.866 m | 0.90 cm | 0.010° | 0.223 m | 1 | 180.90 s |

All four meet the unchanged docking acceptance criteria. No contact occurs and the peak articulation angles are 55.37°, 55.27°, 40.28°, and 39.85°, respectively. These are individual deterministic software-in-the-loop results, not statistical reliability or hard real-time guarantees. Recovery adds maneuver distance and gear changes; the medium case requires two pull-outs. Further work should reduce tracking error during the initial approach so the recovery is needed less often.

The [raw results](terminal_recovery_results.json) include the original calibrated comparisons, recovery events and solver statistics. An earlier medium experiment with a shorter first alignment path also docked (0.62 cm in 168.30 s); the table uses the final adaptive runway policy rather than selecting that shorter run.
