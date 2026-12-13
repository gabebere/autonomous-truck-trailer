# Experimental nonlinear model predictive control

This page documents the original NMPC baseline at commit `73b9ad0`. On the calibrated experiment branch, see [system identification and calibrated NMPC](calibrated_nmpc.md) for the updated behavior, commands and results.

The new controller is separate from Adam's LQR. It uses the same MuJoCo vehicle and existing spatial path reference. It sends an acceleration demand, a brake demand, a steering angle, and a gear to the simulator. It does not send a velocity setpoint.

## Run

From the repository root, activate the virtual environment and install the requirements.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m truck_trailer.nmpc_benchmark straight --output-dir results/nmpc/straight
python -m truck_trailer.nmpc_benchmark course-easy --output-dir results/nmpc/easy
python -m truck_trailer.nmpc_benchmark course-medium --output-dir results/nmpc/medium
python -m truck_trailer.nmpc_benchmark course-hard --output-dir results/nmpc/hard
python -m truck_trailer.nmpc_benchmark course-maneuver --output-dir results/nmpc/maneuver
```

Add `--plan path.json` to reuse a saved Hybrid A* plan. The benchmark saves the plan, spatial reference, measured time history and result JSON. On macOS, use `mjpython` instead of `python` and add `--preview` to view the actual MuJoCo rollout. Close the viewer to stop it, or press Ctrl+C in the terminal.

## Controller

The reference is a sequence of constant-direction segments. Each point specifies the tractor and trailer axle poses, equivalent steering angle and permitted speed. The speed envelope is an upper reference limit, not a scheduled velocity. The controller projects the measured tractor axle onto a local section of the current segment.

Every 0.2 s, CasADi and IPOPT optimize 18 steps (3.6 s). The predictor uses on-axle articulated kinematics with a 3.6 m tractor wheelbase and an 8 m hitch-to-trailer-axle distance. It approximates drive and brake demand buildup, rolling resistance, torque governor and steering slew rate. MuJoCo integrates the independent wheel/contact physics at its own time step. The optimizer does not call MuJoCo.

The predicted state contains both axle orientations, the tractor axle position, speed magnitude, steering angle, three filtered actuator demands and distance along the reference. For gear g = ±1, the signed speed is g times the speed magnitude. The kinematic yaw rates are v tan(delta)/3.6 and v sin(tractor yaw - trailer yaw)/8. The predictor advances the state with two midpoint-style substeps.

The decision variables are signed longitudinal effort and steering rate. Positive effort maps to accelerator demand. Negative effort maps to brake demand. The first optimal steering rate is integrated over the control period to form a steering angle request. Thus the three outputs are coordinated, but the pedals cannot be simultaneously commanded. The physical acceleration limit is 0.6 m/s² in forward gear and 0.4 m/s² in reverse. The service brake limit is 1.2 m/s². Steering angle and steering slew use the simulator's limits.

The objective penalizes tractor and trailer pose errors, articulation error, speed-envelope excess, steering-reference error and abrupt input changes. It rewards progress along the path. Speed is not an independent externally specified command. The experimental controller accepts a finite, constraint-feasible iterate even if IPOPT reaches its iteration limit; it applies full service brake when the solve is infeasible. It warm-starts the next optimization with the prior input sequence. The controller holds the brake at the final stop and requires a near-zero speed and pose agreement before switching reference segments. The simulator has a separate gear-shift interlock.

The planner checks obstacle clearance of the reference. The NMPC does **not** include obstacle geometry in its nonlinear constraints. The benchmark measures actual clearance and aborts on contact or articulation above 60 degrees. A feasible optimizer iterate is not a guarantee of collision avoidance or successful docking. This is a software-in-the-loop controller with ideal observations, not a real vehicle controller.

## Acceptance

The benchmark requires the trailer axle to be within 0.05 m and 3 degrees of the docking target. Both axle-center speeds must remain below 0.05 m/s for one second. Any collision or articulation above 60 degrees fails the test. The result includes solver timing, iteration statuses and brake fallbacks to distinguish a successful dock from numerical convergence.

## Measured results (13 December 2026)

The benchmark reused the previously verified search-only plans: quality-weighted departure search for easy, medium and hard; mixed-gear search with gear-switch penalty 40 for maneuver. Results are for the default controller (not the later tuning experiments).

| Course | Result | Sim. time (s) | Final error (m) | Heading error (deg) | Minimum clearance (m) | Peak articulation (deg) |
|---|---|---:|---:|---:|---:|---:|
| Straight | Docked | 12.75 | 0.0039 | 0.021 | 1.527 | 0.16 |
| Easy turnaround | Docked | 71.70 | 0.0078 | 0.039 | 1.378 | 56.46 |
| Medium | Docked | 71.85 | 0.0208 | 0.051 | 0.297 | 56.95 |
| Hard | Timeout | 381.05 | 28.395 | 46.699 | 1.506 | 54.28 |
| Maneuver | Timeout | 169.95 | 35.476 | 4.592 | 0.401 | 11.27 |

No run collided or exceeded 60 degrees of articulation. The hard course stopped partway through its last sustained curve. The maneuver stopped before its first gear change. In both cases the truck was near a section with maximum planned steering. The observed steering response and pose error suggest a mismatch between the ideal kinematic path and achievable physical motion; the numerical optimizer also frequently reached its iteration cap. Simple higher progress-weight and forward tracking-weight experiments did not solve the maneuver stall. The controller does not yet have a verified recovery maneuver or a reliable mixed-gear docking result.

Solver time at the 95th percentile ranged from 164 to 176 ms in these concurrent runs, versus a 200 ms nominal control interval. Most accepted iterates reached the 45-iteration limit; zero brake fallbacks were required. These are offline software-in-the-loop tests, not a hard real-time certification.

The rolling-resistance calculation now uses only the tractor-and-trailer subtree mass. Before this correction, static obstacle masses incorrectly increased resistance in populated scenes. A regression test compares identical reverse acceleration on the bench, in the yard and in the easy course.

See [raw numerical results](nmpc_results.json). Inspect the history CSV from each run for detailed inputs, steering, velocity and errors.
