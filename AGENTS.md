# Notes for coding agents

This repository holds two pieces that now live together in `truck_trailer/`:

- **MuJoCo simulator, Hybrid A\* planner and docking challenges** (Gabe):
  `simulation.py`, `perception.py`, `planning.py`, `challenges.py`, `__main__.py`, `models/`.
- **Kinematic simulator and LQR path follower** (Adam):
  `model.py`, `paths.py`, `lqr.py`, `simulate.py`, `noise.py`, `plotting.py`, `animation.py`,
  plus the bridges `mujoco_bridge.py` and `planned_paths.py`, and `scripts/`.

## Environment

Use the project's tested Python 3.13 environment. On macOS the interactive viewer needs `mjpython`, and Homebrew's
Python 3.13 (a framework build) provides it.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests          # all tests: simulator, planner, challenges, controller
```

`requirements.txt` covers both pieces. Run every command below from the repository root with
this environment active.

## Planner and challenges: default behavior is unchanged

Without any new flag, the planner and challenge commands do exactly what they did before the
controller was connected:

```sh
python -m truck_trailer.challenges                      # scripted straight-reverse baseline, JSON scores
mjpython -m truck_trailer.challenges --viewer offset-left   # manual driving
python -m truck_trailer.planning offset-left            # print the plan as JSON
python -m truck_trailer.planning offset-left --output offset-left.json
mjpython -m truck_trailer.planning lot-parallel --preview   # play the reference poses
```

## Testing with the LQR controller: add `--lqr`

`--lqr` plans the case with Hybrid A\*, then drives the plan in MuJoCo (real physics) with the
LQR path follower instead of the baseline or the pose preview.

```sh
python -m truck_trailer.challenges --lqr                 # score the LQR on every challenge (JSON, same fields)
python -m truck_trailer.challenges --lqr offset-left angled
mjpython -m truck_trailer.challenges --lqr --viewer offset-left       # watch it in the viewer
python -m truck_trailer.planning lot-north --lqr         # drive one plan headless, print a JSON summary
mjpython -m truck_trailer.planning lot-north --lqr --preview --playback-rate 4   # watch it
```

- In the viewer, the planned trailer-axle path is drawn on the ground: blue for forward, orange
  for reverse. The window stays open after the run until you close it.
- `challenges --lqr` reports the same `ChallengeResult` fields as the baseline. A case with no
  plan (`blocked`) reports `"status": "no_plan"`.
- `planning --lqr` prints `status` (`stopped_at_end`, `collision`, `articulation_limit`,
  `timeout`), the final position and heading error to the target, and the RMS and maximum
  lateral path-tracking error.

From Python:

```python
from truck_trailer.challenges import CHALLENGES, run_challenge
from truck_trailer.planned_paths import PlannedPathFollower, plan_case, plan_to_path

case = CHALLENGES["offset-left"]
plan = plan_case(case)                                   # Hybrid A* from the case's start
follower = PlannedPathFollower(plan_to_path(plan, case.name))
result = run_challenge(case, follower, timeout_s=2 * plan.length_m + 30)
```

## How the connection works

- `planned_paths.plan_to_path(plan)` splits a `Plan` at gear changes, resamples each piece along
  the trailer axle's track at 0.05 m, and computes the heading curvature the LQR uses for its
  feedforward.
- `PlannedPathFollower` is a `controller(observation, target) -> ControlCommand`. It reads the
  trailer axle pose, trailer heading and articulation angle from the observation, computes the
  path errors, and commands ±1 m/s and the LQR steering. After the last segment it requests
  zero speed.
- The LQR gains are designed on the kinematic model with the MuJoCo truck's dimensions and limits
  (`L1 = 3.6 m`, `L2 = 8 m`, steering ±30° at 45°/s). See `docs/parameters.md`.

## LQR baseline: docking limitations

| Case | `--lqr` result |
| --- | --- |
| straight, angled, narrow, lot-inner, lot-north, lot-south | Follows the route, then stops about 0.4 m past the target (outside the 5 cm tolerance) |
| offset-left, offset-right | Collision during the reverse |
| lot-parallel | Exceeds the 60° articulation limit |
| blocked | No plan |

Known causes, not fixed yet:

1. **No slowdown.** The follower drives at full speed to the end of each segment, then asks for
   zero speed. The truck needs about 0.4 m to stop, at the end and at every gear change.
2. **Steady-turn feedforward.** The LQR aims for the hitch angle that matches the path's
   curvature on a steady turn. The planner chains fixed-steering motions with steering jumps
   (up to full lock), so the hitch angle along the plan is often in transition. The plan's own
   hitch angle and steering (`PathPoint.tractor_heading`, `trailer_heading`, `steering_rad`)
   would be better references.
3. **Tight clearance.** The planner pads the footprints by 6 cm; 15–20 cm of tracking error plus
   the gear-change overshoot is enough to collide in the offset cases.

## More documentation

- `docs/path_planning.md`, `docs/docking_challenges.md`: planner and challenges
- `docs/kinematics.md`: kinematic model derivation
- `docs/lqr-tuning.md`: controller design and tuning
- `docs/parameters.md`: every parameter in both simulators
- `docs/simplifications.md`: assumptions behind the kinematic sim and controller


## Integration with improved departure search

The current integration also includes the latest goal-to-start Hybrid A* search and the three obstacle courses. Both original branches are preserved. Use the same combined Python environment:

```sh
python -m truck_trailer.course_benchmark --mode search-only --search-strategy departure --lqr --output-dir benchmark-results
mjpython -m truck_trailer.planning course-medium --search-only --lqr --preview --playback-rate 4
```

The unchanged LQR on the three search-only paths exceeds the articulation limit on easy; medium and hard reach the bay vicinity without contact but stop about 0.37 and 0.36 m from the target. See `docs/controller_integration.md` for current measured results. The original baseline and all controller tuning studies remain available.

## Latest integrated controller

The subsequent trajectory, longitudinal-control, calibrated NMPC and terminal-recovery
work is layered on the merged controller and planner. The LQR remains a separate baseline.
Use the reproduce command in `docs/terminal_recovery.md` with the saved plan fixtures.
The four recorded recovery runs meet the docking criteria in simulation. Do not equate
these deterministic runs with robust or hardware-ready autonomy.

Keep generated outputs in `results/` or `outputs/`. Keep selected benchmark fixtures
and measured results in `docs/benchmarks/` and the existing documented results files.
Run the full headless suite before proposing an integration change. Rendering requires
a graphics session and is opt-in.
