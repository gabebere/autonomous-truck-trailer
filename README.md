# Autonomous Truck–Trailer

MuJoCo simulation of a tractor and a passive, single-axle cargo trailer. The tractor steers and drives. The trailer rolls on free wheels and follows through an unpowered hitch. Run the model on an empty plane or in a container yard with a marked loading bay.

## V1.0 quick start

After installing the requirements below, launch the mixed-gear docking demo. The
entry point uses a checked Hybrid A* plan and the calibrated physical-pedal NMPC
with automatic terminal alignment recovery.

```sh
python -m truck_trailer.demo course-maneuver --record
mjpython -m truck_trailer.demo course-maneuver --preview
```

On Linux with a display, replace `mjpython` with `python`. Other available courses
are `course-easy`, `course-medium` and `course-hard`. Each run writes its measured
history, controller status and docking score to `results/demo/<course>/`.

For a shareable simulation replay, install FFmpeg and render a recorded run
(macOS uses `mjpython` for MuJoCo OpenGL):

```sh
mjpython -m truck_trailer.replay results/demo/course-maneuver \
  --output results/demo/maneuver.mp4 --speed 8
```

The MP4 follows the saved physical states, with a map and measured pedal commands,
articulation, clearance and final docking error. See the [V1.0 release notes and
portfolio summary](docs/v1_release.md).

## Current implementation

The simulator, articulated Hybrid A* planner, Adam's LQR path follower,
spatial trajectory generator, pedal controls and experimental nonlinear MPC (NMPC)
share the same vehicle model. LQR remains available as the classical baseline.
The NMPC with terminal alignment recovery is the most complete docking experiment.
In four recorded deterministic courses it docked within 5 cm without contact or
articulation-limit violations. See [measured results and limitations](docs/terminal_recovery.md).
These experiments use simulator state feedback and do not establish hardware readiness,
statistical reliability or real-time guarantees.

## Install and run

Use Python 3.13 from the repository root. The commands below were tested on Apple silicon macOS.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m truck_trailer --scene bench --seconds 5 --velocity 1 --steering-deg 10
```

The headless run prints the final observation as JSON. It runs without a graphics context as long as you omit `--viewer` and `--snapshot`.

Open the yard in the native viewer using `mjpython` on macOS. On Linux, use `python` for the same command when a display is available. See the [MuJoCo viewer documentation](https://mujoco.readthedocs.io/en/3.3.7/python.html#passive-viewer).

```sh
mjpython -m truck_trailer --scene yard
```

| Key | Action |
| --- | --- |
| W / X | Increase or decrease signed speed by 0.25 m/s. Step below zero to reverse. |
| A / D | Steer left or right in 5° increments. |
| C | Center the steering target. |
| S | Request zero speed. |
| R | Return to the initial pose and zero the commands. |

The viewer zeros the requested speed after a collision. Press **R** before driving again.

To save a view of the loading-bay marker and print its estimated camera-frame pose, run this command in a graphical session. Use `python` in place of `mjpython` on other platforms.

```sh
mjpython -m truck_trailer --scene yard --start-x -15 --start-y 0.2 \
  --seconds 0 --snapshot dock.png
```

## Drive from Python

Each call to `step` advances 0.05 s. This example starts in line with bay 07, reverses for 2 s, then requests zero speed for 2 s.

```python
from truck_trailer.simulation import ControlCommand, InitialState, TruckTrailerSimulator

sim = TruckTrailerSimulator("yard")
try:
    sim.reset(InitialState(tractor_x=-15))
    for _ in range(40):
        sim.step(ControlCommand(velocity_cmd=-0.75))
    for _ in range(40):
        observation = sim.step(ControlCommand())
    print(sim.target_pose, observation.trailer_x, observation.trailer_y, observation.collision)
finally:
    sim.close()
```

Commands use m/s and radians. Positive speed drives forward. Positive steering turns left. The target pose refers to the trailer axle center. Read wheel speeds, IMU data, articulation, and simulated axle poses from the observation. Call `scan_lidar()` or `capture_camera()` at the current simulation time when you need a sensor sample.

The example uses fixed commands from an aligned start. It exercises the simulator without a path planner or a closed-loop docking controller.

## Models and report

| File | Contents |
| --- | --- |
| [Bench scene](models/scenes/bench.xml) | Flat test surface for isolated driving trials |
| [Yard scene](models/scenes/yard.xml) | Dock wall, two containers, barrier, bay lines, and target pose |
| [Vehicle and sensor assets](models/assets/) | Cab-over tractor, one-axle container trailer, hitch, actuators, and sensors |
| [Mesh sources](models/assets/ASSETS.md) | Source models, licenses, and changes made for MuJoCo |
| [Technical report](docs/technical_report.tex) | Geometry, physics assumptions, controls, sensor definitions, and verified results |
| [Docking challenges](docs/docking_challenges.md) | Fixed starts, scoring, baseline results, and controller interface |
| [Path planning](docs/path_planning.md) | Planned routes, faster viewer playback, and path-follower interface |

The cab, wheels, trailer chassis, and containers use CC0 meshes fitted to the simulation geometry. Separate MuJoCo shapes handle contact. One axle with two free wheels supports the trailer, with its center 8 m behind the hitch. The ArUco board uses OpenCV's `DICT_4X4_50` pattern for ID 7. All scenes load from the files in the repository.

Run the challenge baseline with `python -m truck_trailer.challenges`. On macOS, open a case for manual driving with `mjpython -m truck_trailer.challenges --viewer offset-left`.

Export a reference path with `python -m truck_trailer.planning offset-left --output offset-left.json`. To speed up a viewer session, add `--playback-rate 4` for four times normal speed or `--playback-rate 0` for uncapped playback.

Preview the start parallel to the center barrier on macOS with `mjpython -m truck_trailer.planning lot-parallel --preview`. The other lot starts are `lot-north`, `lot-south`, and `lot-inner`.

## Progressive obstacle courses

Three repeatable courses add a 180-degree turnaround, a blocked north aisle, and a long alternating-gate slalom to the container yard. The improved goal-to-start Hybrid A* now solves all three courses without predefined geometric connectors. Compare it with the original start-to-goal search.

```sh
python -m truck_trailer.course_benchmark --mode search-only --search-strategy departure --output-dir benchmark-results
mjpython -m truck_trailer.planning course-easy --search-only --preview
mjpython -m truck_trailer.planning course-easy-aligned --search-only --preview
mjpython -m truck_trailer.planning course-medium --search-only --preview
mjpython -m truck_trailer.planning course-hard --search-only --preview
```

Prefer safer routes without changing the controller:

```sh
python -m truck_trailer.course_benchmark --mode search-only --quality --output-dir quality-results
mjpython -m truck_trailer.planning course-hard --quality --preview
```

The quality mode compares length and soft clearance/articulation costs while keeping the original collision checks. See [path quality](docs/path_planning.md#clearance-aware-path-quality).

The separately constructed hard-course witness remains available for comparison. The improved search never receives that reference. See [the benchmark details](docs/path_planning.md#progressive-obstacle-courses).

## Spatial trajectory and mixed-gear challenge

The trajectory generator smooths steering and exports an admissible speed envelope rather than prescribing a time-indexed velocity. Adam's LQR remains unchanged.

```sh
python -m truck_trailer.trajectory course-hard --quality --output hard-reference.json
mjpython -m truck_trailer.trajectory course-maneuver --search-strategy mixed --output maneuver-reference.json --preview
python -m truck_trailer.course_benchmark --case course-maneuver --mode search-only --search-strategy mixed
```

See [trajectory generation](docs/trajectory_generation.md) for the speed-envelope interface and verified results. The mixed-gear search now penalizes direction changes with a default cost of 40 equivalent meters; override it with `--gear-change-penalty`. The maneuver course now uses a single forward-to-reverse switch.

## Physical accelerator and brake mode

The simulator supports acceleration demand, service braking, gear selection and steering without a speed setpoint. Adam's original velocity-command interface remains available.

```sh
python -m truck_trailer.longitudinal_benchmark --output-dir longitudinal-results
mjpython -m truck_trailer --scene bench --acceleration-mode --viewer
```

Keys: W accelerator, X brake, Z coast, S full service brake, F/V/N gear, A/D steering, C center, R reset. See [longitudinal controls and measured profiles](docs/longitudinal_controls.md).

## Experimental nonlinear MPC (pedal controller)

This controller is independent of the LQR and sends acceleration, braking and steering commands to MuJoCo. It uses the existing Hybrid A* spatial reference.

```bash
python -m pip install -r requirements.txt
python -m truck_trailer.nmpc_benchmark course-easy --output-dir results/nmpc/easy
mjpython -m truck_trailer.nmpc_benchmark course-maneuver --output-dir results/nmpc/maneuver --preview
```

See [NMPC controller and benchmark](docs/nmpc.md) for the four course commands, controller objective, acceptance checks and limitations.

See [system identification and calibrated NMPC](docs/calibrated_nmpc.md) for the measured steering-response model and planning-margin experiments. See [terminal recovery](docs/terminal_recovery.md) for the optional local forward alignment and straight reverse maneuver.

Reproduce the recorded hard-course recovery using its checked-in plan:

```sh
python -m truck_trailer.nmpc_benchmark course-hard \
  --plan docs/benchmarks/calibrated/course-hard.json.gz \
  --terminal-recovery --output-dir results/recovery/hard
```

Use `course-easy`, `course-medium` or `course-maneuver` in both the case and plan path for the other recorded trials.

## Run checks

GitHub Actions runs the headless tests and builds the technical report on pull requests and pushes to `main`. The graphical rendering check is opt-in locally.

```sh
python -m pytest tests
TRUCK_TRAILER_TEST_RENDER=1 mjpython -m pytest tests
```

The second command also exercises offscreen OpenGL rendering and ArUco detection. To build the report, run `tectonic docs/technical_report.tex`.

## Kinematic simulator and LQR controller

A simple kinematic model of the same truck and trailer, used to design and test a path-following LQR controller before running it in MuJoCo. Its vehicle parameters match the MuJoCo model (see `docs/parameters.md`).

Uses the same virtual environment and `requirements.txt` as above. The controller is connected to the current Hybrid A* planner. Run the actual closed-loop benchmark and see [the integration results](docs/controller_integration.md):

```sh
python -m truck_trailer.course_benchmark --mode search-only --search-strategy departure --lqr --output-dir benchmark-results
mjpython -m truck_trailer.planning course-medium --search-only --lqr --preview --playback-rate 4
```

The current LQR follows some paths but does not yet meet the docking tolerances.

### Run

```bash
python scripts/run_scenarios.py    # LQR on the four test paths; plots go to outputs/
python scripts/tune_lqr.py         # Q/R sweep with a trade-off plot
python scripts/visualize_paths.py  # path overview + an animated GIF per path, and outputs/index.html
python scripts/noise_study.py      # how the controller copes with sensor, process and actuator noise
python scripts/rate_limit_study.py # how slow the steering can be before tracking breaks down
python scripts/run_mujoco.py       # LQR driving the MuJoCo truck on the four paths
python -m truck_trailer.challenges --lqr  # LQR following the Hybrid A* plans on the docking challenges (see AGENTS.md)
pytest                             # tests
```

`run_scenarios.py` takes `--lateral`, `--heading`, `--beta` (starting errors) and `--speed`.

### Layout

| Path | Contents |
|---|---|
| `truck_trailer/model.py` | Kinematic truck + trailer model and RK4 integrator |
| `truck_trailer/paths.py` | Path builder (lines, arcs, clothoids), the four test paths, path tracking |
| `truck_trailer/lqr.py` | Linearized error model, LQR gains, curvature feedforward |
| `truck_trailer/simulate.py` | Closed-loop simulation and metrics |
| `truck_trailer/planned_paths.py` | Converts Hybrid A* plans into LQR paths; `--lqr` flag on the planner and challenge commands |
| `truck_trailer/mujoco_bridge.py` | Runs the LQR controller on the MuJoCo vehicle (observation in, command out) |
| `truck_trailer/noise.py` | Measurement, process and actuator noise models with sensor-grade presets |
| `truck_trailer/plotting.py` | Result plots |
| `truck_trailer/animation.py` | Path overview figure and top-down GIF animations |
| `docs/kinematics.md` | Derivation of the kinematic model ([PDF](docs/kinematics.pdf)) |
| `docs/lqr-tuning.md` | How to tune the controller |
| `docs/simplifications.md` | Every simplification we've made and when to revisit it |
| `docs/parameters.md` | Every system parameter in both sims: fixed vs ours to choose |

### Test paths

All are driven in reverse unless noted:

1. **Straight:** 40 m straight line.
2. **Arc into straight:** smooth 90° turn (R = 15 m, clothoid transitions) into a 20 m straight.
3. **Circle:** full circle, R = 20 m.
4. **Direction change:** pull forward 20 m, then reverse through a smooth 90° turn (R = 12 m) into a bay.
