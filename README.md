# Autonomous Truck–Trailer

MuJoCo simulation of a tractor and a passive, single-axle cargo trailer. The tractor steers and drives. The trailer rolls on free wheels and follows through an unpowered hitch. Run the model on an empty plane or in a container yard with a marked loading bay.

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

The separately constructed hard-course witness remains available for comparison. The improved search never receives that reference. See [the benchmark details](docs/path_planning.md#progressive-obstacle-courses).

## Run checks

```sh
python -m unittest discover -s tests -v
TRUCK_TRAILER_TEST_RENDER=1 mjpython -m unittest discover -s tests -v
```

The second command also exercises offscreen OpenGL rendering and ArUco detection. To build the report, run `tectonic docs/technical_report.tex`.
