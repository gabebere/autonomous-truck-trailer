# Autonomous Truck–Trailer V1.0

## Demonstration

V1.0 implements autonomous low-speed docking of a tractor and passive single-axle semitrailer in a simulated container yard. The project is a collaboration between Gabriel Berezovsky and Adam (@adamvaughan10).

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m truck_trailer.demo course-maneuver --record
mjpython -m truck_trailer.replay results/demo/course-maneuver \
  --output results/demo/maneuver.mp4 --speed 8
```

The replay uses the physical states recorded by the completed closed-loop run. The overlay shows measured speed, gear, pedal demands, articulation, current docking error and minimum obstacle clearance. Video export requires FFmpeg and a MuJoCo OpenGL context. Use `python` instead of `mjpython` on supported Linux graphics setups.

For live viewing use `mjpython -m truck_trailer.demo course-maneuver --preview`. The four saved plans come from Hybrid A* search. The demo tracks a saved plan so it can start without a new search.

## Engineering architecture

| Component | Implementation |
| --- | --- |
| Physical simulation | MuJoCo contact dynamics, independent wheel and hitch motion, mass and inertia, steering and physical pedal interfaces |
| Planning | Articulated Hybrid A*, goal-to-start search, collision-checked primitives, clearance and gear-change costs |
| Trajectory generation | Smoothed spatial steering references and admissible speed envelopes |
| Control | Adam's kinematic-model LQR baseline and calibrated nonlinear MPC with direct acceleration, braking and steering outputs |
| Calibration | Independent steering experiments with held-out test data for the curvature predictor |
| Docking recovery | Collision-checked local forward alignment, followed by controlled reverse docking |
| Sensors | Simulated encoders, IMU, LiDAR and camera/ArUco observations |

The V1.0 demo uses simulator state feedback. The sensor interfaces are available for future perception integration. The controller is tested against MuJoCo's independently integrated dynamics.

## Portfolio case study

**Autonomous articulated-vehicle docking | Python, MuJoCo, Hybrid A*, nonlinear MPC, controls engineering**

Designed and integrated a software-in-the-loop testbed for autonomous tractor–trailer parking in constrained industrial yards, in collaboration with Adam. Developed the physical simulator, articulated Hybrid A* planner, spatial trajectory generator and pedal-command nonlinear MPC. Integrated Adam's kinematic model and LQR path follower as a comparison controller. Identified steering response using independent MuJoCo experiments and used the calibrated curvature predictor with a planning steering margin. Added automatic local alignment recovery for docking configurations requiring a corrective forward/reverse maneuver.

The system uses four fixed obstacle courses to evaluate physical closed-loop docking, final position and heading error, articulation and obstacle clearance. Each successful run must satisfy a 5 cm docking-position tolerance, a 3° heading tolerance and a one-second stationary hold. Results and experimental limits are documented in the [technical report](technical_report.tex) and [recovery results](terminal_recovery.md).

## V1.0 verification

Fresh complete-course runs on the integrated release commit used the saved calibrated paths and terminal recovery. The four original initial poses, physics scenes and acceptance thresholds were retained.

| Course | Final error | Heading error | Minimum clearance | Recovery maneuvers | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Easy | 3.20 cm | 0.111° | 0.296 m | 1 | Docked |
| Medium | 1.22 cm | 0.060° | 0.481 m | 2 | Docked |
| Hard | 3.71 cm | 0.049° | 0.962 m | 1 | Docked |
| Maneuver | 0.90 cm | 0.010° | 0.223 m | 1 | Docked |

All four runs finished without contact and within the articulation limit. All completed the stationary hold. The headless suite passed 62 tests (one graphics-only test was skipped); the explicit OpenGL test suite passed 7 tests. The Python source compiles and the technical report builds successfully. Raw release results are in [v1_benchmark_results.json](v1_benchmark_results.json).

## Scope and limitations

V1.0 is an engineering simulation prototype. The four courses are deterministic acceptance tests. The current controller uses exact simulated state feedback. Prediction error, solver convergence, runtime variability, perception uncertainty, hardware calibration and infrastructure safety still require further verification before deployment. Recovery adds time and additional gear changes. The LQR baseline retains its documented docking limitations.
