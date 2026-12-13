# System identification and calibrated NMPC

The results on this page are for the calibrated predictor without terminal recovery. The subsequent [terminal recovery experiment](terminal_recovery.md) passed all four courses using the same global route fixtures.

This experiment does not change MuJoCo physics, the LQR, or any obstacle course. The previous NMPC commit provides the baseline: `73b9ad0`. The new predictor uses an independently measured steering response rather than assuming that a perfect bicycle model reproduces the wheel-contact physics.

## Identification experiment

Run from the repository root:

```bash
python -m truck_trailer.identification --output-dir results/identification
```

Each trial starts on the unobstructed MuJoCo bench with a specified articulation angle. Apply service brake and set steering for 1.5 s. Release the brake and apply a fixed accelerator demand for up to 5 s. Stop the experiment if contact occurs or articulation exceeds 55 degrees. Sample at the simulator control period. The sweep includes two gears, nine steering angles (including zero), three initial articulation angles and two acceleration demands. Positive steering angles are the training set; negative steering angles are the held-out test set. Do not fit samples below 0.25 m/s for curvature identification.

The measured curvature is the measured yaw rate divided by signed tractor speed. We fit the following empirical response independently for each gear:

```
kappa_ideal = tan(delta) / 3.6
kappa = kappa_ideal / (1 + A * (tan(delta)/tan(30 deg))^2
                        * exp(-((beta - C*delta)/W)^2 + S*(abs(v)-0.5)))
```

Here delta is measured equivalent steering, beta is tractor heading minus trailer heading, and v is signed longitudinal speed. The fit is left/right symmetric. The model captures the observed dependence on articulation and speed. It is not an identified tire-force model. The longitudinal demand response remains the previously implemented reduced actuator model; this experiment does not refit the brake or engine parameters.

| Gear | Held-out samples | Ideal curvature RMSE (1/m) | Calibrated RMSE (1/m) | Improvement |
|---|---:|---:|---:|---:|
| Forward | 671 | 0.03270 | 0.00728 | 77.8% |
| Reverse | 731 | 0.02935 | 0.00927 | 68.4% |

The held-out sample speeds cover 0.25–0.99 m/s forward and 0.25–0.89 m/s reverse. The curvature prediction below 0.25 m/s is an extrapolation; the predicted yaw rate is zero when speed is zero. The fitted coefficients are in `truck_trailer/calibration.json`. The command saves raw samples and a reproducible fitted JSON file.

## Planning margin

The Hybrid A* planner still integrates geometric curvature. A new `--steering-limit-deg` option limits its **equivalent geometric steering angle**, including motion samples and suffix refinement. The same limit applies during path smoothing. The default planner behavior is unchanged for other controllers.

The physical actuator still allows 30 degrees. For the calibrated NMPC, the reference steering value means *geometric curvature*, not the command sent to the servo. The controller estimates a speed limit using the fitted curvature model with a 27-degree physical steering reserve. The controller may use the full 30 degrees to correct deviations. This is a soft speed-reference cap, not a guaranteed physical reserve for every possible state.

```bash
python -m truck_trailer.planning course-hard --search-only --search-strategy departure \
  --quality --steering-limit-deg 20 --output results/hard-plan.json
python -m truck_trailer.nmpc_benchmark course-hard --planning-limit-deg 20 \
  --plan results/hard-plan.json --output-dir results/calibrated/hard
```

If a bounded departure search cannot find a path with a reduced steering limit, it returns failure instead of falling back to an unconstrained legacy search. The narrow medium map required a less restrictive limit or a different path. The steering margin changes the search problem, not the scene or the final acceptance tolerance.

## Tracking and stopping

The independent physics rollout still requires the trailer axle position error to be at most 5 cm, yaw error at most 3 degrees, and both axle speeds to be at most 0.05 m/s for one second. Collision and articulation limits remain unchanged. The intermediate gear-change gate allows a correctable 0.18 m tractor offset and 0.10 m trailer offset, both headings near the reference, and near-zero speed. This is not a relaxed final docking criterion.

The baseline and calibrated variants are development experiments, not real-vehicle controllers. The NMPC has no explicit obstacle constraints and solver iteration limits remain an important limitation.

## Measured course comparison

The results below reuse exact search-only plans in `docs/benchmarks/calibrated/` and the conservative calibrated predictor. The previous branch's results are the baseline. The four scenes, targets and final docking acceptance criteria are unchanged.

| Course | Equivalent steering cap | Baseline final error | Calibrated final error | Calibrated heading error | Minimum measured clearance | Calibrated status |
|---|---:|---:|---:|---:|---:|---|
| Easy | 20° | 0.008 m | 1.425 m | 0.73° | 0.296 m | Timeout |
| Medium | 26° | 0.021 m | 2.028 m | 1.30° | 0.481 m | Timeout |
| Hard | 20° | 28.395 m | 2.908 m | 0.47° | 0.962 m | Timeout |
| Maneuver | 20° | 35.476 m | 0.866 m | 0.61° | 0.223 m | Timeout |

The calibrated hard run completed the previously stalled curve and approached the dock. The calibrated maneuver run completed the forward-to-reverse gear change and approached the dock. All four runs avoided contact and remained below the 60-degree articulation limit. None passed the 5 cm final docking requirement. The calibrated version therefore improves the two previous failures but regresses the easy and medium docking results. Do not replace the original NMPC with this experimental branch.

The hard and maneuver terminal errors decreased by approximately 90% and 98%, respectively. The remaining stall occurs during low-speed terminal alignment. The solver continues to reach its 45-iteration cap frequently and the calibrated solve time exceeds 200 ms in many offline concurrent simulations. Further terminal tracking and numerical improvements are required. An experimental more aggressive progress/contouring formulation caused a collision in the maneuver course and was rejected. Online curvature correction and forced startup attempts were also tested and are not used by the conservative implementation.

For a reproducible comparison without a new search, use the saved compressed plan:

```bash
python -m truck_trailer.nmpc_benchmark course-easy --planning-limit-deg 20 \
  --plan docs/benchmarks/calibrated/course-easy.json.gz --output-dir results/calibrated/easy
python -m truck_trailer.nmpc_benchmark course-medium --planning-limit-deg 26 \
  --plan docs/benchmarks/calibrated/course-medium.json.gz --output-dir results/calibrated/medium
python -m truck_trailer.nmpc_benchmark course-hard --planning-limit-deg 20 \
  --plan docs/benchmarks/calibrated/course-hard.json.gz --output-dir results/calibrated/hard
python -m truck_trailer.nmpc_benchmark course-maneuver --planning-limit-deg 20 \
  --plan docs/benchmarks/calibrated/course-maneuver.json.gz --output-dir results/calibrated/maneuver
```

The `--preview` option uses the live MuJoCo viewer; on macOS use `mjpython`. Raw numerical comparisons are in [calibrated_nmpc_results.json](calibrated_nmpc_results.json).
