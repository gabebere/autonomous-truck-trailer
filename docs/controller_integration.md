# LQR integration with the MuJoCo planning platform

The integration combines Adam's controller branch at `2c17106` with the goal-to-start Hybrid A* planner at `ee3e418`. Both original branches remain intact. The merge retains the complete controller, kinematic simulator, noise and tuning studies, and the latest planning scenarios and search options.

## Closed-loop interface

1. `plan_path(sim, search_only=True, search_strategy="departure")` computes a geometric `Plan`.
2. `plan_to_path(plan)` splits the plan at direction changes and samples the trailer-axle curve at approximately 0.05 m. It calculates reference trailer heading and curvature.
3. `PlannedPathFollower` reads the actual MuJoCo trailer-axle position, heading and hitch angle through `to_state()`.
4. The LQR corrects lateral, trailer-heading and articulation errors. Its straight-path linearization uses fixed gains for forward and reverse, with curvature-based steady-turn feedforward. It commands signed speed and steering.
5. `TruckTrailerSimulator.step()` applies the actuator adapter and advances the physical simulation by 0.05 s.
6. `run_challenge()` measures the actual pose, contact, articulation, clearance, and docking hold.

The LQR uses the same 3.6 m wheelbase, 8 m hitch-to-trailer-axle distance, and positive tractor-minus-trailer articulation convention as the simulator and planner. The simulator enforces steering and steering-rate limits. The controller uses ground-truth simulated pose measurements for this integration, not an integrated camera/LiDAR state estimator.

## Reproduce the baseline

Install the combined requirements and run from the repository root.

```sh
python -m pip install -r requirements.txt
TRUCK_TRAILER_TEST_RENDER=1 mjpython -m pytest tests
python -m truck_trailer.course_benchmark --mode search-only --search-strategy departure --lqr --output-dir benchmark-results
```

For one actual physics run and a view of the path:

```sh
mjpython -m truck_trailer.planning course-medium --search-only --lqr --preview --playback-rate 4
```

Without `--lqr`, the viewer only sets the reference poses. With `--lqr`, the vehicle's motion comes from the physical model. The planner command's `stopped_at_end` status does not establish docking. The benchmark uses the stricter `run_challenge` success test.

## Verified baseline with the unchanged LQR law

| Case | Physics outcome | Final trailer position error (m) | Heading error (deg) | Peak articulation (deg) |
| --- | --- | ---: | ---: | ---: |
| Straight | Timeout after stopping beyond target | 0.391 | <0.01 | <0.01 |
| Offset left | Collision | 4.901 | 10.99 | 24.26 |
| Angled | Timeout after stopping beyond target | 0.379 | 1.44 | 23.33 |
| Easy (search-only) | Articulation limit | 31.113 | 164.00 | 60.18 |
| Medium (search-only) | Timeout | 0.374 | 3.54 | 54.66 |
| Hard (search-only) | Timeout | 0.364 | 0.31 | 52.73 |

The medium and hard cases reach the vicinity of the bay without obstacle contact. Their root-mean-square lateral tracking error is approximately 0.366 m and 0.186 m, respectively. Neither meets the 0.05 m docking tolerance. The easy path exceeds the 60-degree articulation limit during the first turn. The planner still passes static contact checks on all three references.

Known limitations: the follower requests full speed until the end of the segment, resulting in roughly 0.4 m of endpoint overshoot; its steady-turn curvature feedforward does not use the planner's actual transient articulation and steering; it does not account for steering slew or tracking clearance when selecting speed. The LQR control law and tuning remain Adam's original implementation. These results distinguish successful interface integration from successful autonomous docking.
