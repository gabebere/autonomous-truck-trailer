# Docking challenges

Each case uses the single-axle trailer and the bay 07 target. The goal is the trailer axle pose. The start is at rest. Positions are in meters and headings in degrees in this table.

| Case | Tractor rear axle (x, y) | Tractor / trailer heading | Scene feature |
| --- | --- | --- | --- |
| Straight | −9.00, 0.00 | 0° / 0° | Centered reference start |
| Offset left | −9.00, 0.55 | 0° / −4° | Lateral offset and hitch angle |
| Offset right | −9.00, −0.55 | 0° / 4° | Mirror of offset left |
| Angled | −9.17, 1.90 | 17° / 12° | Trailer axle starts roughly as far along the bay axis as the straight case |
| Narrow | −9.00, 0.22 | 0° / 0° | 3.20 m between the container faces |
| Blocked | 1.50, 0.00 | 0° / 0° | Barrier partly crosses the straight approach, outside the final parked footprint |

Both the start and final parked footprints are clear in all six cases. The baseline applies −0.75 m/s with centered steering for 10 s, then requests zero speed for up to 2 s. It stops the evaluation on contact, excessive articulation, or successful docking. To dock, hold trailer position error within 0.05 m and heading error within 3° for 1 s while both axle centers move at no more than 0.05 m/s. Articulation may reach 60°. The runner measures obstacle clearance in top view at each 50 ms control step. Actual contact is reported by the physics engine across its finer steps.

## Run the cases

```sh
python -m truck_trailer.challenges
python -m truck_trailer.challenges offset-left offset-right
mjpython -m truck_trailer.challenges --viewer narrow
```

Use `python` instead of `mjpython` to open the viewer on Linux. The viewer starts at the challenge pose and uses the same keys as the main simulator. The headless command prints JSON with the terminal status, axle pose, errors, peak articulation, and minimum clearance.

## Connect a controller

Call `run_challenge(CHALLENGES["offset-left"], controller)`. The controller receives the current `Observation` and the target `(x, y, heading)`. It returns a `ControlCommand`. The default timeout for a supplied controller is 35 s. Use a fresh controller instance for each case if it stores history.

## Baseline results

| Case | Outcome | Trailer position error at end | Heading error | Minimum sampled clearance |
| --- | --- | ---: | ---: | ---: |
| Straight | Docked | 0.009 m | 0.002° | 1.53 m |
| Offset left | Contact | 6.14 m | 4.81° | 0.00 m |
| Offset right | Contact | 6.14 m | 4.80° | 0.00 m |
| Angled | Timeout | 0.92 m | 4.38° | 0.39 m |
| Narrow | Timeout | 0.22 m | 0.002° | 0.13 m |
| Blocked | Contact | 16.19 m | 0.00° | 0.00 m |

For contact cases, the final error is measured when the runner detects contact and ends the trial. These results describe the fixed-command baseline.
