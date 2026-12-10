# Path planning and controller handoff

## Run it

Install the requirements in the repository's Python environment, then run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m truck_trailer.planning offset-left --output offset-left.json
mjpython -m truck_trailer.challenges --viewer --playback-rate 4 offset-left
python -m truck_trailer.challenges
```

The planning command computes a reference and writes its points and motion segments. The viewer command opens the manual-driving challenge at four times normal playback. The challenge command measures the fixed-command baseline. Use playback rate 0 for an uncapped viewer. Playback rate changes the pacing of the window. The simulated physics timestep and vehicle speed limits still use simulation time.

## Planning model

The design follows the polygonal-robot report's use of configuration-space search and checks along each move. The state here holds the tractor rear axle position, tractor yaw, and trailer yaw. Instead of translating sideways or rotating in place, the planner integrates forward and reverse motions of the on-axle articulated model. It uses the simulator's wheelbase, hitch-to-axle length, and fixed obstacle geometry.

A local solver first tries centered reverse and a small set of pull-forward-and-reverse sequences. It adjusts each segment's length and steering to meet the goal. Weighted Hybrid A* searches farther when those candidates fail. Steering is bounded to 30 degrees. Hitch articulation is limited to 60 degrees. The planner samples both vehicle footprints every 0.15 m or less and expands their rectangles by 0.06 m. These are sampled geometric checks with a fixed map. Each returned challenge path also passed a separate static contact check in MuJoCo at every returned sample.

| Case | Plan found | Approximate length |
| --- | --- | ---: |
| Straight | Yes | 7.50 m |
| Offset left | Yes | 16.41 m |
| Offset right | Yes | 16.46 m |
| Angled | Yes | 12.94 m |
| Narrow | Yes | 17.56 m |
| Blocked | No. The nominal aligned goal intersects the padded footprint. | — |

The blocked case is still a valid simulation challenge. A failed search or a rejected padded footprint is a statement about this planner and its settings.

## Enclosed container lot

The lot extends the bay 07 scene with a four-wall perimeter, two rows of containers, and marked aisles. The inside of the perimeter is 63 m by 36 m. The center barrier divides the approach into north and south routes.

```sh
python -m truck_trailer.planning lot-north --output lot-north.json
mjpython -m truck_trailer.planning lot-parallel --preview
mjpython -m truck_trailer --scene parking-lot --viewer \
  --start-x 24 --start-y 7.5
```

Use `lot-parallel`, `lot-north`, `lot-south`, or `lot-inner` to plan or preview a different start. The preview plays the reference poses in MuJoCo. Manual driving uses the physics simulator and the normal keyboard controls.

For the outer starts, the planner tries steering-arc lane changes based on the lateral offset from the docking axis. It refines each candidate and checks both footprints along it. If local candidates fail, Hybrid A* uses two-dimensional distance fields to guide its search around obstacles. Its state still includes both headings.

| Start | Method used | Route | Final trailer position error |
| --- | --- | ---: | ---: |
| Inner aisle | Hybrid A* and terminal refinement | 22.50 m | <0.01 m |
| North aisle | Steering-arc connector and refinement | 42.93 m | 0.007 m |
| South aisle | Steering-arc connector and refinement | 42.93 m | 0.007 m |
| Parallel to center barrier | Reversed departure through the south aisle | 58.97 m | <0.001 m |

The parallel case starts with the tractor rear axle at (17.9, 12.4) m and both headings at 90°. The rig points north, parallel to the center barrier. The planner fits a forward departure from the bay to that pose, then reverses the motion sequence. A reversible midpoint update for the trailer lets the reversed reference follow the fitted departure. The resulting route backs through the south aisle to bay 07.

Every returned sample passed the static MuJoCo contact check. These results measure geometric planning. Controller tracking remains a separate test.

## Progressive obstacle courses

The benchmark compares the normal connector-plus-search planner with Hybrid A* without initial connectors. Terminal least-squares refinement remains available in both modes.

| Case | Map and start | Normal planner | Search-only |
| --- | --- | --- | --- |
| course-easy | 63 × 42 m; open north apron, two gate walls; tractor starts at (−10.5, 15.1) m with both headings 180° | 57.78 m, turnaround connector | No route within 30,000-node budget |
| course-medium | 63 × 36 m; blocked north aisle, rig starts parallel to the center wall | 58.97 m, connector | No route within 30,000-node budget |
| course-hard | 209 × 64 m; three alternating walls with north, south, north openings from the bay | No route within budget | No route within budget |

The easy case uses the original docking bay and its gate walls. The north container row is removed and the north perimeter moves from y = 18 m to y = 24 m to provide turning clearance. The rig starts facing the opposite direction to the desired dock heading. A turnaround connector fits a forward departure from the aligned target: a straight, an arc through more than 180°, and a countersteering arc that aligns the trailer at the opposite heading. Reversing the segment order and signed lengths returns a 57.78 m approach. All 388 sampled poses passed static MuJoCo contact checks. Peak articulation is 54.35°. Hybrid A* alone did not return a route within the 30,000-node budget. The old aligned start remains available as `course-easy-aligned` on the revised map to exercise search.

The hard case has a separate geometric witness. It starts with the tractor rear axle at (158.3234, 15) m, tractor heading 0°, and trailer heading approximately 1.347°. The witness integrates a forward departure with radius-12 m arcs and straight segments, then reverses the sampled poses. The 202.79 m route passes all 1,356 static contact checks and reaches the target. Its peak articulation is 27.93°. The search does not receive this witness. It demonstrates geometric feasibility, not dynamic tracking. Reversing the stored samples avoids accumulated error during long, unstable reverse integration.

```sh
python -m truck_trailer.course_benchmark --output-dir benchmark-results
python -m truck_trailer.course_benchmark --mode search-only --max-nodes 5000
mjpython -m truck_trailer.planning course-easy --preview
mjpython -m truck_trailer.planning course-easy-aligned --search-only --preview
mjpython -m truck_trailer.planning course-medium --preview
mjpython -m truck_trailer.course_benchmark --case course-hard --mode search-only --max-nodes 0 --preview-witness
```

The benchmark prints one JSON record per case and mode. It records wall-clock planning time, the configured node budget, nodes expanded when a route is found, path length, terminal errors, peak articulation, and the result of a static MuJoCo contact check. With an output directory it also saves the results and reference points. A no-route result does not establish that a map is infeasible. Increase the budget or change the planner and rerun the same cases to compare results.

The maps are editable MJCF files in `models/scenes/course-*.xml`. All use the same vehicle assets, target and command limits. Preserve the benchmark cases when adding new variants.

## Controller interface

Call `plan_path(sim)` after resetting the selected challenge. The planner returns a `Plan` or `None`. Its points use world meters and radians, with forward along tractor heading. Both axle centers and both headings are included. `s_m` is cumulative traveled distance and increases in either gear. `direction` is 1 for forward, −1 for reverse, and 0 for the initial point. The direction and `steering_rad` describe the interval ending at that point. The `motions` array gives the same path as signed distance and steering segments.

The follower reads the current simulator `Observation` and returns `ControlCommand(velocity_cmd, steering_cmd)`, using m/s and radians. It chooses speeds, stops at direction changes, and handles steering-rate limits and tracking error. Plug that function into `run_challenge(case, controller)` to score the actual MuJoCo run. The planner supplies geometric references. The current path checks place the vehicle at each path sample and evaluate contact there. Tracking under acceleration, slip, and actuator lag requires a follower test.

[Hybrid A* reference](https://ai.stanford.edu/~ddolgov/dolgov08gppSTAIR.html)
