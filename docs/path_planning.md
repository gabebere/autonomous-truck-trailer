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

The benchmark compares the normal connector-plus-search planner, improved goal-to-start Hybrid A*, and the original direct Hybrid A*. Terminal least-squares refinement of searched motions remains available in search-only mode.

| Case | Map and start | Original planner (before improvement) | Improved search-only |
| --- | --- | --- | --- |
| course-easy | 63 × 42 m; open north apron, two gate walls; tractor starts at (−10.5, 15.1) m with both headings 180° | 57.78 m, turnaround connector | 60.67 m, 176 nodes |
| course-medium | 63 × 36 m; blocked north aisle, rig starts parallel to the center wall | 58.97 m, connector | 59.15 m, 39 nodes |
| course-hard | 209 × 64 m; three alternating walls with north, south, north openings from the bay | No route within budget | 195.68 m, 216 nodes |

The easy case uses the original docking bay and its gate walls. The north container row is removed and the north perimeter moves from y = 18 m to y = 24 m to provide turning clearance. The rig starts facing the opposite direction to the desired dock heading. A turnaround connector fits a forward departure from the aligned target: a straight, an arc through more than 180°, and a countersteering arc that aligns the trailer at the opposite heading. Reversing the segment order and signed lengths returns a 57.78 m approach. All 388 sampled poses passed static MuJoCo contact checks. Peak articulation is 54.35°. The original direct Hybrid A* did not return a route within the 30,000-node budget; the improved departure search does. The old aligned start remains available as `course-easy-aligned` on the revised map to exercise search.

The hard case has a separate geometric witness. It starts with the tractor rear axle at (158.3234, 15) m, tractor heading 0°, and trailer heading approximately 1.347°. The witness integrates a forward departure with radius-12 m arcs and straight segments, then reverses the sampled poses. The 202.79 m route passes all 1,356 static contact checks and reaches the target. Its peak articulation is 27.93°. The search does not receive this witness. It demonstrates geometric feasibility, not dynamic tracking. Reversing the stored samples avoids accumulated error during long, unstable reverse integration.

```sh
python -m truck_trailer.course_benchmark --mode search-only --search-strategy departure --output-dir benchmark-results
python -m truck_trailer.course_benchmark --mode search-only --search-strategy legacy
mjpython -m truck_trailer.planning course-easy --search-only --preview
mjpython -m truck_trailer.planning course-easy-aligned --search-only --preview
mjpython -m truck_trailer.planning course-medium --search-only --preview
mjpython -m truck_trailer.planning course-hard --search-only --preview
mjpython -m truck_trailer.course_benchmark --case course-hard --mode search-only --max-nodes 0 --preview-witness
```

The benchmark prints one JSON record per case and mode. It records wall-clock planning time, the configured node budget, nodes expanded when a route is found, path length, terminal errors, peak articulation, and the result of a static MuJoCo contact check. With an output directory it also saves the results and reference points. A no-route result does not establish that a map is infeasible. Increase the budget or change the planner and rerun the same cases to compare results.

The maps are editable MJCF files in `models/scenes/course-*.xml`. All use the same vehicle assets, target and command limits. Preserve the benchmark cases when adding new variants.

## Improved goal-to-start Hybrid A*

For an on-axle trailer, articulation evolves as `dβ/dt = v(tan(δ)/Lc − sin(β)/Lt)`. Near alignment with zero steering, the error decays in forward travel and grows in reverse. The improved search begins at the aligned docking pose and explores forward-driving motion primitives until it reaches the measured starting configuration. It then reverses the validated path samples and the signed movement lengths, preserving steering angle. This avoids reintegrating an unstable long reverse trajectory. For the three benchmark paths, the first stored pose matches the actual start within 1 micrometer in position and 1 microradian in heading.

The weighted priority uses the existing obstacle-aware distance fields, plus a penalty of 1.5 times absolute articulation and, within 20 m of the target, 4 times tractor heading error (radians). The search uses forward-only edges, seven steering angles and longer primitives. It retains the existing 0.15 m collision sampling spacing and 0.06 m footprint margin. It refines up to nine searched terminal motions with bounded least squares, using the same forward integration as the search, and rechecks the entire path. The method does not use a predefined lane-change, turnaround or parallel connector. It is not globally optimal or complete. For some problems a path may require a forward/reverse gear change; auto search can fall back to the legacy direct search using the remaining node budget.

| Parameter | Original | Improved |
| --- | ---: | ---: |
| Motion length | 1.2 m | 4.8 m |
| Steering samples | 7 (10° spacing) | 7 (10° spacing) |
| Position bins | 0.55 m | 0.55 m |
| Tractor / trailer heading bins | 6° / 4° | 6° / 4° |
| Heuristic weight in enclosed map | 4 | 6 |
| Search direction | Start to dock, both gears | Dock to start, forward only |

All three maps and initial configurations were held fixed. With 30,000 nodes allowed, the original search failed on all three courses. The improved search returned routes in 176, 39, and 216 expanded nodes respectively. It passed static MuJoCo contact checks at 410, 401, and 1,311 poses. Peak articulation was 57.81°, 54.73°, and 47.73°. The hard route is shorter than the independent witness, but has greater peak articulation. Geometric feasibility does not establish closed-loop tracking.

Tune the departure search with these command-line options (angles are in degrees):

```sh
python -m truck_trailer.course_benchmark --mode search-only --search-strategy departure \
  --motion-length 3.6 --steering-steps 6 --xy-resolution 0.4 \
  --tractor-yaw-resolution 5 --trailer-yaw-resolution 3 --heuristic-weight 6
```

`steering-steps` counts samples on each side of zero, so 6 means thirteen angles. Changes to the steering samples and state bins affect different parts of the algorithm. The motion length controls the distance between search nodes, not collision sampling. The `legacy` strategy keeps original parameters for reproducible comparison. Increasing only the original primitive length to 4.8 m still returned no route in all three cases at 30,000 nodes. Reproduce this ablation with `--search-strategy legacy --legacy-motion-length 4.8 --mode search-only` on the benchmark. The `departure` strategy uses only the new search. `auto` uses departure search on bounded maps and retains a direct-search fallback. Without `--search-only`, the original geometric connectors can still be tried before search.

## Clearance-aware path quality

The baseline expands collision-free primitives with a length and steering cost. It does not distinguish a path that passes 0.1 m from an obstacle from one with several meters of space. The quality-cost search retains the 0.06 m local-axis padding and 60° articulation bound, and adds a soft distance-weighted preference.

For each sample, compute a conservative separation estimate `d` from the entire tractor and trailer envelope to every obstacle rectangle. For a pair of rectangles, the maximum separating-axis projection gap is a lower bound on Euclidean separation. Take the minimum over every vehicle-obstacle pair. This is a sampled planning metric, not a guarantee of continuous or dynamic clearance.

The modified cumulative cost is the approximate integral of

```text
1 + w_c * max(0, 1 - d / d_pref)^2 + w_b * (beta / beta_limit)^2
```

over distance, plus the previous steering-magnitude penalty per motion. Mixed-gear departure search also adds a configurable gear-change penalty (default 40 equivalent meters) per switch. This is exposed through `--gear-change-penalty`. The quality benchmark reports the number of switches and their evaluated cost. The legacy algorithm retains its original search cost. The clearance term is zero at or above the preferred distance; it is finite in narrow aisles. A high articulation term discourages large hitch angles. The weighted heuristic and endpoint fit remain unchanged.

The `--quality` mode tests three profiles (original, moderate, full) within a shared expansion budget. It evaluates complete endpoint-fitted routes with the same quality objective and selects the least-cost candidate with sampled minimum clearance no worse than the baseline, when baseline exists. It does not establish the globally shortest or safest path. The full profile is 2.5 m preferred clearance, clearance weight 10, articulation weight 1; the moderate profile uses 2.0 m, 6, 0.8. The baseline and other profiles remain available for comparison.

| Case | Baseline length (m) | Quality length (m) | Baseline min. gap (m) | Quality min. gap (m) |
| --- | ---: | ---: | ---: | ---: |
| Easy | 60.67 | 59.38 | 0.081 | 1.255 |
| Medium | 59.15 | 59.37 | 0.152 | 0.260 |
| Hard | 195.68 | 205.44 | 0.083 | 1.152 |

All paths above pass the static MuJoCo contact checks. On the hard course, a lower-weight single-search alternative (1.5 m, 4, 0.5) returns 194.52 m, 0.273 m estimated minimum gap, and 36.98° peak articulation. The default quality portfolio's high-clearance hard route has 53.68° peak articulation. These illustrate the trade-off among distance, gap, and articulation.

```sh
python -m truck_trailer.course_benchmark --mode search-only --quality --output-dir quality-results
mjpython -m truck_trailer.planning course-hard --quality --preview
mjpython -m truck_trailer.planning course-hard --search-only --preferred-clearance 1.5 --clearance-weight 4 --articulation-weight 0.5 --preview
```

Quality costs apply to the bounded-map departure search and disable predefined connectors. The `--quality` flag selects the portfolio; specifying weights without that flag runs one weighted search. The benchmark reports sampled min/mean estimated gap, distance below preferred clearance, steering variation, and objective. The model, collision constraints, start configurations, and controller are unchanged.

## Path versus velocity

A `Plan` is a spatial reference: both axle positions, both headings, signed direction, steering reference and cumulative distance. Each `Motion` stores signed distance and steering. There are no timestamps, velocity or acceleration values. The follower selects speed and braking; the present LQR requests a constant signed speed until its endpoint. Preview pacing does not represent physical velocity.

The separate [spatial trajectory generator](trajectory_generation.md) now smooths steering and assigns upper speed bounds along the path without forcing a timing law. The controller retains velocity freedom. The original Plan remains unchanged.

## Controller interface

Call `plan_path(sim)` after resetting the selected challenge. The planner returns a `Plan` or `None`. Its points use world meters and radians, with forward along tractor heading. Both axle centers and both headings are included. `s_m` is cumulative traveled distance and increases in either gear. `direction` is 1 for forward, −1 for reverse, and 0 for the initial point. The direction and `steering_rad` describe the interval ending at that point. The `motions` array gives the same path as signed distance and steering segments.

The follower reads the current simulator `Observation` and returns `ControlCommand(velocity_cmd, steering_cmd)`, using m/s and radians. It chooses speeds, stops at direction changes, and handles steering-rate limits and tracking error. Plug that function into `run_challenge(case, controller)` to score the actual MuJoCo run. The planner supplies geometric references. The current path checks place the vehicle at each path sample and evaluate contact there. Tracking under acceleration, slip, and actuator lag requires a follower test.

[Hybrid A* reference](https://ai.stanford.edu/~ddolgov/dolgov08gppSTAIR.html)

For the integrated LQR, actual MuJoCo runs and baseline metrics, see [controller integration](controller_integration.md). Use `--lqr` together with `--search-only` to drive the updated search paths.
