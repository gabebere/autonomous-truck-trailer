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
| Offset left | Yes | 16.50 m |
| Offset right | Yes | 16.48 m |
| Angled | Yes | 12.94 m |
| Narrow | Yes | 17.56 m |
| Blocked | No. The nominal aligned goal intersects the padded footprint. | — |

The blocked case is still a valid simulation challenge. A failed search or a rejected padded footprint is a statement about this planner and its settings.

## Controller interface

Call `plan_path(sim)` after resetting the selected challenge. The planner returns a `Plan` or `None`. Its points use world meters and radians, with forward along tractor heading. Both axle centers and both headings are included. `s_m` is cumulative traveled distance and increases in either gear. `direction` is 1 for forward, −1 for reverse, and 0 for the initial point. The direction and `steering_rad` describe the interval ending at that point. The `motions` array gives the same path as signed distance and steering segments.

The follower reads the current simulator `Observation` and returns `ControlCommand(velocity_cmd, steering_cmd)`, using m/s and radians. It chooses speeds, stops at direction changes, and handles steering-rate limits and tracking error. Plug that function into `run_challenge(case, controller)` to score the actual MuJoCo run. The planner supplies geometric references. The current path checks place the vehicle at each path sample and evaluate contact there. Tracking under acceleration, slip, and actuator lag requires a follower test.

[Hybrid A* reference](https://ai.stanford.edu/~ddolgov/dolgov08gppSTAIR.html)
