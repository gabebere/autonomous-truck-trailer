# Spatial trajectory generation and speed freedom

The trajectory generator is separate from Adam's LQR. It does not schedule a mandatory velocity at a mandatory time. Instead, it exports a spatial steering reference, a speed envelope, gear and stop events. A feedback controller can choose its speed within the envelope, subject to the dynamic rate limits and mandatory stops. The current LQR is unchanged and does not yet consume this new interface.

## Steering smoothing

Split the searched path at changes of gear. Within a gear run, replace jumps in the steering command by linear ramps in cumulative tractor distance. The default ramp length is 0.8 m, reduced where neighboring primitives are short. Fit small changes in the original motion lengths and steering angles using bounded least squares to match the full four-dimensional endpoint. Fit each run with forward kinematic integration; for a reverse run, start from the opposite endpoint and reverse the samples.

Check each new sample at a spacing of at most 0.15 m. Reject any collision, articulation violation or sampled minimum clearance reduction beyond 0.02 m. Try a shorter ramp if needed. If no moving blend can be fitted, preserve the original geometric path and require a stop with a stationary steering transition. Adjacent segments share their end/start configuration. A change of gear always requires a stop.

## Speed envelope

Let `s` be cumulative unsigned tractor distance, `delta(s)` be the reference steering, and `beta(s)` be the articulation. The upper bound on speed magnitude is the minimum of:

- Gear speed limit (3 m/s forward, 1 m/s reverse).
- Steering-rate limit: `|v| <= delta_rate_max / |d delta/ds|` where the derivative is nonzero.
- Lateral acceleration: `|v| <= sqrt(a_lat / C)`, with `C = max(|tan(delta)|/Lc, |sin(beta) cos(beta)|/Lt)`. The second term accounts for trailer lateral acceleration relative to tractor speed.

Set the nodal speed limit to zero at each required stop. Propagate acceleration and braking bounds from the stops using `v_next² <= v_prev² + 2*a*ds` and the corresponding backward braking pass. Default acceleration is 0.4 m/s² forward and 0.25 m/s² reverse. Default braking and lateral bounds are 0.5 m/s². The remaining distance must cover v × tau + v²/(2b), with a provisional 0.4 s brake build-up allowance. These generator parameters are conservative relative to the [straight-line bench responses](longitudinal_controls.md), not validated dynamic limits on every curve. The steering-rate limit is 45°/s. The feedback controller is free to choose a lower speed and must separately respect its acceleration, braking and steering-rate constraints. The envelope is not a guarantee of dynamic tracking.

## New compact maneuver course

The additional `course-maneuver` map includes a 63 × 42 m yard, a blind storage lane, fixed side and rear walls, the center barrier and bay 07. From the start at (−6, 9.5) m, all seven standard 1.2 m reverse primitives are blocked by the rear/side walls. The vehicle pulls forward out of the lane and later reverses into the bay.

The new mixed-gear goal-to-start search expands both gears, includes gear in its state bin, and penalizes changes in direction and reverse departure travel. It fits a searched suffix with signed motion lengths, then reverses the sampled route and gear signs. It does not use a geometric connector.

The original direction-change penalty of 0.8 equivalent meters produced 86.77 m and five gear changes. A sweep over the penalty found that 25 and 40 produce one gear change. The new mixed-search default is 40: a switch of gear costs as much as 40 additional meters in the search objective. The new route travels 68.21 m with 4,916 expansions, a single forward-to-reverse transition, peak articulation 42.93°, and 0.271 m estimated minimum gap before smoothing. It is shorter than the original route and requires four fewer stops. The smoothed reference has two same-gear runs and two moving steering blends, with 0.267 m minimum estimated gap. It preserves the exact searched endpoints to numerical tolerance. The penalty is a tunable preference, not a bound on the number of gear changes.

| Course | Smoothed length (m) | Moving blends | Steering-only extra stops | Gear changes | Sampled minimum gap (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Easy | 59.38 | 1 | 0 | 0 | 1.244 |
| Medium | 59.36 | 1 | 0 | 0 | 0.258 |
| Hard | 205.44 | 1 | 0 | 0 | 1.174 |
| Maneuver | 68.21 | 2 | 0 | 1 | 0.267 |

Each exported sample passed static MuJoCo contact checks, local kinematic reconstruction and nodal speed-envelope constraint tests. The original three use the clearance-aware quality paths. Dynamic following of these references is not verified.

## Output and commands

```sh
python -m truck_trailer.trajectory course-hard --quality --output hard-reference.json
python -m truck_trailer.trajectory course-maneuver --search-strategy mixed --output maneuver-reference.json
mjpython -m truck_trailer.trajectory course-maneuver --search-strategy mixed --output maneuver-reference.json --preview
python -m truck_trailer.course_benchmark --case course-maneuver --mode search-only --search-strategy mixed
```

The preview sets reference poses, not simulated time or commanded velocity. The original three-course benchmark remains unchanged unless the new case is selected. To reproduce the original five-change result, pass `--gear-change-penalty 0.8`; the new default is 40.

The JSON contains `segments`, each with a direction and a list of points with cumulative distance, both axle positions and headings, `steering_rad` and unsigned `speed_limit_mps`. The `required_stops` list gives the stop station, reason, steering before and after, and the minimum steering transition time at rest. There are no timestamps or required nominal speeds. The controller may interpolate steering and speed limits within a segment, then handle the stop event before advancing to the next segment. The existing `Plan` API stays compatible with Adam's unmodified controller.
