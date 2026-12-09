# Simplifications log

Every simplification we make in the simulator and controller, why it's acceptable for now, and what would make us revisit it. Add an entry whenever we cut a corner, and update or remove it when we lift one.

**Last updated:** 2026-12-09 (noise added)

## Vehicle model

| # | Simplification | Why it's OK for now | Revisit when |
|---|---|---|---|
| M1 | **Kinematic model only.** No masses, inertias, forces or tire models; wheels roll without slipping (`truck_trailer/model.py`). | Backing up happens at walking pace, where sideways tire forces are tiny and the no-slip assumption holds. This is the standard model in the reversing literature. | Speeds above ~15–20 km/h, slippery surfaces, or moving to a physics simulator like MuJoCo (see M1 note below). |
| M2 | **2D planar motion.** Flat ground, no roll, pitch or suspension. | Reversing maneuvers happen on flat yards and docks. | Slopes, ramps, or uneven terrain. |
| M3 | **Bicycle model.** Each axle is a single wheel on the centerline; Ackermann steering geometry is ignored. | Standard for path following. Left and right wheels differ only slightly at these steering angles. | Detailed wheel-level modeling, or tire wear and scrub matter. |
| M4 | **Hitch directly over the truck's rear axle** (on-axle, `M₁ = 0`). | Simplest form of the equations; fifth-wheel semitrailers are close to this. | Modeling a pickup with a ball hitch behind the axle. The off-axle equations are in `docs/kinematics.md`. |
| M5 | **One trailer.** | It's the target problem. | Doubles or road trains: each extra trailer adds one heading state. |
| M6 | **Dimensions match the MuJoCo truck on `main`**: `L₁ = 3.6 m`, `L₂ = 8 m`, steering limit 30°, steering rate 45°/s, hitch limit 70° (see `docs/parameters.md`). | Lets the controller designed here run on the MuJoCo vehicle without retuning. | The MuJoCo model changes, or we pick a real vehicle. |

## Inputs and actuation

| # | Simplification | Why it's OK for now | Revisit when |
|---|---|---|---|
| A1 | **Steering angle `δ` is the only control input.** Speed is held constant (1 m/s by default); the path segment decides whether we drive forward or reverse. | Path following is a steering problem. Speed control is a separate, simpler loop. | We want to slow down for tight turns, or control throttle and brake. |
| A2 | **Direction changes are instant.** The speed flips sign between segments, with no stopping or acceleration. | The kinematic model doesn't care how long the stop takes; only the path does. | Timing matters, or we add speed dynamics. |
| A3 | **Steering is a pure rate limiter**: the wheels move toward the command at up to 45°/s (`SteeringActuator` in `model.py`), clipped at ±30°, starting straight. No servo lag beyond that, and the wheel angle is held constant within each 0.05 s step. | Matches the MuJoCo simulator's steering limit. Without noise the controller only needs ~3–5°/s, so the limit rarely binds. | Matching a real actuator: add a first-order lag, or substeps for a smoother wheel-angle profile. |

## Sensing

| # | Simplification | Why it's OK for now | Revisit when |
|---|---|---|---|
| S1 | **No delay, and no filtering of the measured state.** The controller sees the full state each step, either exactly (default) or with noise added (`truck_trailer/noise.py`), but never late and never filtered. | Lets us test the controller on its own, then see the raw effect of noise. | Adding real sensors: add latency, and a filter or estimator (e.g. a Kalman filter) to smooth the measurements. |
| S2 | **Noise is additive, Gaussian and white**: independent each 0.05 s step, with fixed standard deviations per sensor grade. Process noise is a random walk on the trailer heading and hitch angle only. | The standard starting assumption; it shows how noise passes through the gains. | Modeling specific sensors: GNSS noise is correlated over time, sensors can drift or have bias, and wheel slip affects position too. |
| S3 | **Noise levels are rough guesses** for low, medium and high sensor grades (e.g. medium: 5 cm position, 0.5° heading and hitch angle). | Good enough to compare sources and trends. | We pick actual sensors: use their datasheet values. |

## Controller

| # | Simplification | Why it's OK for now | Revisit when |
|---|---|---|---|
| C1 | **Linearized about a straight path.** The LQR design uses the small-angle error model. | Works well near the path; the tests and random-start sweep pass at 100% with the default weights. | Tighter turns or larger starting errors where performance drops. |
| C2 | **One fixed gain K per driving direction**, designed for one speed. | Curvature is handled by feedforward, which keeps curves accurate without gain scheduling. | Varying speed or tight curves: add gain scheduling over speed and curvature. |
| C3 | **Steering angle and rate limits handled by clipping**, not inside the design. The LQR doesn't know about either. | Saturation is rare with the default weights and no noise. With noise the command is clipped by the rate limit 40–80% of the time, but tracking still holds. | Aggressive tuning, large starting errors or noise: add δ as a state with δ̇ as the input (rate-aware LQR), filtering, or MPC. |
| C4 | **No integral action.** | No constant biases exist in the simulation. | Adding steering bias, slopes, or model mismatch: use LQI. |
| C5 | **Continuous-time LQR run in a discrete loop** (`dt = 0.05 s`, steering held constant between steps). | The control rate is much faster than the closed-loop dynamics (slowest mode ~15 s). | Lower control rates, or a real controller with a fixed cycle time. |

## Paths and task

| # | Simplification | Why it's OK for now | Revisit when |
|---|---|---|---|
| P1 | **Paths are hand-defined**, built from lines, arcs and clothoid transitions (`truck_trailer/paths.py`). No path planner. | Lets us test the controller on known, representative cases. | Backing to arbitrary goals or around obstacles: add a planner. |
| P2 | **The trailer axle is the tracked point**, in both forward and reverse. | When reversing, where the trailer goes is what matters. | Forward driving where the truck's path matters more. |
| P3 | **Paths are assumed feasible.** Curvatures are chosen so the steady hitch angle stays well below the jackknife limit; nothing checks this automatically. | We designed the four paths by hand. | Generating paths automatically. |
| P4 | **No obstacles or boundaries.** | Focus on tracking first. | Docking into a bay with walls, or collision checks. |

## Notes

**M1 and moving to MuJoCo.** The controller is designed on the kinematic model, but it only needs the error state and outputs a steering angle, so it can run on a dynamic model unchanged. At low speed the dynamic vehicle behaves almost kinematically and the controller should work; the main adaptations are measuring the state from the simulator, mapping `δ` to the steering actuators, and handling actuator lag beyond the rate limit (A3).
