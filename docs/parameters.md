# System parameters

Every parameter that defines the system, for both simulators:

- **Kinematic sim**: this branch's `truck_trailer/` package (model, LQR, paths, noise).
- **MuJoCo sim**: the teammate's simulator on `main` (`models/` and `truck_trailer/simulation.py`).

Parameters are split into two groups:

1. **Set by the system.** Properties of the vehicle and the simulator. We don't tune these; the kinematic sim must **match** the MuJoCo values so the controller is designed for the right truck.
2. **Ours to choose.** Controller, path, scenario and test settings. These are design decisions we tune.

**Last updated:** 2026-12-09. MuJoCo values read from `origin/main` at commit `1e856ca`.

The kinematic sim's defaults now match the MuJoCo values for every parameter both sims use (✓).

---

## 1. Set by the system

### 1a. Vehicle geometry: used by both sims, must match

| Parameter | Symbol | Kinematic sim | MuJoCo sim | Where it's set |
|---|---|---|---|---|
| Truck wheelbase (rear axle → front axle) | `L₁` | 3.6 m ✓ | **3.6 m** | Kin: `VehicleParams.L1` · MJ: `front_left_knuckle` pos in `tractor.xml` |
| Trailer length (hitch → trailer axle) | `L₂` | 8.0 m ✓ | **8.0 m** | Kin: `VehicleParams.L2` · MJ: `trailer_axle` site in `trailer.xml` |
| Hitch offset behind truck rear axle | `M₁` | 0 (on-axle) | 0 (on-axle) | Kin: assumed in the equations · MJ: `trailer` body at the tractor-axle frame |
| Steering angle limit | `δ_max` | 30° ✓ | **30°** (command clamp) | Kin: `VehicleParams.delta_max` · MJ: `STEERING_LIMIT` in `simulation.py` |
| Steering rate limit | `δ̇_max` | 45°/s ✓ | **45°/s** | Kin: `VehicleParams.delta_rate_max`, applied by `SteeringActuator` · MJ: `STEERING_RATE` |
| Hitch angle physical limit | `β_lim` | 70° stop condition ✓ | **±70°** joint range | Kin: `VehicleParams.beta_max` · MJ: `hitch_yaw` range in `trailer.xml` |
| Speed range | `v` | unlimited (we drive at ±1.0 m/s) | **−1.0 to +3.0 m/s** | MJ: `VELOCITY_LIMITS` |

Notes:
- MuJoCo's steering servos can physically reach ±0.65 rad (37°), but the simulator clamps commands to 30°. **30° is the value the controller must respect.**
- MuJoCo's reverse speed limit of 1.0 m/s means our default speed of 1.0 m/s is already at the limit.
- MuJoCo refuses to start with a hitch angle above 60° (`reset()`).

### 1b. Vehicle geometry: MuJoCo only (the bicycle model doesn't use them)

| Parameter | Value | Where it's set |
|---|---|---|
| Track width (left ↔ right wheel centers) | 2.0 m | Wheel body positions `y = ±1` in `tractor.xml`, `trailer.xml` |
| Wheel radius | 0.5 m | `tire` default class in `settings.xml` |
| Wheel width | 0.32 m | `tire` default class (`size=".5 .16"`) |
| Steering geometry | Ackermann (per-wheel angles from the target curvature) | `_apply_actuators` in `simulation.py` |

### 1c. Mass, inertia and contact: MuJoCo only

The kinematic sim ignores these (simplification M1). They matter for whether MuJoCo behaves kinematically at low speed.

| Parameter | Value | Where it's set |
|---|---|---|
| Tractor mass (body) | 6,140 kg | `tractor.xml` inertial |
| Tractor wheels | 4 × 200 kg | `tractor.xml` |
| Steering knuckles | 2 × 30 kg | `tractor.xml` |
| Trailer mass (body, loaded container) | 14,600 kg | `trailer.xml` inertial |
| Trailer wheels | 2 × 200 kg | `trailer.xml` |
| **Total** | **≈ 22,000 kg** | |
| Tractor yaw inertia | 14,700 kg·m² | `tractor.xml` diaginertia |
| Trailer yaw inertia | 169,000 kg·m² | `trailer.xml` diaginertia |
| Hitch joint damping | 120 N·m·s/rad | `hitch_yaw` in `trailer.xml` |
| Tire friction (vehicle / ground) | 1.05 / 0.95 | `settings.xml` defaults |
| Wheel spin damping | 3 N·m·s/rad | `tire` default class |
| Steering knuckle damping | 150 N·m·s/rad | `knuckle` default class |

### 1d. Actuators: MuJoCo only

| Parameter | Value | Where it's set |
|---|---|---|
| Steering servo gains | kp = 60,000, kv = 1,600 | `actuators.xml` |
| Steering servo force limit | ±20,000 | `actuators.xml` |
| Drive motor torque limit (rear wheels) | ±12,000 N·m | `actuators.xml` |
| Wheel-speed controller gain | 8,500 | `DRIVE_GAIN` in `simulation.py` |
| Driven wheels | Rear tractor axle only | `actuators.xml` |

### 1e. Simulator timing

| Parameter | Kinematic sim | MuJoCo sim | Where it's set |
|---|---|---|---|
| Control period (controller runs every…) | 0.05 s | 0.05 s ✓ | Kin: `simulate(dt=…)` · MJ: `CONTROL_PERIOD` |
| Actuator update period | every control step (0.05 s) | 0.01 s | MJ: `ACTUATOR_PERIOD` |
| Physics / integration step | 0.05 s (RK4) | 0.002 s (implicit fast) | Kin: `rk4_step` · MJ: `settings.xml` `timestep` |

The control periods match, so the same controller runs at the same rate in both.

### 1f. Scene: MuJoCo yard only

| Parameter | Value | Where it's set |
|---|---|---|
| Docking target (trailer axle, bay 07) | (−24.5, 0) m, heading 0 | `bay_07_goal` site in `yard.xml` |
| Obstacles | Dock wall, two containers, barrier, bay lines | `yard.xml` |

---

## 2. Ours to choose

### 2a. Controller (LQR)

| Parameter | Current value | Where it's set | Notes |
|---|---|---|---|
| Driving speed | 1.0 m/s | `LQRController.speed`, script `--speed` | Must stay within MuJoCo's −1.0 m/s reverse limit |
| Bryson limit: lateral error | 0.5 m | `default_weights()` in `lqr.py` | Sets `Q[e_y]` = 1/0.5² = 4 |
| Bryson limit: heading error | 10° | `default_weights()` | `Q[e_θ]` ≈ 32.8 |
| Bryson limit: hitch angle error | 15° | `default_weights()` | `Q[e_β]` ≈ 14.6 |
| Bryson limit: steering | 30° | `default_weights()` | Follows `δ_max`; gives R ≈ 3.65 |
| R multiplier `ρ` | 1 | `tune_lqr.py` sweep | Overall aggressiveness |
| Hitch-angle weight multiplier `q_β` | 1 | `tune_lqr.py` sweep | |
| Gains | One fixed K per direction; reverse K = [−1.05, 8.11, −3.84] | `LQRController` | Recomputed from `L₁`, `L₂`, speed, Q, R |
| Curvature feedforward | On | `steady_state()` | Uses `L₁` and `L₂`, so it must match the vehicle |

### 2b. Paths

| Parameter | Current value | Where it's set |
|---|---|---|
| Path sample spacing | 0.05 m | `DS` in `paths.py` |
| Straight path length | 40 m | `straight_path()` |
| Arc into straight | 5 m lead-in, R = 15 m, 90°, 20 m straight | `arc_into_straight_path()` |
| Circle radius | 20 m | `circle_path()` |
| Direction change | 20 m forward, then R = 12 m 90° turn + 12 m straight in reverse | `direction_change_path()` |
| Clothoid transition length | 6 m | `smooth_turn(transition=…)` |
| Tracker search window | 1 m back, 10 m ahead | `PathTracker(back=20, ahead=200)` samples |

**Feasibility depends on the vehicle.** The steady hitch angle on a curve is `atan(L₂/R)`. With MuJoCo's `L₂ = 8 m`:

| Path radius | Steady β (L₂ = 5 m, old) | Steady β (L₂ = 8 m, current) | Steady δ (MuJoCo, L₁ = 3.6 m) |
|---|---|---|---|
| 20 m (circle) | 14° | 22° | 9° |
| 15 m (arc) | 18° | 28° | 12° |
| 12 m (direction change) | 23° | 34° | 14° |

All of them stay within the 30° steering limit and well below the 70° hitch limit, but the longer trailer means larger hitch angles. That leaves less margin before a jackknife.

### 2c. Scenarios and stop conditions

| Parameter | Current value | Where it's set |
|---|---|---|
| Initial lateral offset | 0.5 m | `--lateral` in the scripts |
| Initial heading error | 5° | `--heading` |
| Initial hitch angle error | 0° | `--beta` |
| Initial wheel angle | 0° (straight) | `simulate(delta0=…)` |
| "Lost" threshold | 4 m lateral error | `simulate(max_lateral=…)` |
| Timeout | 2 × path length / speed + 20 s | `simulate(t_max=…)` |
| Jackknife stop | 70° | `VehicleParams.beta_max`: the MuJoCo joint limit |
| Random-start ranges (tuning sweep) | ±1.5 m, ±15°, ±10° | `tune_lqr.py` |

### 2d. Noise (kinematic sim only for now)

| Preset | Position | Heading | Hitch angle | Yaw disturbance | Steering noise |
|---|---|---|---|---|---|
| low | 2 cm | 0.2° | 0.2° | 0.2°/√s | 0.1° |
| medium | 5 cm | 0.5° | 0.5° | 0.5°/√s | 0.3° |
| high | 10 cm | 1.0° | 1.0° | 1.0°/√s | 0.5° |

Set in `PRESETS` in `truck_trailer/noise.py`. These are rough sensor-grade guesses (simplification S3). Replace them with datasheet values once sensors are chosen. MuJoCo has no noise injection; its sensor outputs (lidar, camera, IMU) are exact.

---

## Before running the controller in MuJoCo

Done: the kinematic sim now uses the MuJoCo geometry, steering limits and hitch limit, and the gains and tuning sweep have been rerun (`docs/lqr-tuning.md`).

Still different, by design (see `docs/simplifications.md`): MuJoCo has mass, tire contact, Ackermann steering and a steering servo; the kinematic sim has none of these.
