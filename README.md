# autonomous-truck-trailer

Simulating a truck autonomously backing up with a trailer. Two approaches are planned: classical control (LQR, started here) and reinforcement learning.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python scripts/run_scenarios.py    # LQR on the four test paths; plots go to outputs/
python scripts/tune_lqr.py         # Q/R sweep with a trade-off plot
python scripts/visualize_paths.py  # path overview + an animated GIF per path, and outputs/index.html
python scripts/noise_study.py      # how the controller copes with sensor, process and actuator noise
python scripts/rate_limit_study.py # how slow the steering can be before tracking breaks down
pytest                             # tests
```

`run_scenarios.py` takes `--lateral`, `--heading`, `--beta` (starting errors) and `--speed`.

## Layout

| Path | Contents |
|---|---|
| `truck_trailer/model.py` | Kinematic truck + trailer model and RK4 integrator |
| `truck_trailer/paths.py` | Path builder (lines, arcs, clothoids), the four test paths, path tracking |
| `truck_trailer/lqr.py` | Linearized error model, LQR gains, curvature feedforward |
| `truck_trailer/simulate.py` | Closed-loop simulation and metrics |
| `truck_trailer/noise.py` | Measurement, process and actuator noise models with sensor-grade presets |
| `truck_trailer/plotting.py` | Result plots |
| `truck_trailer/animation.py` | Path overview figure and top-down GIF animations |
| `docs/kinematics.md` | Derivation of the kinematic model ([PDF](docs/kinematics.pdf)) |
| `docs/lqr-tuning.md` | How to tune the controller |
| `docs/simplifications.md` | Every simplification we've made and when to revisit it |
| `docs/parameters.md` | Every system parameter in both sims: fixed vs ours to choose |

## Test paths

All are driven in reverse unless noted:

1. **Straight:** 40 m straight line.
2. **Arc into straight:** smooth 90° turn (R = 15 m, clothoid transitions) into a 20 m straight.
3. **Circle:** full circle, R = 20 m.
4. **Direction change:** pull forward 20 m, then reverse through a smooth 90° turn (R = 12 m) into a bay.
