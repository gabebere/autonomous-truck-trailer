"""Closed-loop simulation and metrics."""
from dataclasses import dataclass, field

import numpy as np

from .model import VehicleParams, rk4_step, wrap_angle
from .paths import Path, PathTracker


@dataclass
class SimResult:
    path: Path
    status: str                       # "success", "jackknife", "lost", "timeout"
    t: np.ndarray
    states: np.ndarray                # (N, 4)
    delta: np.ndarray                 # (N-1,) steering actually applied (after clipping)
    errors: np.ndarray                # (N-1, 3) [e_y, e_theta, e_beta]
    direction: np.ndarray             # (N-1,)
    metrics: dict = field(default_factory=dict)


def initial_state(path: Path, lateral=0.0, heading_deg=0.0, beta_deg=0.0, p=VehicleParams()):
    """Start at the path's first point, offset by the given errors.

    beta_deg is measured from the steady-state hitch angle for the path's starting curvature.
    """
    from .lqr import steady_state
    x, y, th = path.start_pose()
    beta_ref, _ = steady_state(path.segments[0].kappa[0], p)
    return np.array([x - np.sin(th) * lateral,
                     y + np.cos(th) * lateral,
                     th + np.deg2rad(heading_deg),
                     beta_ref + np.deg2rad(beta_deg)])


def simulate(path: Path, controller, s0, p=VehicleParams(), dt=0.05, t_max=None, max_lateral=4.0):
    if t_max is None:
        t_max = 2.0 * path.length / controller.speed + 20.0
    tracker = PathTracker(path)
    s = np.array(s0, dtype=float)
    ts, states, deltas, errs, dirs = [0.0], [s], [], [], []
    status, t = "timeout", 0.0
    while t < t_max:
        ref = tracker.update(s)
        if ref is None:
            status = "success"
            break
        v, delta, e_beta = controller(s, ref)
        delta = float(np.clip(delta, -p.delta_max, p.delta_max))
        s = rk4_step(s, (v, delta), dt, p)
        t += dt
        ts.append(t); states.append(s); deltas.append(delta)
        errs.append([ref["e_y"], ref["e_theta"], e_beta]); dirs.append(ref["direction"])
        if abs(s[3]) > p.beta_max:
            status = "jackknife"
            break
        if abs(ref["e_y"]) > max_lateral:
            status = "lost"
            break
    res = SimResult(path, status, np.array(ts), np.array(states), np.array(deltas),
                    np.array(errs).reshape(-1, 3), np.array(dirs))
    res.metrics = compute_metrics(res, dt, p)
    return res


def compute_metrics(res: SimResult, dt, p=VehicleParams()):
    e = res.errors
    xe, ye, the = res.path.end_pose()
    xf, yf, thf, _ = res.states[-1]
    rate = np.diff(res.delta) / dt if len(res.delta) > 1 else np.zeros(1)
    # Ignore the steering jump at a direction change: the truck would stop there anyway.
    rate = rate[np.diff(res.direction) == 0] if len(res.direction) > 1 else rate
    return {
        "status": res.status,
        "time_s": res.t[-1],
        "rms_e_y_m": float(np.sqrt(np.mean(e[:, 0] ** 2))) if len(e) else 0.0,
        "max_e_y_m": float(np.max(np.abs(e[:, 0]))) if len(e) else 0.0,
        "max_beta_deg": float(np.rad2deg(np.max(np.abs(res.states[:, 3])))),
        "rms_delta_deg": float(np.rad2deg(np.sqrt(np.mean(res.delta ** 2)))) if len(res.delta) else 0.0,
        "rms_delta_rate_deg_s": float(np.rad2deg(np.sqrt(np.mean(rate ** 2)))) if len(rate) else 0.0,
        "sat_frac": float(np.mean(np.isclose(np.abs(res.delta), p.delta_max))) if len(res.delta) else 0.0,
        "final_pos_err_m": float(np.hypot(xf - xe, yf - ye)),
        "final_heading_err_deg": float(np.rad2deg(abs(wrap_angle(thf - the)))),
    }
