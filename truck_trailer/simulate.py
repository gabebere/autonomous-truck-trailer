"""Closed-loop simulation and metrics."""
from dataclasses import dataclass, field

import numpy as np

from .lqr import steady_state
from .model import SteeringActuator, VehicleParams, rk4_step, wrap_angle
from .noise import NONE, NoiseModel
from .paths import Path, PathTracker


@dataclass
class SimResult:
    path: Path
    status: str                       # "success", "jackknife", "lost", "timeout"
    t: np.ndarray
    states: np.ndarray                # (N, 4)
    delta: np.ndarray                 # (N-1,) wheel angle reached (rate-limited, before actuator noise)
    errors: np.ndarray                # (N-1, 3) true [e_y, e_theta, e_beta]
    direction: np.ndarray             # (N-1,)
    delta_cmd: np.ndarray = None      # (N-1,) steering commanded by the controller (after clipping)
    metrics: dict = field(default_factory=dict)


def initial_state(path: Path, lateral=0.0, heading_deg=0.0, beta_deg=0.0, p=VehicleParams()):
    """Start at the path's first point, offset by the given errors.

    beta_deg is measured from the steady-state hitch angle for the path's starting curvature.
    """
    x, y, th = path.start_pose()
    beta_ref, _ = steady_state(path.segments[0].kappa[0], p)
    return np.array([x - np.sin(th) * lateral,
                     y + np.cos(th) * lateral,
                     th + np.deg2rad(heading_deg),
                     beta_ref + np.deg2rad(beta_deg)])


def simulate(path: Path, controller, s0, p=VehicleParams(), dt=0.05, t_max=None, max_lateral=4.0,
             noise: NoiseModel = NONE, delta0=0.0):
    """Closed-loop run. With noise, the controller acts on a noisy measurement of the state,
    while the recorded errors and metrics use the true state (how well the truck really tracks)."""
    if t_max is None:
        t_max = 2.0 * path.length / controller.speed + 20.0
    rng = noise.rng()
    meas_tracker = PathTracker(path)     # what the controller believes
    true_tracker = PathTracker(path, auto_advance=False)   # ground truth, for evaluation only
    s = np.array(s0, dtype=float)
    steer = SteeringActuator(p, delta0)            # wheels start straight by default
    ts, states, deltas, cmds, errs, dirs = [0.0], [s], [], [], [], []
    status, t = "timeout", 0.0
    while t < t_max:
        s_meas = noise.measure(s, rng)
        ref = meas_tracker.update(s_meas)
        if ref is None:
            status = "success"
            break
        true_tracker.follow(meas_tracker.seg_idx)       # evaluate against the segment being driven
        true_ref = true_tracker.update(s)
        beta_ref, _ = steady_state(true_ref["kappa"], p)
        true_err = [true_ref["e_y"], true_ref["e_theta"], s[3] - beta_ref]
        v, delta_cmd, _ = controller(s_meas, ref)                       # 1. what the controller asks for
        delta_cmd = float(np.clip(delta_cmd, -p.delta_max, p.delta_max))
        delta = steer.step(delta_cmd, dt)                                # 2. what the wheels can reach
        applied = float(np.clip(noise.actuate(delta, rng), -p.delta_max, p.delta_max))  # 3. actuator error
        s = noise.disturb(rk4_step(s, (v, applied), dt, p), dt, rng)
        t += dt
        ts.append(t); states.append(s); deltas.append(delta); cmds.append(delta_cmd)
        errs.append(true_err); dirs.append(ref["direction"])
        if abs(s[3]) > p.beta_max:
            status = "jackknife"
            break
        if abs(true_err[0]) > max_lateral:
            status = "lost"
            break
    res = SimResult(path, status, np.array(ts), np.array(states), np.array(deltas),
                    np.array(errs).reshape(-1, 3), np.array(dirs), np.array(cmds))
    res.metrics = compute_metrics(res, dt, p)
    return res


def compute_metrics(res: SimResult, dt, p=VehicleParams()):
    e = res.errors
    xe, ye, the = res.path.end_pose()
    xf, yf, thf, _ = res.states[-1]
    cmd = res.delta_cmd if res.delta_cmd is not None else res.delta
    same_dir = np.diff(res.direction) == 0 if len(res.direction) > 1 else np.ones(0, bool)
    # Wheel rate includes the direction-change transition (the rate limit governs it);
    # the command-rate jump at a direction change is ignored: it's a reference switch, not jitter.
    rate = np.diff(res.delta) / dt if len(res.delta) > 1 else np.zeros(0)
    cmd_rate = (np.diff(cmd) / dt)[same_dir] if len(cmd) > 1 else np.zeros(0)
    rms = lambda a: float(np.rad2deg(np.sqrt(np.mean(a ** 2)))) if len(a) else 0.0  # noqa: E731
    lim = p.delta_rate_max
    return {
        "status": res.status,
        "time_s": res.t[-1],
        "rms_e_y_m": float(np.sqrt(np.mean(e[:, 0] ** 2))) if len(e) else 0.0,
        "max_e_y_m": float(np.max(np.abs(e[:, 0]))) if len(e) else 0.0,
        "max_beta_deg": float(np.rad2deg(np.max(np.abs(res.states[:, 3])))),
        "rms_delta_deg": float(np.rad2deg(np.sqrt(np.mean(res.delta ** 2)))) if len(res.delta) else 0.0,
        "rms_delta_rate_deg_s": rms(rate),                  # how fast the wheels actually move
        "rms_cmd_rate_deg_s": rms(cmd_rate),                # how jittery the controller's command is
        "rate_limited_frac": float(np.mean(np.abs(rate) >= 0.99 * lim)) if lim and len(rate) else 0.0,
        "rms_cmd_lag_deg": rms(cmd - res.delta) if len(cmd) else 0.0,   # command vs wheels
        "sat_frac": float(np.mean(np.isclose(np.abs(res.delta), p.delta_max))) if len(res.delta) else 0.0,
        "final_pos_err_m": float(np.hypot(xf - xe, yf - ye)),
        "final_heading_err_deg": float(np.rad2deg(abs(wrap_angle(thf - the)))),
    }
