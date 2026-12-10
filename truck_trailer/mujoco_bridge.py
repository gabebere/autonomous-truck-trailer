"""Run the LQR path follower on the MuJoCo vehicle.

The controller and path tracker are the same ones used in the kinematic sim. Only the
"plant" changes: instead of integrating the kinematic model, each 0.05 s step sends a
speed and steering command to MuJoCo and reads back the observation.

    observation -> state [x2, y2, theta2, beta] -> path errors -> LQR -> ControlCommand

MuJoCo applies its own steering limits (30 deg, 45 deg/s), so the kinematic sim's
SteeringActuator isn't used here.
"""
import time
from math import cos, sin

import numpy as np

from .model import VehicleParams
from .paths import Path, PathTracker
from .simulate import SimResult, compute_metrics
from .simulation import CONTROL_PERIOD, ControlCommand, InitialState, TruckTrailerSimulator


def to_state(obs):
    """MuJoCo observation -> our state [trailer axle x, y, trailer heading, hitch angle]."""
    return np.array([obs.trailer_x, obs.trailer_y, obs.trailer_heading, obs.articulation_angle])


def to_initial_state(s, p=VehicleParams()):
    """Our state -> MuJoCo's InitialState, which places the truck by its rear axle.
    The hitch sits over the truck's rear axle, one trailer length ahead of the trailer axle."""
    x2, y2, th2, beta = s
    return InitialState(tractor_x=x2 + p.L2 * cos(th2), tractor_y=y2 + p.L2 * sin(th2),
                        tractor_heading=th2 + beta, trailer_heading=th2)


def run_path(path: Path, controller, s0, p=VehicleParams(), scene="bench", t_max=None,
             max_lateral=4.0, viewer=False, playback_rate=1.0):
    """Drive one path in MuJoCo. Returns a SimResult, like the kinematic simulate().

    viewer=True opens the MuJoCo window (on macOS, run the script with mjpython).
    playback_rate: 1 = real time, 0 = as fast as possible.
    """
    dt = CONTROL_PERIOD
    if t_max is None:
        t_max = 2.0 * path.length / controller.speed + 20.0
    sim = TruckTrailerSimulator(scene)
    window = None
    try:
        obs = sim.reset(to_initial_state(s0, p))
        if viewer:
            import mujoco.viewer
            window = mujoco.viewer.launch_passive(sim.model, sim.data)
        tracker = PathTracker(path)
        s = to_state(obs)
        ts, states, deltas, cmds, errs, dirs = [0.0], [s], [], [], [], []
        status, t = "timeout", 0.0
        while t < t_max:
            if window is not None and not window.is_running():
                status = "closed"
                break
            ref = tracker.update(s)
            if ref is None:
                status = "success"
                break
            v, delta_cmd, e_beta = controller(s, ref)
            delta_cmd = float(np.clip(delta_cmd, -p.delta_max, p.delta_max))
            step_start = time.monotonic()
            obs = sim.step(ControlCommand(velocity_cmd=v, steering_cmd=delta_cmd))
            if window is not None:
                window.sync()
                if playback_rate > 0:
                    time.sleep(max(0.0, dt / playback_rate - (time.monotonic() - step_start)))
            s = to_state(obs)
            t += dt
            ts.append(t); states.append(s); deltas.append(obs.steering_angle); cmds.append(delta_cmd)
            errs.append([ref["e_y"], ref["e_theta"], e_beta]); dirs.append(ref["direction"])
            if obs.collision:
                status = "collision"
                break
            if abs(s[3]) > p.beta_max:
                status = "jackknife"
                break
            if abs(ref["e_y"]) > max_lateral:
                status = "lost"
                break
    finally:
        if window is not None:
            window.close()
        sim.close()
    res = SimResult(path, status, np.array(ts), np.array(states), np.array(deltas),
                    np.array(errs).reshape(-1, 3), np.array(dirs), np.array(cmds))
    res.metrics = compute_metrics(res, dt, p)
    return res
