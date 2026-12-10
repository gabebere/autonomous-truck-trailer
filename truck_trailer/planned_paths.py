"""Follow Gabe's planned routes with the LQR controller in MuJoCo.

planning.plan_path() returns a Plan: a list of poses (both axles, both headings) with the
gear for each step. Our controller follows a Path: segments of trailer-axle samples, each
driven in one direction. plan_to_path() converts one to the other:

  1. split the points wherever the gear changes (forward <-> reverse),
  2. resample each piece to our 0.05 m spacing along the trailer axle's track,
  3. compute the heading curvature kappa (used for the controller's feedforward).

PlannedPathFollower then has the interface run_challenge() expects,
controller(observation, target) -> ControlCommand, so the docking challenges score it.
"""
from dataclasses import dataclass, field

import numpy as np

from .lqr import LQRController, default_weights
from .model import VehicleParams, wrap_angle
from .mujoco_bridge import to_state
from .paths import DS, Path, PathTracker, Segment
from .planning import Plan, plan_path
from .simulation import ControlCommand, TruckTrailerSimulator


def _segment(points, direction) -> Segment | None:
    x = np.array([q.trailer_x for q in points])
    y = np.array([q.trailer_y for q in points])
    theta = np.unwrap([q.trailer_heading for q in points])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    keep = np.concatenate([[True], np.diff(s) > 1e-9])          # drop repeated points
    x, y, theta, s = x[keep], y[keep], theta[keep], s[keep]
    if s[-1] < DS:
        return None
    grid = np.linspace(0.0, s[-1], int(round(s[-1] / DS)) + 1)
    xr, yr, thr = np.interp(grid, s, x), np.interp(grid, s, y), np.interp(grid, s, theta)
    h = grid[1] - grid[0]
    # Heading change per unit distance along the trailer's heading: reversing moves the
    # trailer backwards along its heading, hence the sign.
    kappa = direction * np.gradient(thr, h)
    return Segment(xr, yr, wrap_angle(thr), kappa, int(direction))


def plan_to_path(plan: Plan, name="planned") -> Path:
    """Split the plan at gear changes and resample each piece into one of our segments."""
    pts = plan.points
    segments, start = [], 0
    for i in range(1, len(pts)):
        last = i == len(pts) - 1
        if last or pts[i + 1].direction != pts[i].direction:
            seg = _segment(pts[start:i + 1], pts[i].direction)
            if seg is not None:
                segments.append(seg)
            start = i                       # the next piece starts where this one ended
    return Path(name, segments)


def plan_case(challenge) -> Plan | None:
    """Run Gabe's planner from a challenge's start pose."""
    sim = TruckTrailerSimulator(challenge.scene)
    try:
        sim.reset(challenge.start)
        return plan_path(sim)
    finally:
        sim.close()


@dataclass
class PlannedPathFollower:
    """LQR on a planned path, with the interface run_challenge() expects.

    Drives the path at a constant speed and requests zero speed once the trailer passes the
    end of the last segment. Records the path-tracking errors it saw.
    """
    path: Path
    p: VehicleParams = field(default_factory=VehicleParams)
    speed: float = 1.0
    errors: list = field(default_factory=list)       # [e_y, e_theta, e_beta] per step
    finished: bool = False

    def __post_init__(self):
        self.ctrl = LQRController(self.p, self.speed, *default_weights())
        self.tracker = PathTracker(self.path)
        self.finished = self.finished or not self.path.segments
        self._last_delta = 0.0

    def __call__(self, observation, _target):
        if not self.finished:
            s = to_state(observation)
            ref = self.tracker.update(s)
            if ref is None:
                self.finished = True
            else:
                v, delta, e_beta = self.ctrl(s, ref)
                self._last_delta = float(np.clip(delta, -self.p.delta_max, self.p.delta_max))
                self.errors.append([ref["e_y"], ref["e_theta"], e_beta])
                return ControlCommand(velocity_cmd=v, steering_cmd=self._last_delta)
        return ControlCommand(velocity_cmd=0.0, steering_cmd=self._last_delta)


_PATH_COLORS = {1: (0.2, 0.45, 0.9, 1.0), -1: (0.95, 0.55, 0.1, 1.0)}   # forward blue, reverse orange


def _draw_path(scene, path, every=4):
    """Draw the planned trailer-axle path on the ground in the MuJoCo viewer."""
    import mujoco
    for seg in path.segments:
        for i in range(0, len(seg.x) - every, every):
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                np.zeros(9), np.array(_PATH_COLORS[seg.direction], dtype=np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.04,
                                 np.array([seg.x[i], seg.y[i], 0.03]),
                                 np.array([seg.x[i + every], seg.y[i + every], 0.03]))
            scene.ngeom += 1


def drive_plan(sim, plan, *, speed=1.0, viewer=False, playback_rate=1.0) -> dict:
    """Drive a plan in MuJoCo with the LQR, starting from the simulator's current state.

    viewer=True opens the MuJoCo window (use mjpython on macOS), draws the planned path and
    keeps the window open after the run until it is closed.
    """
    import time
    from math import degrees, hypot
    from .simulation import CONTROL_PERIOD

    path = plan_to_path(plan)
    follower = PlannedPathFollower(path, speed=speed)
    target = sim.target_pose
    obs = sim.observe()
    window = None
    if viewer:
        import mujoco.viewer
        window = mujoco.viewer.launch_passive(sim.model, sim.data)
        if sim.parking_bounds:
            left, right, bottom, top = sim.parking_bounds
            with window.lock():
                window.cam.lookat[:] = ((left + right) / 2, (bottom + top) / 2, 0)
                window.cam.azimuth, window.cam.elevation = 90, -70
                window.cam.distance = 1.25 * max(right - left, top - bottom)
        _draw_path(window.user_scn, path)
    try:
        status, stopped = "timeout", 0
        for _ in range(int((2 * plan.length_m / speed + 30) / CONTROL_PERIOD)):
            if window is not None and not window.is_running():
                status = "window_closed"
                break
            step_start = time.monotonic()
            obs = sim.step(follower(obs, target))
            if window is not None:
                window.sync()
                if playback_rate > 0:
                    time.sleep(max(0.0, CONTROL_PERIOD / playback_rate - (time.monotonic() - step_start)))
            if obs.collision:
                status = "collision"
                break
            if abs(obs.articulation_angle) > np.deg2rad(60):
                status = "articulation_limit"
                break
            stopped = stopped + 1 if follower.finished and abs(obs.velocity) < 0.05 else 0
            if stopped >= 20:
                status = "stopped_at_end"
                break
        e = np.array(follower.errors) if follower.errors else np.zeros((1, 3))
        result = {
            "status": status,
            "elapsed_s": obs.time,
            "position_error_m": hypot(obs.trailer_x - target[0], obs.trailer_y - target[1]),
            "heading_error_deg": degrees(abs((obs.trailer_heading - target[2] + np.pi) % (2 * np.pi) - np.pi)),
            "tracking_rms_m": float(np.sqrt(np.mean(e[:, 0] ** 2))),
            "tracking_max_m": float(np.abs(e[:, 0]).max()),
        }
        if window is not None and window.is_running():
            print(f"{result['status']} at t = {obs.time:.1f} s. Close the MuJoCo window to exit.", flush=True)
            while window.is_running():
                window.sync()
                time.sleep(0.05)
        return result
    finally:
        if window is not None:
            window.close()
