"""Collision-checked local alignment recovery for the pedal NMPC.

A terminal pose can be unreachable within the remaining reverse distance.
This explicitly adds a forward alignment maneuver followed by a straight
reverse. It does not replace or modify the global Hybrid A* search.
"""
from math import cos, sin, tan, hypot, isfinite, radians

import numpy as np
from scipy.optimize import least_squares

from .planning import Motion, PlanningMap, Pose, Plan, _advance, _path, wrap
from .trajectory import EnvelopeConfig, SpatialTrajectory, generate_trajectory
from .simulation import STEERING_LIMIT, TruckTrailerSimulator


def alignment_recovery(sim: TruckTrailerSimulator, steering_limit_rad: float = radians(20),
                       minimum_clearance: float = .2, runway_m: float = 0.) -> tuple[Plan, SpatialTrajectory] | None:
    """Fit a bounded forward pull-out to an aligned pose, then reverse straight.

    The start is the live measured state. Test possible staging distances
    from nearest to farthest. Reject any candidate that fails sampled
    full-vehicle collision/clearance or endpoint checks. Return no command
    when there is insufficient staging space.
    """
    if (not isfinite(steering_limit_rad) or not 0 < steering_limit_rad <= STEERING_LIMIT
            or not isfinite(minimum_clearance) or minimum_clearance < 0
            or not isfinite(runway_m) or runway_m < 0):
        raise ValueError("invalid recovery limits")
    obs = sim.observe()
    if abs(obs.velocity) > .035 or obs.collision or sim.target_pose is None:
        return None
    world = PlanningMap(sim)
    start = Pose(obs.tractor_x, obs.tractor_y, obs.tractor_heading, obs.trailer_heading)
    if not world.is_clear(start):
        return None
    gx, gy, yaw = sim.target_pose
    goal = Pose(gx + world.hitch_length*cos(yaw), gy + world.hitch_length*sin(yaw), yaw, yaw)
    n = 5
    for pull in (6., 8., 10., 12., 15., 18.):
        stage = Pose(goal.tractor_x+pull*cos(yaw), goal.tractor_y+pull*sin(yaw), yaw, yaw)
        distance = (stage.tractor_x-start.tractor_x)*cos(yaw)+(stage.tractor_y-start.tractor_y)*sin(yaw)
        if distance < 1.:
            continue
        seed = np.r_[np.full(n, distance/n), np.zeros(n)]

        def integrate(params):
            pose = start
            for ds, steer in zip(params[:n], params[n:]):
                for _ in range(12):
                    pose = _advance(pose, ds/12, tan(steer)/world.wheelbase, world.hitch_length)
            return pose

        def residual(params):
            pose = integrate(params)
            return np.r_[pose.tractor_x-stage.tractor_x, pose.tractor_y-stage.tractor_y,
                         4*wrap(pose.tractor_heading-yaw), 8*wrap(pose.trailer_heading-yaw),
                         .002*(params-seed)]

        fit = least_squares(residual, seed, bounds=(
            np.r_[np.full(n,.15), np.full(n,-steering_limit_rad)],
            np.r_[np.full(n,distance), np.full(n,steering_limit_rad)]),
            max_nfev=80, ftol=1e-10)
        if np.linalg.norm(residual(fit.x)[:4]) > .005:
            continue
        motions = [Motion(float(a),float(b)) for a,b in zip(fit.x[:n],fit.x[n:])]
        plan = _path(start, motions+([Motion(runway_m,0.)] if runway_m>0 else [])+[Motion(-(pull+runway_m),0.)], world, 0)
        if plan is None:
            continue
        end = plan.points[-1]
        if hypot(end.trailer_x-gx,end.trailer_y-gy)>.01 or abs(wrap(end.trailer_heading-yaw))>radians(.2):
            continue
        try:
            ref = generate_trajectory(plan, world, EnvelopeConfig(steering_limit_rad=steering_limit_rad))
        except ValueError:
            continue
        if (ref.minimum_clearance_m is not None and ref.minimum_clearance_m >= minimum_clearance
                and len(ref.segments)==2 and ref.segments[0].direction==1 and ref.segments[1].direction==-1):
            return plan,ref
    return None
