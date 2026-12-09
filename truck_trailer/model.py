"""Kinematic truck + on-axle trailer model (see docs/kinematics.md).

State  s = [x2, y2, theta2, beta]   trailer axle position, trailer heading, hitch angle
Input  u = (v, delta)               truck rear-axle speed (negative = reversing), steering angle
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VehicleParams:
    """Defaults match the MuJoCo truck on main (see docs/parameters.md)."""
    L1: float = 3.6                                # truck wheelbase [m]
    L2: float = 8.0                                # hitch to trailer axle [m]
    delta_max: float = np.deg2rad(30.0)            # steering limit [rad]
    delta_rate_max: float | None = np.deg2rad(45.0)  # steering rate limit [rad/s]; None = instant
    beta_max: float = np.deg2rad(70.0)             # hitch joint limit; the simulation stops here [rad]


@dataclass
class SteeringActuator:
    """Steering with memory: each step the wheels turn toward the commanded angle, but no
    faster than delta_rate_max. Mirrors the MuJoCo simulator's steering rate limit."""
    p: VehicleParams
    delta: float = 0.0               # current wheel angle [rad]; trucks start with wheels straight

    def step(self, delta_cmd, dt):
        target = float(np.clip(delta_cmd, -self.p.delta_max, self.p.delta_max))
        if self.p.delta_rate_max is None:
            self.delta = target
        else:
            max_change = self.p.delta_rate_max * dt
            self.delta += float(np.clip(target - self.delta, -max_change, max_change))
        return self.delta


def wrap_angle(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def dynamics(s, u, p: VehicleParams):
    """Trailer-centered kinematics: returns ds/dt."""
    _, _, th2, beta = s
    v, delta = u
    return np.array([
        v * np.cos(beta) * np.cos(th2),
        v * np.cos(beta) * np.sin(th2),
        v / p.L2 * np.sin(beta),
        v * np.tan(delta) / p.L1 - v / p.L2 * np.sin(beta),
    ])


def rk4_step(s, u, dt, p: VehicleParams):
    """Advance the state by dt with RK4. Steering is clipped to the vehicle's limit."""
    v, delta = u
    u = (v, float(np.clip(delta, -p.delta_max, p.delta_max)))
    k1 = dynamics(s, u, p)
    k2 = dynamics(s + dt / 2 * k1, u, p)
    k3 = dynamics(s + dt / 2 * k2, u, p)
    k4 = dynamics(s + dt * k3, u, p)
    return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def truck_points(s, p: VehicleParams):
    """Points for drawing: trailer axle, hitch (= truck rear axle), truck front axle."""
    x2, y2, th2, beta = s
    th1 = th2 + beta
    hitch = np.array([x2 + p.L2 * np.cos(th2), y2 + p.L2 * np.sin(th2)])
    front = hitch + p.L1 * np.array([np.cos(th1), np.sin(th1)])
    return np.array([x2, y2]), hitch, front
