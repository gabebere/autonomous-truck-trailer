"""LQR path-following controller (basic approach).

Error state  e = [e_y, e_theta, e_beta]
  e_y      lateral offset of the trailer axle from the path (left positive)
  e_theta  trailer heading error
  e_beta   hitch angle minus the steady-state hitch angle for the path's curvature

Linearized about a straight path at constant speed v (v < 0 when reversing):
  d/dt e_y     = v * e_theta
  d/dt e_theta = (v / L2) * e_beta
  d/dt e_beta  = -(v / L2) * e_beta + (v / L1) * delta

Control law:  delta = delta_ff(kappa) - K @ e
  delta_ff is the steering that holds the path's curvature with zero error (feedforward).
  K is one fixed LQR gain per driving direction (forward / reverse).
"""
from dataclasses import dataclass

import control
import numpy as np

from .model import VehicleParams


def error_model(v, p: VehicleParams):
    A = np.array([[0.0, v, 0.0],
                  [0.0, 0.0, v / p.L2],
                  [0.0, 0.0, -v / p.L2]])
    B = np.array([[0.0], [0.0], [v / p.L1]])
    return A, B


def bryson(max_e_y, max_e_theta_deg, max_e_beta_deg, max_delta_deg):
    """Bryson's rule: weight = 1 / (largest acceptable value)^2."""
    Q = np.diag([1 / max_e_y ** 2,
                 1 / np.deg2rad(max_e_theta_deg) ** 2,
                 1 / np.deg2rad(max_e_beta_deg) ** 2])
    R = np.array([[1 / np.deg2rad(max_delta_deg) ** 2]])
    return Q, R


def default_weights():
    """Baseline: 0.5 m lateral, 10 deg heading, 15 deg hitch angle error, 30 deg steering (the MuJoCo limit)."""
    return bryson(0.5, 10.0, 15.0, 30.0)


def lqr_gain(v, p: VehicleParams, Q, R):
    """Returns (K, closed-loop eigenvalues) for speed v."""
    A, B = error_model(v, p)
    K, _, E = control.lqr(A, B, Q, R)
    return np.asarray(K).ravel(), E


def steady_state(kappa, p: VehicleParams):
    """Hitch angle and steering that follow curvature kappa exactly (on-axle hitch)."""
    beta_ref = np.arctan(p.L2 * kappa)
    delta_ff = np.arctan(p.L1 * kappa / np.sqrt(1 + (p.L2 * kappa) ** 2))
    return beta_ref, delta_ff


@dataclass
class LQRController:
    p: VehicleParams
    speed: float
    Q: np.ndarray
    R: np.ndarray

    def __post_init__(self):
        self.K = {d: lqr_gain(d * self.speed, self.p, self.Q, self.R)[0] for d in (+1, -1)}

    def __call__(self, s, ref):
        """ref comes from PathTracker.update. Returns (v, delta, e_beta)."""
        beta_ref, delta_ff = steady_state(ref["kappa"], self.p)
        e = np.array([ref["e_y"], ref["e_theta"], s[3] - beta_ref])
        d = ref["direction"]
        delta = delta_ff - self.K[d] @ e
        return d * self.speed, delta, e[2]
