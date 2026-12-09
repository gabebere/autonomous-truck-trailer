import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truck_trailer.lqr import LQRController, default_weights, error_model, lqr_gain, steady_state
from truck_trailer.model import VehicleParams, dynamics, rk4_step
from truck_trailer.paths import all_paths
from truck_trailer.simulate import initial_state, simulate

P = VehicleParams()


def test_linear_model_matches_numerical_jacobian():
    """The hand-derived error model matches finite differences of the nonlinear dynamics."""
    v, eps = -1.0, 1e-6
    s0 = np.zeros(4)
    J = np.column_stack([(dynamics(s0 + eps * e, (v, 0.0), P) - dynamics(s0 - eps * e, (v, 0.0), P)) / (2 * eps)
                         for e in np.eye(4)])
    Jd = (dynamics(s0, (v, eps), P) - dynamics(s0, (v, -eps), P)) / (2 * eps)
    A, B = error_model(v, P)
    # Error states [e_y, e_theta, e_beta] correspond to [y2, theta2, beta] on a path along x.
    idx = [1, 2, 3]
    assert np.allclose(J[np.ix_(idx, idx)], A, atol=1e-6)
    assert np.allclose(Jd[idx], B.ravel(), atol=1e-6)


def test_reversing_is_open_loop_unstable():
    s = np.array([0.0, 0.0, 0.0, np.deg2rad(5)])
    for _ in range(100):                      # 5 s, wheels straight
        s = rk4_step(s, (-1.0, 0.0), 0.05, P)
    assert abs(s[3]) > np.deg2rad(10)


def test_lqr_stabilizes_reversing():
    Q, R = default_weights()
    _, E = lqr_gain(-1.0, P, Q, R)
    assert np.all(np.real(E) < 0)


def test_steady_state_holds_curvature():
    """At the steady-state hitch angle and steering, the hitch angle doesn't change."""
    kappa = 1 / 15
    beta, delta = steady_state(kappa, P)
    s = np.array([0.0, 0.0, 0.0, beta])
    for v in (-1.0, 1.0):
        assert abs(dynamics(s, (v, delta), P)[3]) < 1e-12


@pytest.mark.parametrize("path", all_paths(), ids=lambda p: p.name)
def test_default_controller_completes_every_path(path):
    ctrl = LQRController(P, 1.0, *default_weights())
    res = simulate(path, ctrl, initial_state(path, 0.5, 5.0, 0.0, P), P)
    assert res.status == "success"
    assert res.metrics["final_pos_err_m"] < 0.1
    assert res.metrics["final_heading_err_deg"] < 1.0
