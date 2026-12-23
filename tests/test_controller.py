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
    for _ in range(200):                      # 10 s, wheels straight; pole at +v/L2 = 0.125 /s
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


def test_noise_free_model_matches_baseline():
    """NoiseModel() with all zeros gives exactly the noise-free result."""
    from truck_trailer.noise import NoiseModel
    path = all_paths()[1]
    ctrl = LQRController(P, 1.0, *default_weights())
    s0 = initial_state(path, 0.5, 5.0, 0.0, P)
    a = simulate(path, ctrl, s0, P)
    b = simulate(path, ctrl, s0, P, noise=NoiseModel(seed=3))
    assert np.allclose(a.states, b.states)


def test_noise_is_reproducible_with_seed():
    from truck_trailer.noise import PRESETS
    path = all_paths()[0]
    ctrl = LQRController(P, 1.0, *default_weights())
    s0 = initial_state(path, 0.5, 5.0, 0.0, P)
    a = simulate(path, ctrl, s0, P, noise=PRESETS["medium"].with_seed(1))
    b = simulate(path, ctrl, s0, P, noise=PRESETS["medium"].with_seed(1))
    c = simulate(path, ctrl, s0, P, noise=PRESETS["medium"].with_seed(2))
    assert np.allclose(a.states, b.states)
    n = min(len(a.states), len(c.states))          # different seeds can finish on different steps
    assert not np.allclose(a.states[:n], c.states[:n])


@pytest.mark.parametrize("path", all_paths(), ids=lambda p: p.name)
def test_medium_noise_still_completes_every_path(path):
    from truck_trailer.noise import PRESETS
    ctrl = LQRController(P, 1.0, *default_weights())
    res = simulate(path, ctrl, initial_state(path, 0.5, 5.0, 0.0, P), P, noise=PRESETS["medium"])
    assert res.status == "success"
    assert res.metrics["final_pos_err_m"] < 0.2


def test_wheel_rate_never_exceeds_limit():
    from truck_trailer.noise import PRESETS
    path = all_paths()[1]
    ctrl = LQRController(P, 1.0, *default_weights())
    res = simulate(path, ctrl, initial_state(path, 0.5, 5.0, 0.0, P), P, noise=PRESETS["high"])
    rate = np.abs(np.diff(np.concatenate([[0.0], res.delta]))) / 0.05
    assert rate.max() <= P.delta_rate_max + 1e-9
    assert np.max(np.abs(res.delta)) <= P.delta_max + 1e-12


def test_steering_actuator_ramps():
    from truck_trailer.model import SteeringActuator
    act = SteeringActuator(P)
    steps = [act.step(np.deg2rad(20), 0.05) for _ in range(10)]
    assert np.isclose(np.rad2deg(steps[0]), 2.25)          # 45 deg/s * 0.05 s
    assert np.isclose(np.rad2deg(steps[-1]), 20.0)          # reached after 9 steps


def test_no_rate_limit_means_wheels_follow_command():
    from dataclasses import replace
    p = replace(P, delta_rate_max=None)
    path = all_paths()[1]
    ctrl = LQRController(p, 1.0, *default_weights())
    res = simulate(path, ctrl, initial_state(path, 0.5, 5.0, 0.0, p), p)
    assert np.allclose(res.delta, res.delta_cmd)
