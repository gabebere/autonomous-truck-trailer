"""LQR controller driving the MuJoCo vehicle. Skipped where MuJoCo isn't installed."""
import numpy as np
import pytest

pytest.importorskip("mujoco")

from truck_trailer.lqr import LQRController, default_weights  # noqa: E402
from truck_trailer.model import VehicleParams  # noqa: E402
from truck_trailer.mujoco_bridge import run_path, to_initial_state, to_state  # noqa: E402
from truck_trailer.paths import straight_path  # noqa: E402
from truck_trailer.simulate import initial_state  # noqa: E402
from truck_trailer.simulation import TruckTrailerSimulator  # noqa: E402

P = VehicleParams()


def test_start_pose_round_trips_through_mujoco():
    s0 = np.array([3.0, -2.0, np.deg2rad(20), np.deg2rad(10)])
    sim = TruckTrailerSimulator("bench")
    try:
        s = to_state(sim.reset(to_initial_state(s0, P)))
    finally:
        sim.close()
    assert np.allclose(s, s0, atol=1e-3)


def test_lqr_reverses_straight_path_in_mujoco():
    path = straight_path()
    ctrl = LQRController(P, 1.0, *default_weights())
    res = run_path(path, ctrl, initial_state(path, 0.5, 5.0, 0.0, P), P)
    assert res.status == "success"
    assert res.metrics["final_pos_err_m"] < 0.1
