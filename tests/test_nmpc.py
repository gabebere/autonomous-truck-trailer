"""NMPC contracts and physics smoke test; LQR is not involved."""
import math
from pathlib import Path

from truck_trailer.nmpc import NMPCConfig
from truck_trailer.nmpc_benchmark import run


def test_straight_docking_with_pedals(tmp_path: Path):
    result = run("straight", tmp_path, timeout=30., record_state=True)
    assert result["status"] == "docked"
    assert result["position_error_m"] <= .05
    assert result["heading_error_deg"] <= 3
    assert not result["collision"]
    assert result["fallbacks"] == 0
    import csv
    with (tmp_path / "history.csv").open() as file:
        rows = list(csv.DictReader(file))
    import numpy as np
    with np.load(tmp_path / "states.npz") as recording:
        assert len(recording["qpos"]) == len(rows)
        assert np.isfinite(recording["qpos"]).all()
    assert any(float(r["acceleration_cmd"]) > .1 for r in rows)
    assert any(float(r["brake_cmd"]) > .1 for r in rows)
    for r in rows:
        a,b,delta = (float(r[k]) for k in ("acceleration_cmd","brake_cmd","steering_cmd"))
        assert 0 <= a <= .4 + 1e-6 and 0 <= b <= 1.2 + 1e-6
        assert a*b == 0.0
        assert math.isfinite(delta) and abs(delta) <= math.pi/6 + 1e-6


def test_invalid_mpc_period():
    import pytest
    with pytest.raises(ValueError):
        NMPCConfig(period_s=.17)
