"""Run the LQR path follower on all representative paths and save plots.

    python scripts/run_scenarios.py
    python scripts/run_scenarios.py --lateral 1.0 --heading 10 --beta 5 --speed 1.5
"""
import argparse
import sys
from pathlib import Path as FsPath

ROOT = FsPath(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from truck_trailer.lqr import LQRController, default_weights, lqr_gain  # noqa: E402
from truck_trailer.model import VehicleParams  # noqa: E402
from truck_trailer.paths import all_paths  # noqa: E402
from truck_trailer.plotting import plot_result  # noqa: E402
from truck_trailer.simulate import initial_state, simulate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=1.0, help="driving speed [m/s]")
    ap.add_argument("--lateral", type=float, default=0.5, help="initial lateral offset [m]")
    ap.add_argument("--heading", type=float, default=5.0, help="initial heading error [deg]")
    ap.add_argument("--beta", type=float, default=0.0, help="initial hitch angle error [deg]")
    ap.add_argument("--out", default=str(ROOT / "outputs"), help="folder for plots")
    args = ap.parse_args()

    p = VehicleParams()
    Q, R = default_weights()
    ctrl = LQRController(p, args.speed, Q, R)
    K, E = lqr_gain(-args.speed, p, Q, R)
    print(f"Reverse gains K = {np.round(K, 3)}  (e_y, e_theta, e_beta)")
    print(f"Closed-loop eigenvalues = {np.round(E, 3)}\n")

    out = FsPath(args.out)
    out.mkdir(exist_ok=True)
    header = f"{'path':18s} {'status':9s} {'rms e_y':>8s} {'max e_y':>8s} {'max|β|':>7s} {'δ rate':>7s} {'sat':>5s} {'end pos':>8s} {'end hdg':>8s}"
    print(header)
    print("-" * len(header))
    for path in all_paths():
        s0 = initial_state(path, args.lateral, args.heading, args.beta, p)
        res = simulate(path, ctrl, s0, p)
        m = res.metrics
        print(f"{path.name:18s} {m['status']:9s} {m['rms_e_y_m']:7.3f}m {m['max_e_y_m']:7.3f}m "
              f"{m['max_beta_deg']:6.1f}° {m['rms_delta_rate_deg_s']:5.1f}°/s {m['sat_frac']:5.2f} "
              f"{m['final_pos_err_m']:7.3f}m {m['final_heading_err_deg']:7.2f}°")
        plot_result(res, p, out=out / f"{path.name}.png")
    print(f"\nPlots saved to {out}/")


if __name__ == "__main__":
    main()
