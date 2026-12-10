"""Run the LQR path follower in MuJoCo on the four test paths, next to the kinematic sim.

Needs the Python 3.13 environment (.venv-mujoco):

    python scripts/run_mujoco.py                                  # all four paths, headless
    mjpython scripts/run_mujoco.py --viewer --path circle         # watch one in the MuJoCo window
    mjpython scripts/run_mujoco.py --viewer --playback-rate 4     # four times real time
"""
import argparse
import sys
from pathlib import Path as FsPath

ROOT = FsPath(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from truck_trailer.lqr import LQRController, default_weights  # noqa: E402
from truck_trailer.model import VehicleParams  # noqa: E402
from truck_trailer.mujoco_bridge import run_path  # noqa: E402
from truck_trailer.paths import all_paths  # noqa: E402
from truck_trailer.plotting import plot_result  # noqa: E402
from truck_trailer.simulate import initial_state, simulate  # noqa: E402


def main():
    paths = {p.name: p for p in all_paths()}
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", choices=list(paths), help="run one path (default: all four)")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo window (use mjpython)")
    ap.add_argument("--playback-rate", type=float, default=1.0, help="viewer speed; 0 = uncapped")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--lateral", type=float, default=0.5)
    ap.add_argument("--heading", type=float, default=5.0)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "mujoco"))
    args = ap.parse_args()
    out = FsPath(args.out)
    out.mkdir(parents=True, exist_ok=True)

    p = VehicleParams()
    ctrl = LQRController(p, args.speed, *default_weights())
    print(f"Start offset {args.lateral} m / {args.heading}° / β {args.beta}°, speed {args.speed} m/s\n")
    print(f"{'path':18s} {'sim':10s} {'status':10s} {'rms e_y':>8s} {'max e_y':>8s} {'max|β|':>7s} "
          f"{'δ rate':>8s} {'end pos':>8s} {'end hdg':>8s}")
    print("-" * 94)
    for name in ([args.path] if args.path else paths):
        path = paths[name]
        s0 = initial_state(path, args.lateral, args.heading, args.beta, p)
        runs = {"kinematic": simulate(path, ctrl, s0, p),
                "mujoco": run_path(path, ctrl, s0, p, viewer=args.viewer, playback_rate=args.playback_rate)}
        for sim, res in runs.items():
            m = res.metrics
            print(f"{name if sim == 'kinematic' else '':18s} {sim:10s} {m['status']:10s} {m['rms_e_y_m']:7.3f}m "
                  f"{m['max_e_y_m']:7.3f}m {m['max_beta_deg']:6.1f}° {m['rms_delta_rate_deg_s']:6.1f}°/s "
                  f"{m['final_pos_err_m']:7.3f}m {m['final_heading_err_deg']:7.2f}°")
        plot_result(runs["mujoco"], p, title=f"{name} in MuJoCo: {runs['mujoco'].status}", out=out / f"{name}.png")
    print(f"\nMuJoCo plots saved to {out}/")


if __name__ == "__main__":
    main()
