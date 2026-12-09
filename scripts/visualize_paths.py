"""Overview of the reference paths, plus an animated GIF of the LQR controller driving each one.

    python scripts/visualize_paths.py
    python scripts/visualize_paths.py --no-anim                  # overview only
    python scripts/visualize_paths.py --lateral 1.0 --heading 10
"""
import argparse
import sys
from pathlib import Path as FsPath

ROOT = FsPath(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from truck_trailer.animation import animate_result, plot_paths_overview  # noqa: E402
from truck_trailer.lqr import LQRController, default_weights  # noqa: E402
from truck_trailer.model import VehicleParams  # noqa: E402
from truck_trailer.paths import all_paths  # noqa: E402
from truck_trailer.simulate import initial_state, simulate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-anim", action="store_true", help="only draw the path overview")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--lateral", type=float, default=0.5)
    ap.add_argument("--heading", type=float, default=5.0)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    out = FsPath(args.out)
    out.mkdir(exist_ok=True)
    paths = all_paths()
    plot_paths_overview(paths, out / "paths_overview.png")
    print(f"Saved {out / 'paths_overview.png'}")
    if args.no_anim:
        return

    p = VehicleParams()
    ctrl = LQRController(p, args.speed, *default_weights())
    for path in paths:
        res = simulate(path, ctrl, initial_state(path, args.lateral, args.heading, args.beta, p), p)
        gif = out / f"{path.name}.gif"
        animate_result(res, gif, p)
        print(f"Saved {gif}  ({res.status})")


if __name__ == "__main__":
    main()
