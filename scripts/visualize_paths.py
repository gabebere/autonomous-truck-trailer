"""Overview of the reference paths, plus an animated GIF of the LQR controller driving each one.

    python scripts/visualize_paths.py
    python scripts/visualize_paths.py --no-anim                  # overview only
    python scripts/visualize_paths.py --lateral 1.0 --heading 10
    python scripts/visualize_paths.py --noise medium             # writes to outputs/noise_medium/
"""
import argparse
import sys
from pathlib import Path as FsPath

ROOT = FsPath(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from truck_trailer.animation import animate_result, plot_paths_overview  # noqa: E402
from truck_trailer.lqr import LQRController, default_weights  # noqa: E402
from truck_trailer.model import VehicleParams  # noqa: E402
from truck_trailer.noise import PRESETS  # noqa: E402
from truck_trailer.paths import all_paths  # noqa: E402
from truck_trailer.simulate import initial_state, simulate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-anim", action="store_true", help="only draw the path overview")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--lateral", type=float, default=0.5)
    ap.add_argument("--heading", type=float, default=5.0)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--noise", choices=list(PRESETS), default="none", help="noise preset")
    ap.add_argument("--out", default=None, help="default: outputs/, or outputs/noise_<level>/ with noise")
    args = ap.parse_args()

    out = FsPath(args.out) if args.out else (
        ROOT / "outputs" if args.noise == "none" else ROOT / "outputs" / f"noise_{args.noise}")
    out.mkdir(exist_ok=True)
    paths = all_paths()
    plot_paths_overview(paths, out / "paths_overview.png")
    print(f"Saved {out / 'paths_overview.png'}")
    if args.no_anim:
        return

    p = VehicleParams()
    ctrl = LQRController(p, args.speed, *default_weights())
    results = []
    for path in paths:
        res = simulate(path, ctrl, initial_state(path, args.lateral, args.heading, args.beta, p), p,
                       noise=PRESETS[args.noise])
        gif = out / f"{path.name}.gif"
        animate_result(res, gif, p)
        results.append(res)
        print(f"Saved {gif}  ({res.status})")
    page = write_gallery(results, out, args, p)
    print(f"\nOpen {page} in a browser to watch all animations play:  open {page}")


def write_gallery(results, out, args, p):
    """A simple page that shows the overview and every GIF, playing on loop."""
    cards = "\n".join(
        f"""<figure><img src="{r.path.name}.gif" alt="{r.path.name}">
<figcaption><b>{r.path.name.replace('_', ' ')}</b>: {r.status},
end error {r.metrics['final_pos_err_m']:.2f} m / {r.metrics['final_heading_err_deg']:.1f}°,
max |β| {r.metrics['max_beta_deg']:.0f}°</figcaption></figure>"""
        for r in results)
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Truck-trailer runs</title>
<style>
  body {{ font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 24px; color: #222; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 20px; }}
  figure {{ margin: 0; border: 1px solid #ddd; border-radius: 8px; padding: 8px; }}
  img {{ width: 100%; height: auto; }}
  figcaption {{ font-size: 14px; margin-top: 6px; }}
</style></head><body>
<h1>LQR path following</h1>
<p>Start offset: {args.lateral} m lateral, {args.heading}° heading, {args.beta}° hitch angle ·
speed {args.speed} m/s · noise: {args.noise} ·
steering limit ±{np.rad2deg(p.delta_max):.0f}° at {"instant" if p.delta_rate_max is None else f"{np.rad2deg(p.delta_rate_max):.0f}°/s"}</p>
<img src="paths_overview.png" alt="Reference paths" style="max-width: 1200px">
<div class="grid">
{cards}
</div></body></html>
"""
    page = out / "index.html"
    page.write_text(html)
    return page


if __name__ == "__main__":
    main()
