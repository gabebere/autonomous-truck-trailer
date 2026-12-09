"""How slow can the steering be before the controller struggles?

Sweeps the steering rate limit on all four paths, with no noise and with medium noise
(several seeds), and plots one path at a few limits. Metrics use the true state.

    python scripts/rate_limit_study.py
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path as FsPath

ROOT = FsPath(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from truck_trailer.lqr import LQRController, default_weights  # noqa: E402
from truck_trailer.model import VehicleParams  # noqa: E402
from truck_trailer.noise import NONE, PRESETS  # noqa: E402
from truck_trailer.paths import all_paths, direction_change_path  # noqa: E402
from truck_trailer.simulate import initial_state, simulate  # noqa: E402

RATES = [None, 90, 45, 30, 20, 10, 5]   # deg/s; None = instant


def label(r):
    return "instant" if r is None else f"{r}°/s"


def batch(p, noise, seeds):
    ctrl = LQRController(p, 1.0, *default_weights())
    ms = []
    for path in all_paths():
        s0 = initial_state(path, 0.5, 5.0, 0.0, p)
        for seed in range(seeds):
            ms.append(simulate(path, ctrl, s0, p, noise=noise.with_seed(seed)).metrics)
    ok = [m for m in ms if m["status"] == "success"] or ms
    mean = lambda k: float(np.mean([m[k] for m in ok]))  # noqa: E731
    return (f"{np.mean([m['status'] == 'success' for m in ms]):7.0%} {mean('rms_e_y_m'):7.3f}m "
            f"{max(m['max_beta_deg'] for m in ms):6.1f}° {mean('rms_delta_rate_deg_s'):7.1f}°/s "
            f"{mean('rms_cmd_rate_deg_s'):7.1f}°/s {mean('rate_limited_frac'):6.0%} "
            f"{mean('final_pos_err_m'):7.3f}m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()
    out = FsPath(args.out)
    out.mkdir(exist_ok=True)
    base = VehicleParams()
    head = (f"{'rate limit':12s} {'success':>7s} {'rms e_y':>8s} {'max|β|':>7s} {'wheel rate':>9s} "
            f"{'cmd rate':>9s} {'at lim':>6s} {'end pos':>8s}")
    for title, noise, seeds in (("No noise", NONE, 1), ("Medium noise", PRESETS["medium"], args.seeds)):
        print(f"\n{title} (all four paths, {seeds} seed(s) each)\n{head}")
        for r in RATES:
            p = replace(base, delta_rate_max=None if r is None else np.deg2rad(r))
            print(f"{label(r):12s} {batch(p, noise, seeds)}")

    path = direction_change_path()
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    colors = ["#222222", "#1D9E75", "#BA7517", "#A32D2D"]
    for r, c in zip([None, 45, 10, 5], colors):
        p = replace(base, delta_rate_max=None if r is None else np.deg2rad(r))
        res = simulate(path, LQRController(p, 1.0, *default_weights()), initial_state(path, 0.5, 5.0, 0.0, p), p)
        t = res.t[1:]
        axes[0].plot(t, res.errors[:, 0], color=c, lw=1.2, label=f"{label(r)} ({res.status})")
        axes[1].plot(t, np.rad2deg(res.states[1:, 3]), color=c, lw=1.2)
        axes[2].plot(t, np.rad2deg(res.delta), color=c, lw=1.2)
    axes[0].set_ylabel("True lateral error [m]")
    axes[1].set_ylabel("Hitch angle β [deg]")
    axes[2].set_ylabel("Wheel angle δ [deg]")
    axes[2].set_xlabel("Time [s]")
    for a in axes:
        a.grid(alpha=0.3)
        a.axhline(0, color="black", lw=0.5)
    axes[0].legend(title="Steering rate limit", ncol=2, fontsize=9)
    fig.suptitle("Direction change path at different steering rate limits (no noise)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "rate_limit_comparison.png", dpi=120)
    print(f"\nPlot saved to {out / 'rate_limit_comparison.png'}")


if __name__ == "__main__":
    main()
