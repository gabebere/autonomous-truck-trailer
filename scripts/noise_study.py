"""How does the LQR path follower cope with noise?

Three experiments, each averaged over several random seeds:
  1. Overall noise level (none / low / medium / high) on all four paths.
  2. One noise source at a time, to find which one hurts most.
  3. Medium noise with different R weights, to see how tuning trades tracking against jitter.

All tracking metrics use the TRUE state; the controller only ever sees the noisy one.

    python scripts/noise_study.py
    python scripts/noise_study.py --seeds 10
"""
import argparse
import sys
from pathlib import Path as FsPath

ROOT = FsPath(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from truck_trailer.lqr import LQRController, default_weights  # noqa: E402
from truck_trailer.model import VehicleParams  # noqa: E402
from truck_trailer.noise import PRESETS, SOURCES  # noqa: E402
from truck_trailer.paths import all_paths, arc_into_straight_path  # noqa: E402
from truck_trailer.simulate import initial_state, simulate  # noqa: E402

P = VehicleParams()
COLS = (f"{'success':>7s} {'rms e_y':>8s} {'max e_y':>8s} {'max|β|':>7s} {'wheel rate':>10s} "
        f"{'cmd rate':>9s} {'at lim':>6s} {'end pos':>8s} {'end hdg':>8s}")


def run_batch(ctrl, noise, seeds, paths):
    ms = []
    for path in paths:
        s0 = initial_state(path, 0.5, 5.0, 0.0, P)
        for seed in range(seeds):
            ms.append(simulate(path, ctrl, s0, P, noise=noise.with_seed(seed)).metrics)
    ok = [m for m in ms if m["status"] == "success"] or ms
    mean = lambda k: float(np.mean([m[k] for m in ok]))  # noqa: E731
    return {"success": np.mean([m["status"] == "success" for m in ms]),
            "rms_e_y": mean("rms_e_y_m"), "max_e_y": mean("max_e_y_m"),
            "max_beta": float(np.max([m["max_beta_deg"] for m in ms])),
            "rate": mean("rms_delta_rate_deg_s"), "cmd_rate": mean("rms_cmd_rate_deg_s"),
            "at_lim": mean("rate_limited_frac"),
            "end_pos": mean("final_pos_err_m"), "end_hdg": mean("final_heading_err_deg")}


def fmt(r):
    return (f"{r['success']:7.0%} {r['rms_e_y']:7.3f}m {r['max_e_y']:7.3f}m {r['max_beta']:6.1f}° "
            f"{r['rate']:8.1f}°/s {r['cmd_rate']:7.1f}°/s {r['at_lim']:6.0%} {r['end_pos']:7.3f}m {r['end_hdg']:7.2f}°")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()
    out = FsPath(args.out)
    out.mkdir(exist_ok=True)
    paths = all_paths()
    Q, R = default_weights()
    ctrl = LQRController(P, 1.0, Q, R)
    print(f"Start offset 0.5 m / 5°, reversing at 1 m/s, {args.seeds} seeds per path, metrics on the true state\n")

    print("1) Overall noise level (all four paths)")
    print(f"{'level':26s} {COLS}")
    for name, noise in PRESETS.items():
        print(f"{name:26s} {fmt(run_batch(ctrl, noise, args.seeds, paths))}")

    print("\n2) One source at a time (all four paths)")
    print(f"{'source':26s} {COLS}")
    for name, noise in SOURCES.items():
        print(f"{name:26s} {fmt(run_batch(ctrl, noise, args.seeds, paths))}")

    print("\n3) Medium noise vs R weight (all four paths)")
    print(f"{'R multiplier':26s} {COLS}")
    for rho in (0.3, 1.0, 3.0, 10.0):
        c = LQRController(P, 1.0, Q, R * rho)
        print(f"{'ρ = ' + format(rho, 'g'):26s} {fmt(run_batch(c, PRESETS['medium'], args.seeds, paths))}")

    # Plot: one path at each noise level
    path = arc_into_straight_path()
    s0 = initial_state(path, 0.5, 5.0, 0.0, P)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    colors = {"none": "#222222", "low": "#1D9E75", "medium": "#BA7517", "high": "#A32D2D"}
    for name, noise in PRESETS.items():
        res = simulate(path, ctrl, s0, P, noise=noise)
        t = res.t[1:]
        axes[0].plot(t, res.errors[:, 0], color=colors[name], lw=1.2, label=name)
        axes[1].plot(t, np.rad2deg(res.states[1:, 3]), color=colors[name], lw=1.2)
        axes[2].plot(t, np.rad2deg(res.delta), color=colors[name], lw=0.9, alpha=0.85)
    axes[0].set_ylabel("True lateral error [m]")
    axes[1].set_ylabel("Hitch angle β [deg]")
    axes[2].set_ylabel("Wheel angle δ [deg]")
    axes[2].set_xlabel("Time [s]")
    for a in axes:
        a.grid(alpha=0.3)
        a.axhline(0, color="black", lw=0.5)
    axes[0].legend(title="Noise level", ncol=4, fontsize=9)
    fig.suptitle("Arc into straight under increasing noise", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "noise_comparison.png", dpi=120)
    print(f"\nPlot saved to {out / 'noise_comparison.png'}")


if __name__ == "__main__":
    main()
