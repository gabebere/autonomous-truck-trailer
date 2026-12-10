"""Systematic LQR tuning: sweep the Q/R weights and compare the trade-offs.

Starts from Bryson's rule (docs/lqr-tuning.md), then scales two knobs:
  rho     multiplies R. Lower = more aggressive steering, higher = gentler.
  q_beta  multiplies the hitch-angle weight. Higher = keeps the trailer straighter.

Every setting runs on all four representative paths (nominal start offset) plus a batch of
random starting errors on the straight path, to check robustness. Results go to a table and a
trade-off plot (tracking error vs steering activity).

    python scripts/tune_lqr.py
    python scripts/tune_lqr.py --rho 0.1 0.3 1 3 10 --qbeta 0.3 1 3 --n-random 30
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

from truck_trailer.lqr import LQRController, default_weights, lqr_gain  # noqa: E402
from truck_trailer.model import VehicleParams  # noqa: E402
from truck_trailer.paths import all_paths, straight_path  # noqa: E402
from truck_trailer.simulate import initial_state, simulate  # noqa: E402


def evaluate(Q, R, p, speed, n_random, seed):
    ctrl = LQRController(p, speed, Q, R)
    runs = [simulate(path, ctrl, initial_state(path, 0.5, 5.0, 0.0, p), p) for path in all_paths()]
    rng = np.random.default_rng(seed)
    straight = straight_path()
    for _ in range(n_random):
        lat, hdg, beta = rng.uniform(-1.5, 1.5), rng.uniform(-15, 15), rng.uniform(-10, 10)
        runs.append(simulate(straight, ctrl, initial_state(straight, lat, hdg, beta, p), p))
    ms = [r.metrics for r in runs]
    ok = [m for m in ms if m["status"] == "success"]
    _, E = lqr_gain(-speed, p, Q, R)
    slowest = float(np.max(np.real(E)))
    return {
        "success": len(ok) / len(ms),
        "paths_ok": all(m["status"] == "success" for m in ms[:4]),
        "rms_e_y": np.mean([m["rms_e_y_m"] for m in ok]) if ok else np.nan,
        "max_beta": np.max([m["max_beta_deg"] for m in ms]),
        "delta_rate": np.mean([m["rms_delta_rate_deg_s"] for m in ok]) if ok else np.nan,
        "sat": np.mean([m["sat_frac"] for m in ms]),
        "settle_s": 4.0 / abs(slowest),          # ~time for the slowest mode to decay to 2%
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0, 10.0])
    ap.add_argument("--qbeta", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    p = VehicleParams()
    Q0, R0 = default_weights()
    print("Baseline (Bryson's rule): Q =", np.round(np.diag(Q0), 2), " R =", np.round(R0.ravel(), 2))
    print(f"Each setting: 4 paths + {args.n_random} random starts on the straight path\n")

    header = (f"{'rho':>5s} {'q_beta':>6s} | {'K (e_y, e_θ, e_β)':>24s} | {'settle':>6s} {'success':>7s} "
              f"{'rms e_y':>8s} {'max|β|':>7s} {'δ rate':>7s} {'sat':>5s}")
    print(header)
    print("-" * len(header))
    rows = []
    for qb in args.qbeta:
        for rho in args.rho:
            Q = Q0.copy()
            Q[2, 2] *= qb
            R = R0 * rho
            K, _ = lqr_gain(-args.speed, p, Q, R)
            r = evaluate(Q, R, p, args.speed, args.n_random, args.seed)
            rows.append((rho, qb, r))
            flag = "" if r["paths_ok"] else "  <- fails a path"
            print(f"{rho:5.2f} {qb:6.2f} | {np.array2string(K, precision=2, suppress_small=True):>24s} | "
                  f"{r['settle_s']:5.1f}s {r['success']:7.0%} {r['rms_e_y']:7.3f}m {r['max_beta']:6.1f}° "
                  f"{r['delta_rate']:5.1f}°/s {r['sat']:5.2f}{flag}")

    out = FsPath(args.out)
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(args.qbeta)))
    for qb, c in zip(args.qbeta, colors):
        pts = [(r["delta_rate"], r["rms_e_y"], rho, r["success"]) for rho, q, r in rows if q == qb]
        xs, ys = [p_[0] for p_ in pts], [p_[1] for p_ in pts]
        ax.plot(xs, ys, "-", color=c, label=f"q_beta × {qb:g}")
        for x, y, rho, succ in pts:
            # Hollow red marker = some runs failed (its averages only cover the runs that succeeded)
            ax.plot(x, y, "o", ms=8, color=c if succ == 1 else "#A32D2D",
                    mfc=c if succ == 1 else "none", mew=1.5)
            ax.annotate(f"ρ={rho:g}" + ("" if succ == 1 else f" ({succ:.0%})"), (x, y),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Steering activity: mean RMS steering rate [deg/s]  (lower = smoother)")
    ax.set_ylabel("Tracking error: mean RMS lateral error [m]  (lower = tighter)")
    ax.set_title("LQR tuning trade-off (labels: R multiplier ρ; hollow red = some runs failed)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "tuning_tradeoff.png", dpi=120)
    print(f"\nTrade-off plot saved to {out / 'tuning_tradeoff.png'}")
    print("Pick a point near the knee of the curve with 100% success, then fine-tune (docs/lqr-tuning.md).")


if __name__ == "__main__":
    main()
