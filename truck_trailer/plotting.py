"""Plots for simulation results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .model import VehicleParams, truck_points

FWD, REV, TRUCK, TRAJ = "#185FA5", "#BA7517", "#444441", "#A32D2D"


def _draw_rig(ax, s, p, alpha):
    trailer, hitch, front = truck_points(s, p)
    ax.plot(*zip(trailer, hitch), color=REV, lw=3, alpha=alpha, solid_capstyle="round")
    ax.plot(*zip(hitch, front), color=TRUCK, lw=3, alpha=alpha, solid_capstyle="round")
    ax.plot(*hitch, "o", color="black", ms=3, alpha=alpha)


def plot_result(res, p=VehicleParams(), title=None, out=None, n_snapshots=7):
    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], hspace=0.35, wspace=0.22)
    ax = fig.add_subplot(gs[:, 0])

    for seg in res.path.segments:
        ax.plot(seg.x, seg.y, color=FWD if seg.direction > 0 else REV, lw=6, alpha=0.18)
    ax.plot(res.states[:, 0], res.states[:, 1], color=TRAJ, lw=1.3, label="Trailer axle")
    for k, i in enumerate(np.linspace(0, len(res.states) - 1, n_snapshots).astype(int)):
        _draw_rig(ax, res.states[i], p, 0.25 + 0.75 * k / (n_snapshots - 1))
    ax.plot([], [], color=REV, lw=6, alpha=0.3, label="Reference (reverse)")
    if any(s.direction > 0 for s in res.path.segments):
        ax.plot([], [], color=FWD, lw=6, alpha=0.3, label="Reference (forward)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(fontsize=8, loc="best")
    m = res.metrics
    ax.set_title(title or f"{res.path.name}: {m['status']}", fontsize=11)

    t = res.t[1:]
    rows = [
        (res.errors[:, 0], "Lateral error e_y [m]", None),
        (np.rad2deg(res.states[1:, 3]), "Hitch angle β [deg]", np.rad2deg(res.states[1:, 3] - res.errors[:, 2])),
        (np.rad2deg(res.delta), "Steering δ [deg]", None if res.delta_cmd is None else np.rad2deg(res.delta_cmd)),
    ]
    for r, (y, label, ref) in enumerate(rows):
        a = fig.add_subplot(gs[r, 1])
        if r == 2 and ref is not None:
            a.plot(t, ref, color="#BA7517", lw=0.8, alpha=0.8, label="command")
            ref = None
        a.plot(t, y, color=TRAJ, lw=1.3, label="wheels" if r == 2 else None)
        if r == 2 and res.delta_cmd is not None:
            a.legend(fontsize=7, loc="upper right")
        if ref is not None:
            a.plot(t, ref, color="gray", lw=1, ls="--", label="β_ref")
            a.legend(fontsize=7, loc="upper right")
        if r == 2:
            for sgn in (-1, 1):
                a.axhline(sgn * np.rad2deg(p.delta_max), color="gray", ls=":", lw=1)
            a.set_xlabel("Time [s]")
        a.axhline(0, color="black", lw=0.5)
        a.set_ylabel(label, fontsize=9)
        a.grid(alpha=0.3)
        # Shade forward-driving intervals
        fwd = res.direction > 0
        if fwd.any():
            a.fill_between(t, 0, 1, where=fwd, transform=a.get_xaxis_transform(), color=FWD, alpha=0.08)

    fig.suptitle(f"RMS e_y {m['rms_e_y_m']:.2f} m · max |β| {m['max_beta_deg']:.0f}° · "
                 f"RMS steering rate {m['rms_delta_rate_deg_s']:.1f}°/s · "
                 f"end error {m['final_pos_err_m']:.2f} m / {m['final_heading_err_deg']:.1f}°",
                 fontsize=10, y=0.995)
    if out:
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
    return fig
