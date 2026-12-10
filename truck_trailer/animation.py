"""Path overview figure and top-down animations of the truck following a path."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

from .model import VehicleParams, truck_points

FWD, REV, TRUCK, TRAILER, TRAJ = "#185FA5", "#BA7517", "#444441", "#D9A441", "#A32D2D"
WIDTH = 2.2          # body width [m]
WHEEL_L, WHEEL_W = 1.0, 0.35


def _rect(center_back, heading, back, front, width):
    """Corners of a rectangle along `heading`, from `back` to `front` metres around a point."""
    c, s = np.cos(heading), np.sin(heading)
    fwd, left = np.array([c, s]), np.array([-s, c])
    p0 = np.asarray(center_back)
    return np.array([p0 + back * fwd - width / 2 * left, p0 + front * fwd - width / 2 * left,
                     p0 + front * fwd + width / 2 * left, p0 + back * fwd + width / 2 * left])


def rig_polygons(s, delta, p: VehicleParams):
    """Body and wheel outlines for the truck and trailer at state s and steering delta."""
    trailer, hitch, front = truck_points(s, p)
    th2, th1 = s[2], s[2] + s[3]
    bodies = {
        "trailer": _rect(trailer, th2, -1.5, p.L2 + 0.3, WIDTH),
        "truck": _rect(hitch, th1, -0.8, p.L1 + 1.2, WIDTH),
    }
    wheels = []
    for axle, heading, steer in ((trailer, th2, 0.0), (hitch, th1, 0.0), (front, th1, delta)):
        left = np.array([-np.sin(heading), np.cos(heading)])
        for side in (-1, 1):
            c = axle + side * (WIDTH / 2 - 0.15) * left
            wheels.append(_rect(c, heading + steer, -WHEEL_L / 2, WHEEL_L / 2, WHEEL_W))
    return bodies, wheels


def _draw_reference(ax, path, labels=True):
    for seg in path.segments:
        color = FWD if seg.direction > 0 else REV
        ax.plot(seg.x, seg.y, color=color, lw=7, alpha=0.2, solid_capstyle="round")
        ax.plot(seg.x, seg.y, color=color, lw=1, ls="--")
        # Arrow showing the direction of travel at the segment's midpoint
        i = len(seg.x) // 2
        j = min(i + 10, len(seg.x) - 1)
        ax.annotate("", xy=(seg.x[j], seg.y[j]), xytext=(seg.x[i], seg.y[i]),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, mutation_scale=16))
    x0, y0, _ = path.start_pose()
    xe, ye, _ = path.end_pose()
    ax.plot(x0, y0, "o", color="black", ms=6, label="Start" if labels else None)
    ax.plot(xe, ye, "s", color="black", ms=6, mfc="white", mew=1.5, label="End" if labels else None)


def plot_paths_overview(paths, out=None):
    """All reference paths side by side, color-coded by driving direction."""
    fig, axes = plt.subplots(1, len(paths), figsize=(4.2 * len(paths), 4.6))
    for ax, path in zip(np.atleast_1d(axes), paths):
        _draw_reference(ax, path)
        ax.set_title(f"{path.name.replace('_', ' ')}\n{path.length:.0f} m", fontsize=11)
        # Equal-aspect limits with a minimum span, so the straight path isn't squashed flat
        xy = np.vstack([np.c_[s.x, s.y] for s in path.segments])
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        span = max(np.max(hi - lo) * 1.2, 15.0)
        mid = (lo + hi) / 2
        ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
        ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("x [m]")
    np.atleast_1d(axes)[0].set_ylabel("y [m]")
    handles = [plt.Line2D([], [], color=REV, lw=6, alpha=0.4, label="Reverse"),
               plt.Line2D([], [], color=FWD, lw=6, alpha=0.4, label="Forward"),
               plt.Line2D([], [], marker="o", color="black", ls="", label="Start"),
               plt.Line2D([], [], marker="s", color="black", mfc="white", ls="", label="End")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Reference paths for the trailer axle (arrows show direction of travel)", fontsize=12)
    fig.tight_layout(rect=(0, 0.13, 1, 0.93))
    if out:
        fig.savefig(out, dpi=120)
        plt.close(fig)
    return fig


def animate_result(res, out, p=VehicleParams(), max_frames=180, fps=20):
    """Top-down GIF of a simulation result."""
    n = len(res.states)
    frames = np.unique(np.linspace(0, n - 1, min(max_frames, n)).astype(int))
    deltas = np.append(res.delta, res.delta[-1] if len(res.delta) else 0.0)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    fig.subplots_adjust(left=0.09, right=0.74, bottom=0.1, top=0.92)
    _draw_reference(ax, res.path, labels=False)
    # Fix the view to cover the path and every vehicle pose
    pts = [np.c_[seg.x, seg.y] for seg in res.path.segments]
    for i in frames:
        bodies, _ = rig_polygons(res.states[i], deltas[i], p)
        pts += list(bodies.values())
    pts = np.vstack(pts)
    pad = 2.0
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(res.path.name.replace("_", " "), fontsize=12)

    trail, = ax.plot([], [], color=TRAJ, lw=1.5)
    body_patches = {k: ax.add_patch(Polygon(np.zeros((4, 2)), closed=True, fc=c, ec="black", lw=0.8, alpha=0.9))
                    for k, c in (("trailer", TRAILER), ("truck", TRUCK))}
    wheel_patches = [ax.add_patch(Polygon(np.zeros((4, 2)), closed=True, fc="black")) for _ in range(6)]
    hitch_dot, = ax.plot([], [], "o", color="white", mec="black", ms=5, zorder=5)
    # Readout sits in the right margin so it never hides the vehicle
    info = fig.text(0.77, 0.88, "", va="top", fontsize=10, family="monospace",
                    bbox=dict(fc="white", ec="#ccc"))
    fig.legend(handles=[plt.Line2D([], [], color=REV, lw=6, alpha=0.4, label="Reverse path"),
                        plt.Line2D([], [], color=FWD, lw=6, alpha=0.4, label="Forward path"),
                        plt.Line2D([], [], color=TRAJ, lw=1.5, label="Trailer axle"),
                        Polygon(np.zeros((4, 2)), fc=TRUCK, ec="black", label="Truck"),
                        Polygon(np.zeros((4, 2)), fc=TRAILER, ec="black", label="Trailer")],
               loc="lower left", bbox_to_anchor=(0.76, 0.1), frameon=False, fontsize=9)

    def update(i):
        s = res.states[i]
        bodies, wheels = rig_polygons(s, deltas[i], p)
        for k, patch in body_patches.items():
            patch.set_xy(bodies[k])
        for patch, w in zip(wheel_patches, wheels):
            patch.set_xy(w)
        _, hitch, _ = truck_points(s, p)
        hitch_dot.set_data([hitch[0]], [hitch[1]])
        trail.set_data(res.states[: i + 1, 0], res.states[: i + 1, 1])
        k = min(i, len(res.direction) - 1)
        direction = "forward" if len(res.direction) and res.direction[k] > 0 else "reverse"
        e_y = res.errors[k, 0] if len(res.errors) else 0.0
        info.set_text(f"{direction}\n"
                      f"t  = {res.t[i]:6.1f} s\n"
                      f"β  = {np.rad2deg(s[3]):6.1f}°\n"
                      f"δ  = {np.rad2deg(deltas[i]):6.1f}°\n"
                      f"e_y = {e_y:6.2f} m")
        return [trail, hitch_dot, info, *body_patches.values(), *wheel_patches]

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
