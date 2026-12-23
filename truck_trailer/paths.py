"""Reference paths for the trailer axle, and projection of the trailer onto them.

A path is a list of segments. Each segment is driven in one direction (+1 forward, -1 reverse),
so a path that changes direction is just a forward segment followed by a reverse one.

Each sample stores:
  x, y      trailer axle reference position
  theta     reference *trailer heading* (the way the trailer faces, not the way it travels)
  kappa     curvature of the heading w.r.t. distance along the trailer's heading (d theta / d sigma).
            With this convention the steady-state hitch angle is atan(L2 * kappa) in either direction.

Segments are built from pieces (length, k_start, k_end): a stretch whose *travel* curvature
(left turn positive) changes linearly. Lines, arcs and clothoid transitions are all pieces.
"""
from dataclasses import dataclass, field

import numpy as np

from .model import wrap_angle

DS = 0.05  # path sample spacing [m]


# ---------- pieces ----------------------------------------------------------------------------

def line(length):
    return (length, 0.0, 0.0)


def arc(radius, angle_deg):
    """Constant-radius turn. Positive angle = left turn in the direction of travel."""
    k = np.sign(angle_deg) / radius
    return (radius * abs(np.deg2rad(angle_deg)), k, k)


def smooth_turn(radius, angle_deg, transition=6.0):
    """Clothoid -> arc -> clothoid with a total heading change of exactly angle_deg.

    The clothoids ramp the curvature between 0 and 1/radius, so the steering never has to jump.
    """
    k = np.sign(angle_deg) / radius
    total = np.deg2rad(angle_deg)
    arc_angle = total - k * transition          # each clothoid turns k * transition / 2
    if np.sign(arc_angle) != np.sign(total):
        raise ValueError("transition too long for this turn")
    return [(transition, 0.0, k), (radius * abs(arc_angle), k, k), (transition, k, 0.0)]


# ---------- segments and paths ----------------------------------------------------------------

@dataclass
class Segment:
    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    kappa: np.ndarray
    direction: int

    @property
    def length(self):
        return DS * (len(self.x) - 1)

    def end_pose(self):
        return self.x[-1], self.y[-1], self.theta[-1]


def build_segment(start, direction, pieces, ds=DS):
    """start = (x, y, trailer_heading). direction = +1 forward, -1 reverse."""
    x, y, theta = start
    phi = theta if direction > 0 else theta + np.pi     # travel heading
    xs, ys, phis, ks = [x], [y], [phi], [pieces[0][1]]
    for length, k0, k1 in pieces:
        n = max(1, int(round(length / ds)))
        h = length / n
        for i in range(n):
            k = k0 + (k1 - k0) * (i + 0.5) / n
            x += h * np.cos(phi + k * h / 2)
            y += h * np.sin(phi + k * h / 2)
            phi += k * h
            xs.append(x); ys.append(y); phis.append(phi)
            ks.append(k0 + (k1 - k0) * (i + 1) / n)
    phis = np.array(phis)
    theta = wrap_angle(phis if direction > 0 else phis + np.pi)
    kappa = direction * np.array(ks)
    return Segment(np.array(xs), np.array(ys), theta, kappa, int(direction))


@dataclass
class Path:
    name: str
    segments: list = field(default_factory=list)

    def start_pose(self):
        s = self.segments[0]
        return s.x[0], s.y[0], s.theta[0]

    def end_pose(self):
        return self.segments[-1].end_pose()

    @property
    def length(self):
        return sum(s.length for s in self.segments)


# ---------- tracking ----------------------------------------------------------------------------

class PathTracker:
    """Finds the closest reference point and the path-following errors.

    Searches a local window ahead of the previous match, so loops (the circle) and segments
    that double back over each other don't confuse it.
    """

    def __init__(self, path: Path, back=20, ahead=200, auto_advance=True):
        """auto_advance=False: never switch segments or finish on its own; the caller sets
        the segment with follow(). Used to evaluate the true state against the segment the
        controller is actually driving."""
        self.path, self.back, self.ahead = path, back, ahead
        self.auto_advance = auto_advance
        self.seg_idx, self.idx = 0, 0

    def follow(self, seg_idx):
        if seg_idx != self.seg_idx:
            self.seg_idx, self.idx = seg_idx, 0

    @property
    def segment(self):
        return self.path.segments[self.seg_idx]

    def update(self, s):
        """Returns dict with errors and reference, or None once the end of the path is reached."""
        x2, y2, th2, _ = s
        while True:
            seg = self.segment
            lo = max(0, self.idx - self.back)
            hi = min(len(seg.x), self.idx + self.ahead)
            d2 = (seg.x[lo:hi] - x2) ** 2 + (seg.y[lo:hi] - y2) ** 2
            self.idx = lo + int(np.argmin(d2))
            last = len(seg.x) - 1
            if self.idx == last and self.auto_advance:
                th_r = seg.theta[last]
                along = seg.direction * (np.cos(th_r) * (x2 - seg.x[last]) + np.sin(th_r) * (y2 - seg.y[last]))
                if along >= 0:                                   # driven past the segment's end
                    if self.seg_idx + 1 < len(self.path.segments):
                        self.seg_idx += 1
                        self.idx = 0
                        continue
                    return None
            # Project onto the polyline between neighboring samples and interpolate, so the
            # reference changes smoothly instead of jumping from sample to sample.
            px, py, th_r, kappa = self._project(seg, x2, y2)
            dx, dy = x2 - px, y2 - py
            return {
                "e_y": -np.sin(th_r) * dx + np.cos(th_r) * dy,    # left of the reference heading
                "e_theta": wrap_angle(th2 - th_r),
                "kappa": kappa,
                "direction": seg.direction,
                "seg_idx": self.seg_idx,
            }

    def _project(self, seg, x, y):
        best = None
        for a in (self.idx - 1, self.idx):
            b = a + 1
            if a < 0 or b >= len(seg.x):
                continue
            ex, ey = seg.x[b] - seg.x[a], seg.y[b] - seg.y[a]
            t = np.clip(((x - seg.x[a]) * ex + (y - seg.y[a]) * ey) / (ex * ex + ey * ey), 0.0, 1.0)
            px, py = seg.x[a] + t * ex, seg.y[a] + t * ey
            d = (x - px) ** 2 + (y - py) ** 2
            if best is None or d < best[0]:
                th = seg.theta[a] + t * wrap_angle(seg.theta[b] - seg.theta[a])
                k = seg.kappa[a] + t * (seg.kappa[b] - seg.kappa[a])
                best = (d, px, py, th, k)
        if best is None:                                         # single-sample segment
            i = self.idx
            return seg.x[i], seg.y[i], seg.theta[i], seg.kappa[i]
        return best[1:]


# ---------- representative paths ---------------------------------------------------------------

def straight_path():
    """Reverse 40 m in a straight line."""
    return Path("straight", [build_segment((0.0, 0.0, 0.0), -1, [line(40.0)])])


def arc_into_straight_path():
    """Reverse: short straight, smooth 90-degree turn (R = 15 m), then a 20 m straight."""
    pieces = [line(5.0), *smooth_turn(15.0, 90.0), line(20.0)]
    return Path("arc_into_straight", [build_segment((0.0, 0.0, 0.0), -1, pieces)])


def circle_path():
    """Reverse around a full circle of radius 20 m."""
    return Path("circle", [build_segment((0.0, 0.0, 0.0), -1, [arc(20.0, 360.0)])])


def direction_change_path():
    """Pull forward 20 m, then reverse through a smooth 90-degree turn (R = 12 m) into a bay."""
    fwd = build_segment((0.0, 0.0, 0.0), +1, [line(20.0)])
    rev = build_segment(fwd.end_pose(), -1, [*smooth_turn(12.0, 90.0), line(12.0)])
    return Path("direction_change", [fwd, rev])


def all_paths():
    return [straight_path(), arc_into_straight_path(), circle_path(), direction_change_path()]
