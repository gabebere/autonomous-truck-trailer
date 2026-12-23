"""Render an accelerated MP4 replay of a recorded V1.0 MuJoCo demo."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import mujoco
import numpy as np

from .challenges import _ObstacleClearance
from .planning import PLANNING_CASES
from .simulation import TruckTrailerSimulator

WIDTH, HEIGHT, VIEW_WIDTH = 1280, 720, 960
PANEL = (24, 33, 44)
WHITE = (237, 242, 247)
MUTED = (166, 183, 199)
TEAL = (102, 224, 196)
AMBER = (253, 188, 83)


def _text(frame, label, x, y, scale=.55, color=WHITE, thickness=1):
    cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def render(run_dir: Path, output: Path, speed: float = 8., fps: int = 20):
    """Use saved physical states and telemetry from the same completed run."""
    if speed <= 0 or fps <= 0:
        raise ValueError("speed and fps must be positive")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("Video export requires ffmpeg on PATH")
    result = json.loads((run_dir / "result.json").read_text())
    with (run_dir / "history.csv").open() as file:
        rows = list(csv.DictReader(file))
    with np.load(run_dir / "states.npz") as recording:
        states = recording["qpos"]
    if not rows or len(rows) != len(states):
        raise ValueError("recorded states and telemetry must have matching nonzero lengths")
    times = np.array([float(row["time_s"]) for row in rows])
    samples = np.arange(times[0], times[-1], speed / fps)
    indices = np.searchsorted(times, samples).clip(0, len(rows)-1)
    # Hold the final real frame for two seconds so the score can be read.
    indices = np.r_[indices, np.full(2*fps, len(rows)-1)]
    sim = TruckTrailerSimulator(PLANNING_CASES[result["case"]].scene)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 31., 135., -54.
    left, right, bottom, top = sim.parking_bounds
    target = sim.target_pose
    obstacles = _ObstacleClearance(sim).obstacles
    map_width, map_height = 280, 214
    map_x, map_y = VIEW_WIDTH+20, 96
    scale = min(map_width / (right-left), map_height / (top-bottom))

    def pixel(xy):
        arr = np.asarray(xy)
        return np.rint(np.column_stack((
            map_x+map_width/2+(arr[:,0]-(left+right)/2)*scale,
            map_y+map_height/2-(arr[:,1]-(bottom+top)/2)*scale))).astype(np.int32)

    points = np.array([[float(row["trailer_x"]), float(row["trailer_y"])] for row in rows])
    reference = json.loads((run_dir / "reference.json").read_text())
    planned = [pixel([(p["trailer_x"], p["trailer_y"]) for p in seg["points"]])
               for seg in reference["segments"]]
    map_base = np.full((HEIGHT, WIDTH, 3), PANEL, dtype=np.uint8)
    cv2.rectangle(map_base, (map_x, map_y), (map_x+map_width, map_y+map_height), (34,45,58), -1)
    for obstacle in obstacles:
        cv2.fillPoly(map_base, [pixel(obstacle[:,0,:])], (86,101,117), lineType=cv2.LINE_AA)
    for path in planned:
        cv2.polylines(map_base, [path], False, (127,140,153), 1, cv2.LINE_AA)
    cv2.drawMarker(map_base, tuple(pixel([target[:2]])[0]), AMBER,
                   cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
    _text(map_base, "AUTONOMOUS", VIEW_WIDTH+20, 34, .65, TEAL, 2)
    _text(map_base, "TRUCK + TRAILER  /  V1.0", VIEW_WIDTH+20, 60, .57)
    _text(map_base, "TRAILER AXLE   /   YARD MAP", VIEW_WIDTH+20, 85, .46, MUTED)
    _text(map_base, "Gray: planned   Green: measured", VIEW_WIDTH+20, 330, .43, MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(output)]
    try:
        with mujoco.Renderer(sim.model, width=VIEW_WIDTH, height=HEIGHT) as renderer:
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                for index in indices:
                    row = rows[index]
                    sim.data.qpos[:] = states[index]
                    sim.data.time = times[index]
                    mujoco.mj_forward(sim.model, sim.data)
                    camera.lookat[:] = [(float(row["tractor_x"])+float(row["trailer_x"]))/2,
                                        (float(row["tractor_y"])+float(row["trailer_y"]))/2, 1.]
                    renderer.update_scene(sim.data, camera=camera)
                    frame = map_base.copy()
                    frame[:, :VIEW_WIDTH] = renderer.render()
                    cv2.rectangle(frame, (0, 0), (320, 47), PANEL, -1)
                    _text(frame, f"{speed:g}x SIMULATION REPLAY", 15, 30, .53, WHITE, 2)
                    cv2.polylines(frame, [pixel(points[:index+1:4])], False, TEAL, 2, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pixel([points[index]])[0]), 4, TEAL, -1, cv2.LINE_AA)
                    finished = index == len(rows)-1
                    recovery = int(row["recovery"])
                    status = result["status"].upper() if finished else (
                        f"ALIGNMENT RECOVERY {recovery}" if recovery else "ROUTE TRACKING")
                    _text(frame, status, VIEW_WIDTH+20, 366, .60, TEAL if status == "DOCKED" else AMBER, 2)
                    readings = [
                        ("Course", result["case"].removeprefix("course-").title()),
                        ("Time", f"{times[index]:.1f} s"),
                        ("Gear / speed", f"{'F' if int(row['gear'])>0 else 'R' if int(row['gear'])<0 else 'N'}  {abs(float(row['velocity_mps'])):.2f} m/s"),
                        ("Accelerator", f"{float(row['acceleration_cmd']):.2f} m/s2"),
                        ("Brake", f"{float(row['brake_cmd']):.2f} m/s2"),
                        ("Articulation", f"{float(row['articulation_deg']):+.1f} deg"),
                        ("Dock error", f"{100*float(row['position_error_m']):.1f} cm" if finished else f"{float(row['position_error_m']):.2f} m"),
                        ("Minimum gap", f"{float(row['clearance_m']):.2f} m"),
                    ]
                    for j, (label, value) in enumerate(readings):
                        y = 404+j*34
                        _text(frame, label, VIEW_WIDTH+20, y, .47, MUTED)
                        _text(frame, value, VIEW_WIDTH+158, y, .48, WHITE, 1)
                    cv2.line(frame, (VIEW_WIDTH+20, 682), (WIDTH-20, 682), (76,91,109), 1)
                    _text(frame, "HYBRID A*  /  PEDAL NMPC", VIEW_WIDTH+20, 704, .46, MUTED)
                    encoder.stdin.write(frame.tobytes())
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("ffmpeg video encoding failed")
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=8.)
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()
    render(args.run_dir, args.output, args.speed, args.fps)


if __name__ == "__main__":
    main()
