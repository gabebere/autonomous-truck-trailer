"""Command and observation interface for the MuJoCo vehicle."""

from dataclasses import dataclass
from math import atan, atan2, cos, pi, radians, sin, tan
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray


SCENES = Path(__file__).resolve().parents[1] / "models" / "scenes"
COURSE_NAMES = ("course-easy", "course-medium", "course-hard")
MANEUVER_COURSE = "course-maneuver"
SCENE_NAMES = ("bench", "yard", "yard-narrow", "yard-blocked", "parking-lot", *COURSE_NAMES, MANEUVER_COURSE)
CONTROL_PERIOD = 0.05
ACTUATOR_PERIOD = 0.01
VELOCITY_LIMITS = (-1.0, 3.0)
STEERING_LIMIT = radians(30)
STEERING_RATE = radians(45)
DRIVE_GAIN = 8500.0
WHEEL_SPINS = (
    "front_left_spin", "front_right_spin", "rear_left_spin", "rear_right_spin",
    "trailer_left_spin", "trailer_right_spin",
)


@dataclass(frozen=True)
class InitialState:
    """Standing start. The position refers to the tractor rear axle."""

    tractor_x: float = 0.0
    tractor_y: float = 0.0
    tractor_heading: float = 0.0
    trailer_heading: float = 0.0


@dataclass(frozen=True)
class ControlCommand:
    velocity_cmd: float = 0.0
    steering_cmd: float = 0.0


@dataclass(frozen=True)
class Observation:
    time: float
    tractor_x: float
    tractor_y: float
    tractor_heading: float
    trailer_x: float
    trailer_y: float
    trailer_heading: float
    articulation_angle: float
    velocity: float
    steering_angle: float
    yaw_rate: float
    collision: bool
    wheel_speeds: tuple[float, ...]
    imu_angular_velocity: tuple[float, ...]
    imu_specific_force: tuple[float, ...]


@dataclass(frozen=True)
class LidarScan:
    time: float
    bearing: NDArray[np.float64]
    distance: NDArray[np.float64]


@dataclass(frozen=True)
class CameraFrame:
    time: float
    rgb: NDArray[np.uint8]
    intrinsics: NDArray[np.float64]


def _load_scene(scene: str) -> mujoco.MjModel:
    if scene in ("bench", "yard", "parking-lot"):
        return mujoco.MjModel.from_xml_path(str(SCENES / f"{scene}.xml"))
    if scene in (*COURSE_NAMES, MANEUVER_COURSE):
        return mujoco.MjModel.from_xml_path(str(SCENES / f"{scene}.xml"))
    if scene not in SCENE_NAMES:
        raise ValueError(f"scene must be one of {', '.join(SCENE_NAMES)}")
    spec = mujoco.MjSpec.from_file(str(SCENES / "yard.xml"))
    if scene == "yard-narrow":
        for side, sign in (("north", 1), ("south", -1)):
            spec.body(f"{side}_container_group").pos[1] = sign * 2.82
            guide = spec.geom(f"{side}_guide")
            guide.pos[1] = sign * 1.53
        spec.geom("bay_stop_line").size[1] = 1.53
    else:
        spec.worldbody.add_geom(
            name="approach_blocker", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(-12.2, 0.4, 0.65), size=(0.18, 0.8, 0.65),
            rgba=(0.85, 0.42, 0.11, 1), contype=1, conaffinity=2, group=0,
            friction=(0.95, 0.005, 0.0001),
        )
    return spec.compile()


class TruckTrailerSimulator:
    def __init__(self, scene: str = "yard"):
        self.scene = scene
        self.model = _load_scene(scene)
        self.data = mujoco.MjData(self.model)
        self.parking_bounds = None
        if scene == "parking-lot" or scene in (*COURSE_NAMES, MANEUVER_COURSE):
            west, east, south, north = (
                self.model.geom(f"perimeter_{side}") for side in ("west", "east", "south", "north")
            )
            self.parking_bounds = (
                float(west.pos[0] + west.size[0]), float(east.pos[0] - east.size[0]),
                float(south.pos[1] + south.size[1]), float(north.pos[1] - north.size[1]),
            )
        self._ground = self.model.geom("ground").id
        self._wheel_ids = {self.model.geom(name).id for name in (
            "front_left_tire", "front_right_tire", "rear_left_tire",
            "rear_right_tire", "trailer_left_tire", "trailer_right_tire",
        )}
        self._steering_joints = ("steer_left", "steer_right")
        self._wheelbase = float(self.model.body("front_left_knuckle").pos[0])
        self._front_offsets = [float(self.model.body(name).pos[1]) for name in (
            "front_left_knuckle", "front_right_knuckle",
        )]
        self._rear_offsets = [float(self.model.body(name).pos[1]) for name in (
            "rear_left", "rear_right",
        )]
        self._wheel_radius = float(self.model.geom("rear_left_tire").size[0])
        self._control_steps = round(CONTROL_PERIOD / self.model.opt.timestep)
        self._actuator_steps = round(ACTUATOR_PERIOD / self.model.opt.timestep)
        self._renderer = None
        self.reset()

    @property
    def target_pose(self) -> tuple[float, float, float] | None:
        if self.scene == "bench":
            return None
        goal = self.data.site("bay_07_goal")
        return float(goal.xpos[0]), float(goal.xpos[1]), atan2(goal.xmat[3], goal.xmat[0])

    def reset(self, start: InitialState = InitialState()) -> Observation:
        pose = (start.tractor_x, start.tractor_y, start.tractor_heading, start.trailer_heading)
        if not all(np.isfinite(pose)):
            raise ValueError("initial pose must be finite")
        if self.parking_bounds:
            left, right, bottom, top = self.parking_bounds
            if not (left < start.tractor_x < right and bottom < start.tractor_y < top):
                raise ValueError("initial tractor axle must lie inside the parking lot")
        hitch_angle = (start.trailer_heading - start.tractor_heading + pi) % (2 * pi) - pi
        if abs(hitch_angle) > radians(60):
            raise ValueError("initial articulation exceeds 60 degrees")
        mujoco.mj_resetData(self.model, self.data)
        joint = self.data.joint("tractor_base")
        joint.qpos[:] = (
            start.tractor_x, start.tractor_y, 0.0,
            cos(start.tractor_heading / 2), 0.0, 0.0, sin(start.tractor_heading / 2),
        )
        self.data.joint("hitch_yaw").qpos[0] = hitch_angle
        self._steering_target = 0.0
        self._collision = False
        mujoco.mj_forward(self.model, self.data)
        if self._has_collision():
            raise ValueError("initial pose intersects the ground or a yard obstacle")
        return self.observe()

    def step(self, command: ControlCommand) -> Observation:
        if not all(np.isfinite((command.velocity_cmd, command.steering_cmd))):
            raise ValueError("commands must be finite")
        velocity = float(np.clip(command.velocity_cmd, *VELOCITY_LIMITS))
        steering = float(np.clip(command.steering_cmd, -STEERING_LIMIT, STEERING_LIMIT))
        for index in range(self._control_steps):
            if index % self._actuator_steps == 0:
                self._apply_actuators(velocity, steering)
            mujoco.mj_step(self.model, self.data)
            self._collision |= self._has_collision()
        mujoco.mj_forward(self.model, self.data)
        self._collision |= self._has_collision()
        return self.observe()

    def observe(self) -> Observation:
        tractor = self.data.site("tractor_axle")
        trailer = self.data.site("trailer_axle")
        relative_velocity = np.empty(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_SITE,
            tractor.id, relative_velocity, 1,
        )
        gyro = tuple(float(value) for value in self.data.sensor("imu_gyro").data)
        return Observation(
            time=float(self.data.time),
            tractor_x=float(tractor.xpos[0]),
            tractor_y=float(tractor.xpos[1]),
            tractor_heading=atan2(tractor.xmat[3], tractor.xmat[0]),
            trailer_x=float(trailer.xpos[0]),
            trailer_y=float(trailer.xpos[1]),
            trailer_heading=atan2(trailer.xmat[3], trailer.xmat[0]),
            articulation_angle=-float(self.data.joint("hitch_yaw").qpos[0]),
            velocity=float(relative_velocity[3]),
            steering_angle=atan(self._wheelbase * self._measured_curvature()),
            yaw_rate=gyro[2],
            collision=self._collision,
            wheel_speeds=tuple(float(self.data.joint(name).qvel[0]) for name in WHEEL_SPINS),
            imu_angular_velocity=gyro,
            imu_specific_force=tuple(float(value) for value in self.data.sensor("imu_acceleration").data),
        )

    def scan_lidar(self) -> LidarScan:
        site = self.data.site("lidar")
        # Include exposed obstacles and the hidden container collision shapes.
        geom_groups = np.array([1, 0, 0, 0, 1, 0], dtype=np.uint8)
        hit = np.empty(1, dtype=np.int32)
        bearings = np.linspace(-pi / 3, pi / 3, 31)
        ranges = np.full(bearings.shape, np.inf)
        axes = site.xmat.reshape(3, 3)
        for index, bearing in enumerate(bearings):
            direction = axes @ np.array([cos(bearing), sin(bearing), 0.0])
            distance = mujoco.mj_ray(
                self.model, self.data, site.xpos, direction, geom_groups, 1, -1, hit,
            )
            if 0 <= distance <= 25:
                ranges[index] = distance
        return LidarScan(float(self.data.time), bearings, ranges)

    def capture_camera(self) -> CameraFrame:
        width, height = 640, 480
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, width=width, height=height)
        self._renderer.update_scene(self.data, camera="dock_camera")
        fovy = float(self.model.camera("dock_camera").fovy[0])
        focal_length = height / (2 * tan(radians(fovy / 2)))
        intrinsics = np.array([
            [focal_length, 0, (width - 1) / 2],
            [0, focal_length, (height - 1) / 2],
            [0, 0, 1],
        ])
        return CameraFrame(float(self.data.time), self._renderer.render(), intrinsics)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _apply_actuators(self, velocity: float, steering: float) -> None:
        max_change = STEERING_RATE * ACTUATOR_PERIOD
        self._steering_target += float(np.clip(steering - self._steering_target, -max_change, max_change))
        target_curvature = tan(self._steering_target) / self._wheelbase
        measured_curvature = self._measured_curvature()
        for side, offset in zip(("left", "right"), self._front_offsets):
            wheel_angle = atan(self._wheelbase * target_curvature / (1 - offset * target_curvature))
            self.data.actuator(f"{side}_steer_servo").ctrl[0] = wheel_angle
        for side, offset in zip(("left", "right"), self._rear_offsets):
            wheel_target = velocity * (1 - offset * measured_curvature) / self._wheel_radius
            wheel_speed = self.data.joint(f"rear_{side}_spin").qvel[0]
            torque = DRIVE_GAIN * (wheel_target - wheel_speed)
            actuator = self.model.actuator(f"{side}_drive_motor")
            self.data.ctrl[actuator.id] = np.clip(torque, *actuator.ctrlrange)

    def _measured_curvature(self) -> float:
        curvature = 0.0
        for joint, offset in zip(self._steering_joints, self._front_offsets):
            tangent = tan(float(self.data.joint(joint).qpos[0]))
            curvature += tangent / (self._wheelbase + offset * tangent)
        return curvature / 2

    def _has_collision(self) -> bool:
        for contact in self.data.contact:
            if self._ground in (contact.geom1, contact.geom2):
                if contact.geom1 in self._wheel_ids or contact.geom2 in self._wheel_ids:
                    continue
            return True
        return False
