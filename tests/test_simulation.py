import os
import unittest
from math import pi, radians

import numpy as np

from truck_trailer.perception import detect_bay_marker
from truck_trailer.simulation import ControlCommand, InitialState, TruckTrailerSimulator


class TruckTrailerSimulationTests(unittest.TestCase):
    def setUp(self):
        self.sim = TruckTrailerSimulator("bench")
        self.addCleanup(self.sim.close)

    def run_for(self, command, steps):
        observation = self.sim.observe()
        for _ in range(steps):
            observation = self.sim.step(command)
        return observation

    def test_passive_trailer_and_axle_positions(self):
        model = self.sim.model
        # Service brakes may act on trailer wheels, but neither trailer wheel
        # has a propulsion actuator. Legacy steering/drive remains unchanged.
        actuator_joints = {model.actuator(i).name: model.joint(int(joint_id)).name
                           for i,joint_id in enumerate(model.actuator_trnid[:,0])}
        self.assertCountEqual([joint for name,joint in actuator_joints.items() if not name.endswith("_brake")],
                              ["steer_left", "steer_right", "rear_left_spin", "rear_right_spin"])
        self.assertCountEqual([joint for name,joint in actuator_joints.items() if name.endswith("_brake")],
                              ["front_left_spin","front_right_spin","rear_left_spin","rear_right_spin",
                               "trailer_left_spin","trailer_right_spin"])
        trailer_body = model.body("trailer").id
        wheel_bodies = np.flatnonzero(model.body_parentid == trailer_body)
        self.assertEqual([model.body(int(i)).name for i in wheel_bodies], ["trailer_left", "trailer_right"])
        np.testing.assert_allclose(model.body_pos[wheel_bodies, 0], [-8.0, -8.0])
        observation = self.sim.reset(InitialState(tractor_x=2, tractor_y=1, trailer_heading=radians(-10)))
        self.assertAlmostEqual(observation.articulation_angle, radians(10))
        self.assertAlmostEqual(np.hypot(2 - observation.trailer_x, 1 - observation.trailer_y), 8)
        with self.assertRaises(ValueError):
            self.sim.reset(InitialState(trailer_heading=radians(65)))

    def test_standstill_forward_reverse_and_stop(self):
        first = self.run_for(ControlCommand(), 40)
        self.assertAlmostEqual(first.time, 2)
        self.assertLess(abs(first.tractor_x), 0.01)
        forward = self.run_for(ControlCommand(1.0), 60)
        self.assertGreater(forward.tractor_x, 2)
        self.assertGreater(forward.trailer_x, -6)
        self.assertGreater(forward.velocity, 0.9)
        stopped = self.run_for(ControlCommand(), 60)
        self.assertLess(abs(stopped.velocity), 0.05)
        self.sim.reset()
        reverse = self.run_for(ControlCommand(-0.75), 60)
        self.assertLess(reverse.tractor_x, -1.5)
        self.assertLess(reverse.trailer_x, -9.5)
        self.assertLess(reverse.velocity, -0.65)
        self.assertFalse(reverse.collision)
        with self.assertRaises(ValueError):
            self.sim.step(ControlCommand(float("nan")))

    def test_steering_and_command_limits(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                self.sim.reset()
                turn = self.run_for(ControlCommand(1.0, direction * radians(10)), 80)
                self.assertGreater(direction * turn.tractor_heading, 0.1)
                self.assertGreater(direction * turn.articulation_angle, 0.08)
                self.assertAlmostEqual(turn.steering_angle, direction * radians(10), delta=0.02)
        self.sim.reset()
        fast_turn = self.run_for(ControlCommand(8.0, radians(120)), 16)
        self.assertLess(abs(fast_turn.steering_angle), radians(31))
        self.assertLessEqual(abs(self.sim.data.actuator("left_drive_motor").ctrl[0]), 12_000)

    def test_imu_and_wheel_speed_readouts(self):
        at_rest = self.run_for(ControlCommand(), 40)
        np.testing.assert_allclose(at_rest.imu_angular_velocity, [0, 0, 0], atol=0.01)
        np.testing.assert_allclose(at_rest.imu_specific_force, [0, 0, 9.81], atol=0.05)
        turning = self.run_for(ControlCommand(1.0, radians(10)), 60)
        self.assertEqual(len(turning.wheel_speeds), 6)
        self.assertGreater(min(turning.wheel_speeds), 1.0)
        self.assertGreater(turning.yaw_rate, 0.02)
        self.assertEqual(turning.imu_angular_velocity[2], turning.yaw_rate)

    def test_yard_lidar_and_collision(self):
        yard = TruckTrailerSimulator("yard")
        self.addCleanup(yard.close)
        self.assertEqual(yard.target_pose, (-24.5, 0.0, 0.0))
        self.assertTrue(np.isinf(self.sim.scan_lidar().distance).all())
        scan = yard.scan_lidar()
        self.assertEqual(scan.distance.size, 31)
        self.assertAlmostEqual(scan.distance[15], 8.57, places=2)
        yard.reset(InitialState(tractor_x=-8, tractor_y=4, tractor_heading=pi, trailer_heading=pi))
        self.assertAlmostEqual(yard.scan_lidar().distance[15], 2.12, places=2)
        yard.reset(InitialState(tractor_x=7))
        for _ in range(85):
            hit = yard.step(ControlCommand(1.0))
        self.assertTrue(hit.collision)
        self.assertFalse(yard.reset().collision)
        with self.assertRaises(ValueError):
            yard.reset(InitialState(tractor_x=10))

    def test_straight_reverse_into_loading_bay(self):
        yard = TruckTrailerSimulator("yard")
        self.addCleanup(yard.close)
        yard.reset(InitialState(tractor_x=-15))
        for _ in range(40):
            yard.step(ControlCommand(-0.75))
        for _ in range(40):
            parked = yard.step(ControlCommand())
        goal_x, goal_y, goal_yaw = yard.target_pose
        self.assertLess(np.hypot(parked.trailer_x - goal_x, parked.trailer_y - goal_y), 0.05)
        self.assertAlmostEqual(parked.trailer_heading, goal_yaw, delta=radians(3))
        self.assertLess(abs(parked.velocity), 0.05)
        self.assertFalse(parked.collision)

    @unittest.skipUnless(os.environ.get("TRUCK_TRAILER_TEST_RENDER") == "1", "requires OpenGL")
    def test_rendered_dock_marker(self):
        yard = TruckTrailerSimulator("yard")
        self.addCleanup(yard.close)
        yard.reset(InitialState(tractor_x=-15, tractor_y=0.2))
        frame = yard.capture_camera()
        self.assertEqual(frame.rgb.shape, (480, 640, 3))
        marker = detect_bay_marker(frame)
        self.assertIsNotNone(marker)
        self.assertEqual(marker.marker_id, 7)
        self.assertAlmostEqual(marker.translation[0], -0.2, delta=0.04)
        self.assertAlmostEqual(marker.translation[2], 3.169, delta=0.1)
        self.assertLess(marker.reprojection_error_px, 1)
        self.assertIsNone(detect_bay_marker(self.sim.capture_camera()))


if __name__ == "__main__":
    unittest.main()
