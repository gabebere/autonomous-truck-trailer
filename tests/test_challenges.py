import unittest

from truck_trailer.challenges import BASELINE_SECONDS, CHALLENGES, run_challenge, scripted_reverse
from truck_trailer.simulation import InitialState, TruckTrailerSimulator


class DockingChallengeTests(unittest.TestCase):
    def test_all_start_and_goal_poses_are_clear(self):
        for name, challenge in CHALLENGES.items():
            with self.subTest(name=name):
                sim = TruckTrailerSimulator(challenge.scene)
                self.addCleanup(sim.close)
                self.assertFalse(sim.reset(challenge.start).collision)
                goal_x, goal_y, goal_heading = sim.target_pose
                parked = sim.reset(InitialState(goal_x + 8, goal_y, goal_heading, goal_heading))
                self.assertFalse(parked.collision)
                self.assertAlmostEqual(parked.trailer_x, goal_x)

    def test_baseline_outcomes_and_clearance(self):
        expected = {
            "straight": "docked",
            "offset-left": "collision",
            "offset-right": "collision",
            "angled": "timeout",
            "narrow": "timeout",
            "blocked": "collision",
        }
        results = {}
        for name, status in expected.items():
            with self.subTest(name=name):
                result = run_challenge(CHALLENGES[name], scripted_reverse, timeout_s=BASELINE_SECONDS)
                results[name] = result
                self.assertEqual(result.status, status)
                self.assertEqual(result.collision, status == "collision")
                self.assertLessEqual(result.elapsed_s, BASELINE_SECONDS + 0.001)
        self.assertLess(results["straight"].position_error_m, 0.05)
        self.assertAlmostEqual(results["straight"].min_obstacle_clearance_m, 1.53, delta=0.02)
        self.assertAlmostEqual(results["narrow"].min_obstacle_clearance_m, 0.13, delta=0.02)
        self.assertGreater(results["narrow"].position_error_m, 0.2)
        self.assertGreater(results["angled"].heading_error_deg, 3.0)
