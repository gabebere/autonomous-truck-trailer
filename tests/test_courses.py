import unittest
from math import pi

from truck_trailer.course_benchmark import hard_course_witness, validate_samples
from truck_trailer.planning import PLANNING_CASES, plan_path
from truck_trailer.simulation import TruckTrailerSimulator


class CourseTests(unittest.TestCase):
    def test_easy_turns_around_and_reaches_bay(self):
        case = PLANNING_CASES["course-easy"]
        sim = TruckTrailerSimulator(case.scene)
        self.addCleanup(sim.close)
        obs = sim.reset(case.start)
        self.assertAlmostEqual(abs(obs.tractor_heading), pi)
        self.assertAlmostEqual(abs(obs.trailer_heading), pi)
        self.assertIsNone(plan_path(sim, max_nodes=0, search_only=True))
        plan = plan_path(sim, max_nodes=0)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.expanded_nodes, 0)
        self.assertGreater(plan.length_m, 50)
        self.assertAlmostEqual(plan.points[-1].tractor_heading, 0, delta=0.05)
        self.assertEqual(plan.points[-1].direction, -1)
        result = validate_samples(sim, plan)
        self.assertLess(result["terminal_position_error_m"], 0.05)
        self.assertLess(result["terminal_heading_error_deg"], 3)

    def test_easy_aligned_remains_search_regression(self):
        case = PLANNING_CASES["course-easy-aligned"]
        sim = TruckTrailerSimulator(case.scene)
        self.addCleanup(sim.close)
        sim.reset(case.start)
        plan = plan_path(sim, max_nodes=1000, search_only=True)
        self.assertIsNotNone(plan)
        self.assertGreater(plan.expanded_nodes, 0)
        self.assertLess(validate_samples(sim, plan)["terminal_position_error_m"], 0.05)

    def test_medium_connector_clears_extra_barrier(self):
        case = PLANNING_CASES["course-medium"]
        sim = TruckTrailerSimulator(case.scene)
        self.addCleanup(sim.close)
        sim.reset(case.start)
        plan = plan_path(sim, max_nodes=0)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.expanded_nodes, 0)
        self.assertLess(min(p.trailer_y for p in plan.points), -6)
        result = validate_samples(sim, plan)
        self.assertLess(result["terminal_position_error_m"], 0.05)
        self.assertLess(result["terminal_heading_error_deg"], 3)

    def test_hard_course_has_independent_geometric_witness(self):
        case = PLANNING_CASES["course-hard"]
        sim = TruckTrailerSimulator(case.scene)
        self.addCleanup(sim.close)
        obs = sim.reset(case.start)
        witness = hard_course_witness(sim)
        first = witness.points[0]
        self.assertAlmostEqual(first.tractor_x, obs.tractor_x)
        self.assertAlmostEqual(first.tractor_y, obs.tractor_y)
        self.assertAlmostEqual(first.tractor_heading, obs.tractor_heading)
        self.assertAlmostEqual(first.trailer_heading, obs.trailer_heading)
        self.assertGreater(witness.length_m, 200)
        for x, side in ((25, 1), (80, -1), (135, 1)):
            crossing = min(witness.points, key=lambda p: abs(p.trailer_x - x))
            self.assertGreater(side * crossing.trailer_y, 5)
        result = validate_samples(sim, witness)
        self.assertLess(result["terminal_position_error_m"], 0.05)
        self.assertLess(result["terminal_heading_error_deg"], 3)
        self.assertLess(result["peak_articulation_deg"], 60)
