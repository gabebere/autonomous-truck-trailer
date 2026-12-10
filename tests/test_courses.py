import unittest
from math import hypot, pi, tan
from unittest.mock import patch

from truck_trailer.course_benchmark import hard_course_witness, validate_samples
from truck_trailer.planning import (PLANNING_CASES, SAMPLE_SPACING, PlanningMap, Pose,
                                   _advance, plan_path, wrap)
from truck_trailer.simulation import COURSE_NAMES, TruckTrailerSimulator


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

    def test_connector_free_departure_search_solves_all_three_courses(self):
        # Any accidental use of a canned connector must fail the regression.
        with (patch("truck_trailer.planning._turnaround_connector", side_effect=AssertionError),
              patch("truck_trailer.planning._parallel_connector", side_effect=AssertionError),
              patch("truck_trailer.planning._aisle_connector", side_effect=AssertionError),
              patch("truck_trailer.planning._refine", side_effect=AssertionError)):
            for name in COURSE_NAMES:
                with self.subTest(case=name):
                    case = PLANNING_CASES[name]
                    sim = TruckTrailerSimulator(case.scene)
                    self.addCleanup(sim.close)
                    obs = sim.reset(case.start)
                    world = PlanningMap(sim)
                    plan = plan_path(sim, max_nodes=1000, search_only=True,
                                     search_strategy="departure")
                    self.assertIsNotNone(plan)
                    self.assertGreater(plan.expanded_nodes, 0)
                    self.assertLessEqual(plan.expanded_nodes, 1000)
                    first, last = plan.points[0], plan.points[-1]
                    self.assertLess(hypot(first.tractor_x - obs.tractor_x,
                                          first.tractor_y - obs.tractor_y), 1e-6)
                    self.assertLess(abs(wrap(first.tractor_heading - obs.tractor_heading)), 1e-6)
                    self.assertLess(abs(wrap(first.trailer_heading - obs.trailer_heading)), 1e-6)
                    self.assertEqual(first.direction, 0)
                    self.assertEqual(last.direction, -1)
                    # Check every signed reverse interval locally. This avoids
                    # accumulating errors along a long unstable reverse path.
                    for a, b in zip(plan.points, plan.points[1:]):
                        distance = b.s_m - a.s_m
                        self.assertGreater(distance, 0)
                        self.assertLessEqual(distance, SAMPLE_SPACING + 1e-9)
                        self.assertEqual(b.direction, -1)
                        pose = _advance(Pose(a.tractor_x, a.tractor_y, a.tractor_heading,
                                             a.trailer_heading), -distance,
                                        tan(b.steering_rad) / world.wheelbase, world.hitch_length)
                        self.assertLess(hypot(pose.tractor_x - b.tractor_x,
                                              pose.tractor_y - b.tractor_y), 1e-8)
                        self.assertLess(abs(wrap(pose.tractor_heading - b.tractor_heading)), 1e-8)
                        self.assertLess(abs(wrap(pose.trailer_heading - b.trailer_heading)), 1e-8)
                    result = validate_samples(sim, plan)
                    self.assertLess(result["terminal_position_error_m"], 0.05)
                    self.assertLess(result["terminal_heading_error_deg"], 3)
                    self.assertLessEqual(result["peak_articulation_deg"], 60)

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
