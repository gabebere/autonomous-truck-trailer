import unittest
from math import hypot, radians

from truck_trailer.challenges import CHALLENGES
from truck_trailer.planning import PLANNING_CASES, plan_path
from truck_trailer.simulation import InitialState, TruckTrailerSimulator


class PlanningTests(unittest.TestCase):
    def test_routes_reach_bay_and_fit_in_mujoco_at_every_sample(self):
        for name in ("straight", "offset-left", "offset-right", "angled", "narrow"):
            with self.subTest(name=name):
                case = CHALLENGES[name]
                sim = TruckTrailerSimulator(case.scene)
                self.addCleanup(sim.close)
                sim.reset(case.start)
                plan = plan_path(sim)
                self.assertIsNotNone(plan)
                goal_x, goal_y, goal_heading = sim.target_pose
                final = plan.points[-1]
                self.assertLess(hypot(final.trailer_x - goal_x, final.trailer_y - goal_y), 0.05)
                self.assertAlmostEqual(final.trailer_heading, goal_heading, delta=radians(3))
                self.assertEqual(final.direction, -1)
                if name != "straight":
                    self.assertIn(1, {point.direction for point in plan.points})
                for point in plan.points:
                    observed = sim.reset(InitialState(
                        point.tractor_x, point.tractor_y, point.tractor_heading, point.trailer_heading,
                    ))
                    self.assertFalse(observed.collision)
                    self.assertAlmostEqual(observed.trailer_x, point.trailer_x)
                    self.assertAlmostEqual(observed.trailer_y, point.trailer_y)

    def test_search_extends_beyond_the_local_connector(self):
        sim = TruckTrailerSimulator()
        self.addCleanup(sim.close)
        sim.reset(InitialState(tractor_x=-1, tractor_y=0.22))
        self.assertIsNone(plan_path(sim, max_nodes=0))
        plan = plan_path(sim, max_nodes=1000)
        self.assertIsNotNone(plan)
        self.assertGreater(plan.expanded_nodes, 0)
        self.assertAlmostEqual(plan.points[-1].trailer_x, -24.5, delta=0.05)

    def test_blocked_goal_fails_with_the_configured_margin(self):
        case = CHALLENGES["blocked"]
        sim = TruckTrailerSimulator(case.scene)
        self.addCleanup(sim.close)
        sim.reset(case.start)
        self.assertIsNone(plan_path(sim))

    def test_enclosed_parking_lot_routes(self):
        for name, side in (("lot-inner", 0), ("lot-north", 1), ("lot-south", -1)):
            with self.subTest(name=name):
                case = PLANNING_CASES[name]
                sim = TruckTrailerSimulator(case.scene)
                self.addCleanup(sim.close)
                sim.reset(case.start)
                plan = plan_path(sim, max_nodes=1000)
                self.assertIsNotNone(plan)
                final = plan.points[-1]
                self.assertLess(hypot(final.trailer_x + 24.5, final.trailer_y), 0.05)
                self.assertLess(abs(final.trailer_heading), radians(3))
                if side:
                    crossing = min(plan.points, key=lambda point: abs(point.trailer_x - 13))
                    self.assertGreater(side * crossing.trailer_y, 6.0)
                else:
                    self.assertGreater(plan.expanded_nodes, 0)
                for point in plan.points:
                    sim.reset(InitialState(
                        point.tractor_x, point.tractor_y, point.tractor_heading, point.trailer_heading,
                    ))

    def test_enclosed_parking_lot_rejects_the_perimeter_and_outside(self):
        sim = TruckTrailerSimulator("parking-lot")
        self.addCleanup(sim.close)
        with self.assertRaises(ValueError):
            sim.reset(InitialState(tractor_x=29))
        with self.assertRaisesRegex(ValueError, "inside the parking lot"):
            sim.reset(InitialState(tractor_x=46))

    def test_parallel_lot_start_reaches_bay(self):
        case = PLANNING_CASES["lot-parallel"]
        sim = TruckTrailerSimulator(case.scene)
        self.addCleanup(sim.close)
        start = sim.reset(case.start)
        self.assertAlmostEqual(start.tractor_heading, radians(90))
        self.assertAlmostEqual(start.trailer_heading, radians(90))
        plan = plan_path(sim, max_nodes=0)
        self.assertIsNotNone(plan)
        self.assertLess(min(point.trailer_y for point in plan.points), -6)
        end = plan.points[-1]
        self.assertLess(hypot(end.trailer_x + 24.5, end.trailer_y), 0.05)
        self.assertLess(abs(end.trailer_heading), radians(3))
        for point in plan.points:
            sim.reset(InitialState(
                point.tractor_x, point.tractor_y, point.tractor_heading, point.trailer_heading,
            ))
