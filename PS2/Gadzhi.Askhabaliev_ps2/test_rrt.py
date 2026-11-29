import pickle
import unittest

import numpy as np

from angle_util import angle_difference, angle_linspace
from environment import ManipulatorEnv, State
from rrt import RRTPlanner, edge_in_collision


class RRTTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open("data.pickle", "rb") as handle:
            data = pickle.load(handle)
        cls.start = State(np.asarray(data["start_state"], dtype=float))
        cls.goal = State(np.asarray(data["goal_state"], dtype=float))
        cls.env = ManipulatorEnv(
            np.asarray(data["obstacles"]),
            cls.start,
            float(data["collision_threshold"]),
        )

    def test_angle_wrap(self):
        self.assertAlmostEqual(angle_difference(-179.0, 179.0), 2.0)
        sequence = angle_linspace(np.array([179.0]), np.array([-179.0]), 2)
        np.testing.assert_allclose(sequence[:, 0], [179.0, 180.0, -179.0])

    def test_known_edges(self):
        free_a = State(np.array([-160.20, 59.33, 123.61, 110.82]))
        free_b = State(np.array([120.51, 120.12, 71.59, 111.03]))
        blocked_a = State(np.array([-35.39, 123.26, -97.47, 16.57]))
        blocked_b = State(np.array([37.58, -32.63, -143.39, -52.90]))
        self.assertFalse(edge_in_collision(self.env, free_a, free_b))
        self.assertTrue(edge_in_collision(self.env, blocked_a, blocked_b))
        self.assertFalse(self.env.check_collision(blocked_a))
        self.assertFalse(self.env.check_collision(blocked_b))

    def test_steering_respects_joint_limit(self):
        planner = RRTPlanner(self.env, max_angle_step=10.0, seed=0)
        source = State(np.array([179.0, 0.0, 0.0, 0.0]))
        target = State(np.array([-150.0, 100.0, -50.0, 5.0]))
        result = planner._steer(source, target)
        delta = np.abs(angle_difference(result.angles, source.angles))
        self.assertLessEqual(float(np.max(delta)), 10.0 + 1e-10)

    def test_weights_change_nearest_node(self):
        nodes = [
            State(np.array([0.0, 100.0, 0.0, 0.0])),
            State(np.array([20.0, 0.0, 0.0, 0.0])),
        ]
        angles = np.vstack([node.angles for node in nodes])
        sample = State(np.zeros(4))
        equal = RRTPlanner(self.env)
        weighted = RRTPlanner(
            self.env, angle_weights=np.array([10.0, 1.0, 1.0, 1.0]))
        self.assertEqual(equal._nearest(nodes, angles, sample), 1)
        self.assertEqual(weighted._nearest(nodes, angles, sample), 0)

    def test_iteration_limit_is_reported(self):
        planner = RRTPlanner(
            self.env, max_iterations=1, goal_sample_rate=1.0, seed=0)
        with self.assertRaises(RuntimeError):
            planner.plan(self.start, self.goal)
        self.assertEqual(planner.iterations, 1)

    def test_seed_zero_plan(self):
        planner = RRTPlanner(self.env, seed=0)
        plan = planner.plan(self.start, self.goal)
        np.testing.assert_allclose(plan[0].angles, self.start.angles)
        np.testing.assert_allclose(plan[-1].angles, self.goal.angles)
        self.assertTrue(all(
            not edge_in_collision(self.env, first, second)
            for first, second in zip(plan, plan[1:])
        ))
        self.assertEqual(planner.visited_count, 1534)
        self.assertEqual(len(plan), 76)


if __name__ == "__main__":
    unittest.main()
