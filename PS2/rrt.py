from typing import Callable, List, Optional

import numpy as np

from angle_util import angle_difference, angle_linspace
from environment import State, ManipulatorEnv


def weighted_l1(state1: State,
                state2: State,
                weights: Optional[np.ndarray] = None) -> float:
    """Wrapped L1 distance on the four joint angles."""
    if weights is None:
        weights = np.ones(4)
    delta = np.abs(angle_difference(state1.angles, state2.angles))
    return float(np.dot(weights, delta))


def edge_in_collision(env: ManipulatorEnv,
                      start: State,
                      end: State,
                      resolution: float = 2.0) -> bool:
    """Check the shortest angular interpolation between two configurations."""
    delta = np.abs(angle_difference(end.angles, start.angles))
    n_steps = max(1, int(np.ceil(np.max(delta) / resolution)))
    for angles in angle_linspace(start.angles, end.angles, n_steps):
        if env.check_collision(State(angles)):
            return True
    return False


class RRTPlanner:

    def __init__(self,
                 env: ManipulatorEnv,
                 distance_fn: Callable = weighted_l1,
                 angle_weights: Optional[np.ndarray] = None,
                 max_angle_step: float = 10.0,
                 collision_resolution: float = 2.0,
                 goal_sample_rate: float = 0.15,
                 max_iterations: int = 50000,
                 seed: Optional[int] = None):
        self._env = env
        self._distance_fn = distance_fn
        self._angle_weights = (
            np.ones(4) if angle_weights is None
            else np.asarray(angle_weights, dtype=float))
        if self._angle_weights.shape != (4,):
            raise ValueError("angle_weights must have shape (4,)")
        self._max_angle_step = max_angle_step
        self._collision_resolution = collision_resolution
        self._goal_sample_rate = goal_sample_rate
        self._max_iterations = max_iterations
        self._rng = np.random.default_rng(seed)
        self.visited_count = 0
        self.iterations = 0

    def plan(self,
             start_state: State,
             goal_state: State) -> List[State]:
        if self._env.check_collision(start_state):
            raise ValueError("Start configuration is in collision")
        if self._env.check_collision(goal_state):
            raise ValueError("Goal configuration is in collision")

        nodes = [start_state]
        node_angles = np.empty((self._max_iterations + 2, 4), dtype=float)
        node_angles[0] = start_state.angles
        parents = [-1]

        for iteration in range(1, self._max_iterations + 1):
            sample = self._sample(goal_state)
            nearest_index = self._nearest(nodes, node_angles, sample)
            new_state = self._steer(nodes[nearest_index], sample)

            if np.allclose(
                    angle_difference(new_state.angles,
                                     nodes[nearest_index].angles), 0.0):
                continue
            if edge_in_collision(
                    self._env,
                    nodes[nearest_index],
                    new_state,
                    self._collision_resolution):
                continue

            nodes.append(new_state)
            node_angles[len(nodes) - 1] = new_state.angles
            parents.append(nearest_index)
            new_index = len(nodes) - 1

            goal_delta = np.abs(
                angle_difference(goal_state.angles, new_state.angles))
            if (np.max(goal_delta) <= self._max_angle_step
                    and not edge_in_collision(
                        self._env,
                        new_state,
                        goal_state,
                        self._collision_resolution)):
                nodes.append(goal_state)
                node_angles[len(nodes) - 1] = goal_state.angles
                parents.append(new_index)
                self.visited_count = len(nodes)
                self.iterations = iteration
                return self._reconstruct(nodes, parents, len(nodes) - 1)

        self.visited_count = len(nodes)
        self.iterations = self._max_iterations
        raise RuntimeError(
            f"RRT did not reach the goal after {self._max_iterations} iterations")

    def _sample(self, goal_state: State) -> State:
        if self._rng.random() < self._goal_sample_rate:
            return goal_state
        return State(self._rng.uniform(-180.0, 180.0, size=4))

    def _nearest(self,
                 nodes: List[State],
                 node_angles: np.ndarray,
                 sample: State) -> int:
        if self._distance_fn is weighted_l1:
            delta = (node_angles[:len(nodes)] - sample.angles + 180.0) % 360.0 - 180.0
            distances = np.abs(delta) @ self._angle_weights
            return int(np.argmin(distances))
        return min(
            range(len(nodes)),
            key=lambda i: self._distance_fn(nodes[i], sample),
        )

    def _steer(self, source: State, target: State) -> State:
        delta = angle_difference(target.angles, source.angles)
        largest = float(np.max(np.abs(delta)))
        if largest > self._max_angle_step:
            delta *= self._max_angle_step / largest
        angles = (source.angles + delta + 180.0) % 360.0 - 180.0
        return State(angles)

    @staticmethod
    def _reconstruct(nodes: List[State],
                     parents: List[int],
                     index: int) -> List[State]:
        plan = []
        while index != -1:
            plan.append(nodes[index])
            index = parents[index]
        plan.reverse()
        return plan
