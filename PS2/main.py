import numpy as np
import pickle
from environment import State, ManipulatorEnv
from angle_util import angle_difference, angle_linspace
from rrt import RRTPlanner, weighted_l1
from video_util import animate_plan


def densify(plan, resolution=3.0):
    result = [plan[0]]
    for start, end in zip(plan, plan[1:]):
        delta = np.abs(angle_difference(end.angles, start.angles))
        n_steps = max(1, int(np.ceil(np.max(delta) / resolution)))
        for angles in angle_linspace(start.angles, end.angles, n_steps)[1:]:
            result.append(State(angles))
    return result


def main():
    with open("data.pickle", "rb") as handle:
        data = pickle.load(handle)

    start_state = State(np.array(data["start_state"]))
    goal_state = State(np.array(data["goal_state"]))
    env = ManipulatorEnv(obstacles=np.array(data["obstacles"]),
                         initial_state=start_state,
                         collision_threshold=data["collision_threshold"])

    planner = RRTPlanner(env, distance_fn=weighted_l1, seed=0)

    plan = planner.plan(start_state, goal_state)
    print(f"Visited states: {planner.visited_count}")
    print(f"RRT iterations: {planner.iterations}")
    print(f"Trajectory states: {len(plan)}")

    animate_plan(env, densify(plan), "solve_4R.mp4")


if __name__ == '__main__':
    main()
