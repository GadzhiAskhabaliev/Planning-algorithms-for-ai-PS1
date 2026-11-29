import csv
import json
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from angle_util import angle_difference, angle_linspace
from environment import ManipulatorEnv, State
from rrt import RRTPlanner, edge_in_collision


OUT = Path("results")
OUT.mkdir(exist_ok=True)


def load_problem():
    with open("data.pickle", "rb") as handle:
        data = pickle.load(handle)
    start = State(np.asarray(data["start_state"], dtype=float))
    goal = State(np.asarray(data["goal_state"], dtype=float))
    env = ManipulatorEnv(
        obstacles=np.asarray(data["obstacles"], dtype=float),
        initial_state=start,
        collision_threshold=float(data["collision_threshold"]),
    )
    return data, env, start, goal


def draw_obstacles(ax, obstacles, threshold):
    for x, y, radius in obstacles:
        ax.add_patch(plt.Circle((x, y), radius, color="0.25"))
        ax.add_patch(
            plt.Circle(
                (x, y),
                radius + threshold,
                fill=False,
                edgecolor="0.55",
                linestyle="--",
                linewidth=0.7,
            )
        )


def draw_state(ax, state, color="tab:blue", alpha=1.0, linewidth=2.2):
    joints = state.joints
    ax.plot(
        joints[:, 0],
        joints[:, 1],
        color=color,
        alpha=alpha,
        linewidth=linewidth,
        marker="o",
        markersize=3,
    )
    ax.plot(joints[0, 0], joints[0, 1], "kx", markersize=7)


def format_workspace(ax, data):
    draw_obstacles(
        ax,
        np.asarray(data["obstacles"]),
        float(data["collision_threshold"]),
    )
    ax.set_aspect("equal")
    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(-3.1, 3.1)
    ax.grid(alpha=0.15)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def task1_figures(data, env, start, goal):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, state, title, color in [
        (axes[0], start, "Start: [0, 0, 0, 0]", "tab:blue"),
        (axes[1], goal, "Goal: [-180, -60, 72, -60]", "tab:green"),
    ]:
        draw_state(ax, state, color)
        format_workspace(ax, data)
        ax.set_title(f"{title}\ncollision={env.check_collision(state)}")
    fig.tight_layout()
    fig.savefig(OUT / "task1_start_goal.pdf", bbox_inches="tight")
    plt.close(fig)

    configurations = [
        np.array([-52.23, 104.59, 145.85, -116.15]),
        np.array([55.00, -72.61, 168.11, 151.15]),
        np.array([-115.58, 50.37, -11.78, -46.62]),
        np.array([48.91, 90.98, 5.46, 117.32]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, angles in zip(axes.flat, configurations):
        state = State(angles)
        collision = env.check_collision(state)
        draw_state(ax, state, "tab:red" if collision else "tab:blue")
        format_workspace(ax, data)
        rounded = ", ".join(f"{value:.0f}" for value in angles)
        ax.set_title(f"[{rounded}]\ncollision={collision}")
    fig.tight_layout()
    fig.savefig(OUT / "task1_random_states.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_edge_example(data, env, start_angles, end_angles, output, title):
    start = State(np.asarray(start_angles, dtype=float))
    end = State(np.asarray(end_angles, dtype=float))
    sequence = angle_linspace(start.angles, end.angles, 20)
    collisions = [env.check_collision(State(q)) for q in sequence]

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(sequence)))
    for i, (angles, color) in enumerate(zip(sequence, colors)):
        state = State(angles)
        draw_state(
            ax,
            state,
            "tab:red" if collisions[i] else color,
            alpha=0.22 if i not in (0, len(sequence) - 1) else 1.0,
            linewidth=1.3,
        )
    format_workspace(ax, data)
    ax.set_title(
        f"{title}: edge collision={any(collisions)} "
        f"({sum(collisions)}/{len(collisions)} sampled states)"
    )
    fig.tight_layout()
    fig.savefig(OUT / output, bbox_inches="tight")
    plt.close(fig)
    return {
        "start": start.angles.tolist(),
        "end": end.angles.tolist(),
        "samples": len(sequence),
        "colliding_samples": int(sum(collisions)),
        "edge_in_collision": bool(any(collisions)),
        "endpoints_free": bool(not collisions[0] and not collisions[-1]),
    }


def trajectory_l1(plan):
    return float(
        sum(
            np.abs(angle_difference(b.angles, a.angles)).sum()
            for a, b in zip(plan, plan[1:])
        )
    )


def run_rrt_trials(env, start, goal):
    settings = [
        ("step_5", 5.0, np.ones(4)),
        ("baseline_step_10", 10.0, np.ones(4)),
        ("step_20", 20.0, np.ones(4)),
        ("weighted_step_10", 10.0, np.array([2.0, 1.5, 1.0, 0.75])),
    ]
    seeds = [0, 1, 2, 3, 4]
    rows = []

    for name, step, weights in settings:
        for seed in seeds:
            planner = RRTPlanner(
                env,
                angle_weights=weights,
                max_angle_step=step,
                max_iterations=30000,
                seed=seed,
            )
            started = time.perf_counter()
            try:
                plan = planner.plan(start, goal)
                success = True
                plan_states = len(plan)
                path_l1 = trajectory_l1(plan)
                valid = all(
                    not edge_in_collision(env, a, b)
                    for a, b in zip(plan, plan[1:])
                )
            except RuntimeError:
                success = False
                plan_states = 0
                path_l1 = np.nan
                valid = False
            rows.append({
                "setting": name,
                "seed": seed,
                "step_deg": step,
                "weights": "/".join(f"{w:g}" for w in weights),
                "success": success,
                "visited": planner.visited_count,
                "iterations": planner.iterations,
                "plan_states": plan_states,
                "path_l1_deg": path_l1,
                "valid": valid,
                "runtime_s": time.perf_counter() - started,
            })
            print(rows[-1], flush=True)

    with open(OUT / "rrt_trials.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summaries = {}
    for name, _, _ in settings:
        group = [row for row in rows if row["setting"] == name]
        successful = [row for row in group if row["success"]]
        summaries[name] = {
            "successes": len(successful),
            "runs": len(group),
            "median_visited": float(np.median(
                [row["visited"] for row in successful])) if successful else None,
            "median_plan_states": float(np.median(
                [row["plan_states"] for row in successful])) if successful else None,
            "median_path_l1_deg": float(np.median(
                [row["path_l1_deg"] for row in successful])) if successful else None,
            "median_runtime_s": float(np.median(
                [row["runtime_s"] for row in successful])) if successful else None,
        }

    with open(OUT / "summary.json", "w") as handle:
        json.dump(summaries, handle, indent=2)

    labels = list(summaries)
    display_labels = ["5° equal", "10° equal", "20° equal", "10° weighted"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, key, ylabel in [
        (axes[0], "median_visited", "Median visited states"),
        (axes[1], "median_plan_states", "Median plan states"),
        (axes[2], "median_path_l1_deg", "Median path L1 [deg]"),
    ]:
        values = [
            summaries[label][key] if summaries[label][key] is not None else 0
            for label in labels
        ]
        ax.bar(range(len(labels)), values, color="tab:blue")
        ax.set_xticks(
            range(len(labels)), display_labels, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "rrt_experiments.pdf", bbox_inches="tight")
    plt.close(fig)
    return summaries


def main():
    data, env, start, goal = load_problem()
    task1_figures(data, env, start, goal)

    edge_results = {
        "free_edge": plot_edge_example(
            data,
            env,
            [-160.20, 59.33, 123.61, 110.82],
            [120.51, 120.12, 71.59, 111.03],
            "task2_free_edge.pdf",
            "Free interpolation",
        ),
        "blocked_edge": plot_edge_example(
            data,
            env,
            [-35.39, 123.26, -97.47, 16.57],
            [37.58, -32.63, -143.39, -52.90],
            "task2_blocked_edge.pdf",
            "Blocked interpolation",
        ),
    }
    with open(OUT / "edge_checks.json", "w") as handle:
        json.dump(edge_results, handle, indent=2)
    print(json.dumps(edge_results, indent=2))
    print(json.dumps(run_rrt_trials(env, start, goal), indent=2))


if __name__ == "__main__":
    main()
