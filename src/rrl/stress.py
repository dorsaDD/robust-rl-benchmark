"""Finite-horizon transfer experiment. Run with python -m rrl.stress."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from rrl.agents.q_learning import QLearningAgent
from rrl.environments.gridworld import GridWorld
from rrl.seeding import make_rngs
from rrl.training.loop import evaluate, train

SEEDS = (11, 23, 37, 41, 53)
SLIPS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
METRICS = ("success_rate", "mean_return", "mean_length")
WALLS = [(i, 2) for i in range(5)] + [(i, 4) for i in range(2, 7)]


def maze(slip=0.0):
    return GridWorld(size=7, goal=(6, 6), walls=WALLS, max_steps=36, slip=slip)


class RandomPolicy:
    def greedy_action(self, state, rng):
        return int(rng.integers(4))


class NeuralPolicy:
    def __init__(self, model):
        self.actions, _ = model.predict(np.arange(49), deterministic=True)

    def greedy_action(self, state, rng):
        return int(self.actions[state])


def fit(name, seed, steps):
    if name == "random":
        return RandomPolicy()
    env = maze()
    if name == "q":
        streams = make_rngs(seed)
        env.reset(seed=int(streams["train"].integers(2**31)))
        agent = QLearningAgent(49, 4, streams["agent"])
        train(agent, env, {}, streams["eval"], steps, steps, 1)
        return agent

    import torch
    from stable_baselines3 import DQN, PPO

    torch.set_num_threads(1)
    if name == "dqn":
        model = DQN(
            "MlpPolicy",
            env,
            seed=seed,
            device="cpu",
            buffer_size=steps,
            learning_starts=100,
            target_update_interval=500,
        )
    elif name == "ppo":
        model = PPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=200, batch_size=50)
    else:
        raise ValueError(name)
    model.learn(total_timesteps=steps)
    return NeuralPolicy(model)


def measure(policy, seed, slip, episodes):
    env = maze(slip)
    noise, actions = np.random.SeedSequence([seed, int(100 * slip), 99]).spawn(2)
    env.reset(seed=int(noise.generate_state(1)[0]))
    return evaluate(policy, env, np.random.default_rng(actions), episodes)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["agent"], row["slip"]].append(row)
    for (name, slip), group in groups.items():
        if sorted(r["seed"] for r in group) != list(SEEDS):
            raise ValueError("Expected one record per seed")
        result = dict(agent=name, slip=slip, n=len(group))
        for metric in METRICS:
            values = [r[metric] for r in group]
            result[metric] = np.mean(values)
            result[metric + "_sd"] = np.std(values, ddof=1)
            result[metric + "_ci95_half_width"] = 2.776445 * result[metric + "_sd"] / np.sqrt(5)
        yield result


def plot(summary, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 4), layout="constrained")
    for ax, metric, title in zip(
        fig.subplots(1, 3),
        METRICS,
        ("Success rate", "Episode return", "Steps per episode"),
        strict=True,
    ):
        for name in sorted({r["agent"] for r in summary}):
            rows = [r for r in summary if r["agent"] == name]
            ax.errorbar(
                SLIPS,
                [r[metric] for r in rows],
                yerr=[r[metric + "_sd"] for r in rows],
                label=name,
                marker="o",
                capsize=3,
            )
        ax.set(title=title, xlabel="Evaluation slip probability")
        ax.legend()
    fig.suptitle("7×7 maze · 36-step limit · mean ± one SD across five seeds")
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep", action="store_true", help="Include DQN and PPO")
    args = parser.parse_args()
    output = Path("results/stress") / ("all" if args.deep else "baseline")
    output.mkdir(parents=True, exist_ok=True)
    names = ["random", "q"] + (["dqn", "ppo"] if args.deep else [])
    rows = []
    for name in names:
        for seed in SEEDS:
            print(name, seed, flush=True)
            policy = fit(name, seed, 20000)
            for slip in SLIPS:
                rows.append(
                    dict(agent=name, seed=seed, slip=slip, **measure(policy, seed, slip, 100))
                )
    summary = list(summarize(rows))
    for filename, data in [("raw.csv", rows), ("summary.csv", summary)]:
        with (output / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    plot(summary, output / "comparison.png")
    print(output)


if __name__ == "__main__":
    main()
