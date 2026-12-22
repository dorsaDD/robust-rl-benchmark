"""Multi-seed Q-learning experiment with held-out slip conditions."""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from rrl.agents.q_learning import QLearningAgent
from rrl.environments.gridworld import GridWorld
from rrl.seeding import make_rngs
from rrl.training.loop import train


def run_seed(config, seed):
    rngs = make_rngs(seed)
    env_kwargs = dict(config["environment"])
    if env_kwargs.get("slip", 0) != 0:
        raise ValueError("baseline training slip must be zero")
    env = GridWorld(**env_kwargs)
    env.reset(seed=int(rngs["train"].integers(0, 2**31)))
    evaluation_envs = {}
    for slip in config["evaluation_slips"]:
        test_env = GridWorld(**{**env_kwargs, "slip": float(slip)})
        test_env.reset(seed=int(rngs["eval"].integers(0, 2**31)))
        evaluation_envs[float(slip)] = test_env
    agent = QLearningAgent(
        env.observation_space.n,
        env.action_space.n,
        rngs["agent"],
        **config["agent"],
    )
    return train(agent, env, evaluation_envs, rngs["eval"], **config["training"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/q_learning.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/raw/q_learning.csv"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rows = [
        {"seed": seed, **row}
        for seed in config["seeds"]
        for row in run_seed(config, seed)
    ]
    if not rows:
        raise ValueError("no measurements; check configuration")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    last = max(row["step"] for row in rows)
    print(f"Saved {len(rows)} records to {args.output}")
    for slip in config["evaluation_slips"]:
        values = [
            row["success_rate"]
            for row in rows
            if row["step"] == last and row["eval_slip"] == float(slip)
        ]
        print(f"slip={slip}: mean success={np.mean(values):.3f}, SD={np.std(values, ddof=1):.3f}")


if __name__ == "__main__":
    main()
