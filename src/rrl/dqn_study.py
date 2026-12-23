"""Reproduce the original DQN and test a second training configuration."""

import csv
from collections import deque
from pathlib import Path

import gymnasium as gym

from rrl.stress import SEEDS, SLIPS, NeuralPolicy, maze, measure


class MixedStarts(gym.Wrapper):
    """Use a uniform nonterminal start for half of training episodes."""

    def reset(self, *, seed=None, options=None):
        env = self.unwrapped
        state, info = self.env.reset(seed=seed, options=options)
        if env.np_random.random() < 0.5:
            cells = [divmod(i, env.size) for i in range(env.size**2)]
            valid = [p for p in cells if p != env.goal and p not in env.walls]
            env._position = valid[int(env.np_random.integers(len(valid)))]
            state = env._state()
        return state, info


class DistanceHint(gym.Wrapper):
    """Provide privileged shortest-path feedback during training only."""

    def __init__(self, env):
        super().__init__(env)
        grid = env.unwrapped
        queue = deque([grid.goal])
        self.distance = {grid.goal: 0}
        while queue:
            r, c = queue.popleft()
            for cell in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if (
                    all(0 <= v < grid.size for v in cell)
                    and cell not in grid.walls
                    and cell not in self.distance
                ):
                    self.distance[cell] = self.distance[r, c] + 1
                    queue.append(cell)

    def step(self, action):
        grid = self.unwrapped
        before = self.distance[grid._position]
        state, reward, done, timeout, info = self.env.step(action)
        progress = before - self.distance[grid._position]
        return state, reward + 0.1 * progress, done, timeout, info


def run(seed, variant):
    import torch
    from stable_baselines3 import DQN

    torch.set_num_threads(1)
    steps = 20000
    options = {
        "original": dict(target_update_interval=500),
        "revised": dict(
            target_update_interval=100,
            learning_rate=0.001,
            exploration_fraction=0.6,
            exploration_final_eps=0.1,
        ),
    }
    options["mixed"] = options["revised"]
    options["linear"] = dict(
        **{**options["revised"], "learning_rate": 0.01}, policy_kwargs=dict(net_arch=[])
    )
    options["hint"] = options["revised"]
    env = MixedStarts(maze()) if variant in ("mixed", "linear") else maze()
    if variant == "hint":
        env = DistanceHint(env)
    model = DQN(
        "MlpPolicy",
        env,
        seed=seed,
        device="cpu",
        buffer_size=steps,
        learning_starts=100,
        **options[variant],
    )
    model.learn(total_timesteps=steps)
    rewards = model.replay_buffer.rewards.ravel()
    goals = (rewards >= 1).nonzero()[0]
    policy = NeuralPolicy(model)
    for slip in SLIPS:
        yield dict(
            variant=variant,
            seed=seed,
            training_goals=len(goals),
            first_goal=int(goals[0]) + 1 if len(goals) else "",
            slip=slip,
            **measure(policy, seed, slip, 100),
        )


def main():
    output = Path("results/stress/dqn_study.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in ("original", "revised", "mixed", "linear", "hint"):
        for seed in SEEDS:
            rows.extend(run(seed, variant))
            print(rows[-len(SLIPS)], flush=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
