"""Training and offline greedy evaluation measured in environment steps."""

import numpy as np


def evaluate(agent, env, rng, episodes):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    returns, lengths, successes = [], [], []
    for _ in range(episodes):
        state, _ = env.reset()
        total, length = 0.0, 0
        terminated = truncated = False
        while not (terminated or truncated):
            action = agent.greedy_action(state, rng)
            state, reward, terminated, truncated, info = env.step(action)
            total += reward
            length += 1
        returns.append(total)
        lengths.append(length)
        successes.append(info["is_success"])
    return {
        "success_rate": float(np.mean(successes)),
        "mean_return": float(np.mean(returns)),
        "mean_length": float(np.mean(lengths)),
    }


def train(agent, train_env, evaluation_envs, eval_rng, total_steps, eval_every, eval_episodes):
    if total_steps < 1 or eval_every < 1:
        raise ValueError("training budget and interval must be positive")
    state, _ = train_env.reset()
    records = []
    for step in range(1, total_steps + 1):
        action = agent.act(state)
        nxt, reward, terminated, truncated, _ = train_env.step(action)
        agent.update(state, action, reward, nxt, terminated)
        state = nxt
        if terminated or truncated:
            state, _ = train_env.reset()
        if step % eval_every == 0 or step == total_steps:
            for slip, env in evaluation_envs.items():
                records.append({
                    "step": step,
                    "eval_slip": slip,
                    **evaluate(agent, env, eval_rng, eval_episodes),
                })
    return records
