"""Off-policy tabular Q-learning with epsilon-greedy exploration."""

import numpy as np


class QLearningAgent:
    def __init__(self, n_states, n_actions, rng, alpha=0.1, gamma=0.99, epsilon=0.1):
        if n_states < 1 or n_actions < 1:
            raise ValueError("state/action count must be positive")
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1 or not 0 <= epsilon <= 1:
            raise ValueError("invalid learning parameters")
        self.q = np.zeros((n_states, n_actions), dtype=float)
        self.rng = rng
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon

    def greedy_action(self, state, rng):
        row = self.q[state]
        return int(rng.choice(np.flatnonzero(row == row.max())))

    def act(self, state):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.q.shape[1]))
        return self.greedy_action(state, self.rng)

    def update(self, state, action, reward, next_state, terminated):
        future = 0.0 if terminated else self.q[next_state].max()
        self.q[state, action] += self.alpha * (
            reward + self.gamma * future - self.q[state, action]
        )
