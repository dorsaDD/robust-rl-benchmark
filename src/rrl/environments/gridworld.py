"""Small Gymnasium GridWorld with stochastic transition slips."""

import gymnasium as gym
from gymnasium import spaces

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))


class GridWorld(gym.Env):
    """Integer observation row * size + column; actions up/right/down/left."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        size=5,
        start=(0, 0),
        goal=(4, 4),
        walls=(),
        slip=0.0,
        max_steps=100,
        step_reward=-0.01,
        goal_reward=1.0,
    ):
        super().__init__()
        self.size = int(size)
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.walls = {tuple(w) for w in walls}
        positions = [self.start, self.goal, *self.walls]
        if self.size < 2:
            raise ValueError("size must be at least 2")
        if any(len(p) != 2 or any(v < 0 or v >= self.size for v in p) for p in positions):
            raise ValueError("positions must be inside grid")
        if self.start == self.goal or self.start in self.walls or self.goal in self.walls:
            raise ValueError("start and goal must be distinct, non-wall cells")
        if not 0 <= slip <= 1:
            raise ValueError("slip must be between 0 and 1")
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.slip = float(slip)
        self.max_steps = int(max_steps)
        self.step_reward = float(step_reward)
        self.goal_reward = float(goal_reward)
        self.observation_space = spaces.Discrete(size * size)
        self.action_space = spaces.Discrete(4)
        self._position = self.start
        self._steps = 0

    def _state(self):
        return self._position[0] * self.size + self._position[1]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._position = self.start
        self._steps = 0
        return self._state(), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("invalid action")
        action = int(action)
        if self.np_random.random() < self.slip:
            action = (action + int(self.np_random.choice((-1, 1)))) % 4
        dr, dc = MOVES[action]
        new = (self._position[0] + dr, self._position[1] + dc)
        if all(0 <= v < self.size for v in new) and new not in self.walls:
            self._position = new
        self._steps += 1
        terminated = self._position == self.goal
        truncated = not terminated and self._steps >= self.max_steps
        reward = self.goal_reward if terminated else self.step_reward
        return self._state(), reward, terminated, truncated, {"is_success": terminated}
