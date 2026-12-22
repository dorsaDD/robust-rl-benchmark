import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rrl.agents.q_learning import QLearningAgent
from rrl.environments.gridworld import GridWorld
from rrl.seeding import make_rngs
from rrl.training.loop import evaluate, train


def test_gym_api():
    check_env(GridWorld(slip=0.2), skip_render_check=True)


def test_walls_and_boundaries():
    env = GridWorld(walls=[(0, 1)])
    env.reset(seed=0)
    assert env.step(0)[0] == 0
    assert env.step(1)[0] == 0
    assert env.step(2)[0] == 5


def test_terminal_transition_has_no_bootstrap():
    agent = QLearningAgent(3, 2, np.random.default_rng(42), alpha=0.5, gamma=0.9)
    agent.q[1] = [100, 90]
    agent.update(0, 0, 1, 1, terminated=True)
    assert agent.q[0, 0] == pytest.approx(0.5)


def test_non_terminal_transition_bootstraps():
    agent = QLearningAgent(3, 2, np.random.default_rng(42), alpha=0.5, gamma=0.9)
    agent.q[1] = [10, 4]
    agent.update(0, 0, 1, 1, terminated=False)
    assert agent.q[0, 0] == pytest.approx(5.0)


def test_evaluation_does_not_update_policy():
    agent = QLearningAgent(4, 4, np.random.default_rng(1))
    env = GridWorld(size=2, goal=(0, 1), max_steps=3)
    env.reset(seed=2)
    before = agent.q.copy()
    evaluate(agent, env, np.random.default_rng(3), 5)
    np.testing.assert_array_equal(agent.q, before)


def test_train_evaluates_multiple_conditions_and_final_checkpoint():
    agent = QLearningAgent(4, 4, np.random.default_rng(1))
    env = GridWorld(size=2, goal=(0, 1), max_steps=3)
    env.reset(seed=10)
    evaluation_envs = {
        0.0: GridWorld(size=2, goal=(0, 1), max_steps=3),
        0.2: GridWorld(size=2, goal=(0, 1), max_steps=3, slip=0.2),
    }
    for i, evaluation_env in enumerate(evaluation_envs.values()):
        evaluation_env.reset(seed=20 + i)
    rows = train(agent, env, evaluation_envs, np.random.default_rng(4), 9, 5, 2)
    assert len(rows) == 4
    assert {row["eval_slip"] for row in rows} == {0.0, 0.2}


def test_seeded_streams():
    a, b = make_rngs(101), make_rngs(101)
    for name in ("agent", "train", "eval"):
        np.testing.assert_array_equal(
            a[name].integers(100, size=20),
            b[name].integers(100, size=20),
        )
