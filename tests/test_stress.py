import pytest

from rrl.stress import SEEDS, RandomPolicy, fit, maze, measure, summarize
from rrl.training.loop import evaluate


class Fixed:
    def __init__(self, actions):
        self.actions = iter(actions)

    def greedy_action(self, state, rng):
        return next(self.actions)


def test_timeout_counts_as_failure():
    result = evaluate(Fixed([0] * 36), maze(), None, 1)
    assert result == pytest.approx(dict(success_rate=0, mean_return=-0.36, mean_length=36))


def test_goal_on_last_step_counts_as_success():
    path = [2] * 5 + [1] * 3 + [0] * 4 + [1] * 3 + [2] * 5
    result = evaluate(Fixed([0] * 16 + path), maze(), None, 1)
    assert result == pytest.approx(dict(success_rate=1, mean_return=0.65, mean_length=36))


def test_repeatable_random_evaluation():
    agent = RandomPolicy()
    assert measure(agent, 11, 0.3, 5) == measure(agent, 11, 0.3, 5)


def test_seed_statistics():
    rows = [
        dict(agent="q", slip=0.3, seed=s, success_rate=i / 4, mean_return=0, mean_length=36)
        for i, s in enumerate(SEEDS)
    ]
    (result,) = summarize(rows)
    assert result["success_rate"] == 0.5
    assert result["success_rate_sd"] == pytest.approx(0.39528471)
    with pytest.raises(ValueError):
        list(summarize(rows[:-1] + rows[:1]))


@pytest.mark.parametrize("name", ["dqn", "ppo"])
def test_optional_policies(name):
    pytest.importorskip("stable_baselines3")
    policy = fit(name, 11, 200)
    assert 0 <= measure(policy, 11, 0.3, 2)["success_rate"] <= 1
