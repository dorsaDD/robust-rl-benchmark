import csv
from pathlib import Path
from xml.etree import ElementTree

import pytest

from experiments.maze_chart import chart, rates
from rrl.dqn_study import DistanceHint, MixedStarts
from rrl.stress import maze


def test_training_starts_are_valid_and_repeatable():
    env = MixedStarts(maze())
    starts = [env.reset(seed=i)[0] for i in range(100)]
    assert starts == [env.reset(seed=i)[0] for i in range(100)]
    assert 0 in starts and len(set(starts)) > 1
    assert all(divmod(s, 7) not in env.unwrapped.walls and s != 48 for s in starts)
    assert maze().reset()[0] == 0


def test_reference_chart():
    with Path("docs/maze_runs.csv").open() as a, Path("docs/dqn_study.csv").open() as b:
        baseline, study = list(csv.DictReader(a)), list(csv.DictReader(b))
    data = rates(baseline, study)
    assert data["q", 0.3] == pytest.approx(74.6)
    svg = chart(data)
    ElementTree.fromstring(svg)
    assert svg == Path("docs/maze.svg").read_text(encoding="utf-8").strip()
    with pytest.raises(ValueError):
        rates(baseline, study[:-1])


def test_training_hint_does_not_change_goal_or_deadline():
    env = DistanceHint(maze())
    env.reset()
    assert env.distance[0, 0] == 20
    assert env.step(0)[1] == pytest.approx(-0.01)
    for action in [2] * 5 + [1] * 3 + [0] * 4 + [1] * 3 + [2] * 5:
        _, reward, done, timeout, _ = env.step(action)
    assert done and not timeout and reward == pytest.approx(1.1)
    assert maze().reset()[0] == 0
