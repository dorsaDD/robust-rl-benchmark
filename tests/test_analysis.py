"""Tests for seed-level experiment summaries."""

import pytest

from experiments.analyze_results import summarize


def test_means_and_sample_sd():
    rows = [
        {"seed": "1", "step": "100", "eval_slip": "0.1", "success_rate": "0.5"},
        {"seed": "2", "step": "100", "eval_slip": "0.1", "success_rate": "0.9"},
    ]
    summary = summarize(rows)
    assert len(summary) == 1
    assert summary[0]["n_seeds"] == 2
    assert summary[0]["mean_success_rate"] == pytest.approx(0.7)
    assert summary[0]["sd_success_rate"] == pytest.approx(0.2828427125)


def test_duplicate_measurements_fail():
    row = {"seed": "1", "step": "100", "eval_slip": "0.1", "success_rate": "0.5"}
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([row, row])


def test_empty_and_invalid_input_fail():
    with pytest.raises(ValueError, match="No experiment"):
        summarize([])
    with pytest.raises(ValueError, match="Missing"):
        summarize([{"seed": 1}])
