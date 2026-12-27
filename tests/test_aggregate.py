"""Seed-level bootstrap used for every reported interval."""

import numpy as np
import pytest

from analysis.aggregate import mean_ci


def test_interval_is_reproducible_and_brackets_the_seed_mean():
    seeds = [0.2, 0.4, 0.5, 0.7, 0.9]
    first, again = mean_ci(seeds), mean_ci(seeds)
    assert first == again
    assert first["mean"] == pytest.approx(np.mean(seeds))
    low, high = first["ci95"]
    assert min(seeds) <= low <= first["mean"] <= high <= max(seeds)
    assert first["seed_values"] == seeds
    assert mean_ci(seeds, seed=92)["ci95"] != first["ci95"]


def test_constant_and_single_seed_samples_have_a_zero_width_interval():
    assert mean_ci([0.6, 0.6, 0.6])["ci95"] == [pytest.approx(0.6), pytest.approx(0.6)]
    assert mean_ci([1.0]) == {"mean": 1.0, "ci95": [1.0, 1.0], "seed_values": [1.0]}


def test_empty_sample_is_refused():
    with pytest.raises(ValueError, match="empty sample"):
        mean_ci([])
