import numpy as np
import pandas as pd
import pytest

from model_evaluation import calibration_table, group_table, rates, wilson
from model_training import split_indices


def test_rates():
    y = np.array([1, 1, 0, 0, 0])
    prob = np.array([0.9, 0.1, 0.8, 0.2, 0.1])
    assert rates(y, prob, 0.5) == pytest.approx({
        "recall": 1 / 2, "specificity": 2 / 3, "precision": 1 / 2,
        "missed_per_1000": 200, "false_alarms_per_1000": 200})


def test_wilson_matches_known_interval():
    assert wilson(8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-3)


def test_calibration_table_on_perfect_probabilities():
    rng = np.random.default_rng(0)
    prob = rng.random(50_000)
    table = calibration_table((rng.random(50_000) < prob).astype(int), prob)
    assert len(table) == 10
    np.testing.assert_allclose(table["predicted"], table["observed"], atol=0.03)


def test_group_table_leaves_out_missing_labels():
    labels = {"Group": pd.Series(["a", "a", "b", "b", None])}
    table = group_table(labels, np.array([1, 0, 1, 0, 1]), np.array([0.9, 0.1, 0.2, 0.1, 0.9]), 0.5)
    assert table["group"].tolist() == ["a", "b"]
    assert table["people"].tolist() == [2, 2]
    assert table["recall"].tolist() == [1, 0]


def test_splits_cover_every_row_once():
    status = np.repeat([0, 1, 2], [800, 50, 150])
    parts = split_indices(status)
    assert [len(p) for p in parts] == [700, 100, 200]
    assert sorted(np.concatenate(parts)) == list(range(1000))
