import numpy as np
import pandas as pd
import pytest

from fraud_nn.data import Split, split
from fraud_nn.evaluate import REVIEW_COST, PlattCalibrator, best_threshold, total_cost
from fraud_nn.models import MODELS
from fraud_nn.train import run


@pytest.fixture(scope="module")
def frame():
    """Synthetic stand-in, so that tests need no download."""
    rng = np.random.default_rng(0)
    y = (rng.random(6000) < 0.03).astype(int)
    columns = {f"V{i}": rng.normal(2.0 * y * (i < 3), 1) for i in range(1, 6)}
    return pd.DataFrame({**columns, "Amount": rng.exponential(80, 6000), "Class": y})


def test_split_is_disjoint_stratified_and_scaled(frame):
    parts = split(frame, 0)
    assert [len(p.y) for p in parts] == [3600, 1200, 1200]
    rates = [p.y.mean() for p in parts]
    assert max(rates) - min(rates) < 0.002
    assert np.allclose(parts[0].x.mean(axis=0), 0, atol=1e-4)
    assert not np.allclose(parts[2].x.mean(axis=0), 0, atol=1e-6)


def test_cost():
    data = Split(np.empty((3, 0)), np.array([1, 0, 1]), np.array([100.0, 10.0, 40.0]))
    assert total_cost(np.array([True, True, False]), data) == 2 * REVIEW_COST + 40


def test_best_threshold_is_optimal():
    rng = np.random.default_rng(1)
    p = rng.random(300).round(2)  # rounding creates ties
    data = Split(
        np.empty((300, 0)), (rng.random(300) < p / 3).astype(int), rng.exponential(60, 300)
    )
    candidates = [*np.unique(p), np.inf]
    best = min(total_cost(p >= t, data) for t in candidates)
    assert total_cost(p >= best_threshold(p, data), data) == pytest.approx(best)


def test_calibration_keeps_the_order():
    score = np.linspace(-3, 3, 200)
    y = (np.random.default_rng(0).random(200) < 1 / (1 + np.exp(-score))).astype(int)
    probability = PlattCalibrator().fit(score, y)(score)
    assert np.all(np.diff(probability) > 0)
    assert probability.mean() == pytest.approx(y.mean(), abs=0.01)


def test_all_models_beat_chance(frame):
    result = run(frame, 0)
    assert set(result["models"]) == set(MODELS)
    for item in result["models"].values():
        assert item["metrics"]["pr_auc"] > 10 * result["y"].mean()
        assert item["metrics"]["cost_share"] < 1


def test_training_is_repeatable(frame):
    first, second = (run(frame, 3)["models"]["Neural network"]["probability"] for _ in range(2))
    assert np.allclose(first, second)
