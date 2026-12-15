"""Calibration, threshold choice and metrics."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .data import Split

REVIEW_COST = 5.0


class PlattCalibrator:
    """Maps raw scores to probabilities with a one-dimensional logistic fit."""

    def __init__(self):
        self.model = LogisticRegression(alpha=1e-6)  # practically no regularisation

    def fit(self, score: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self.model.fit(score.reshape(-1, 1), y)
        return self

    def __call__(self, score: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(score.reshape(-1, 1))[:, 1]


def total_cost(flagged: np.ndarray, data: Split, review_cost: float = REVIEW_COST) -> float:
    """Reviewing a flagged payment costs a fixed sum. A missed fraud costs its amount."""
    missed = ~flagged & (data.y == 1)
    return float(review_cost * flagged.sum() + data.amount[missed].sum())


def best_threshold(probability: np.ndarray, data: Split) -> float:
    """Threshold with the lowest cost on validation data."""
    order = np.argsort(-probability, kind="stable")
    p, loss = probability[order], (data.amount * (data.y == 1))[order]
    # cost[k]: the k most suspicious payments are reviewed
    reviewed = np.arange(len(p) + 1) * REVIEW_COST
    missed = loss.sum() - np.concatenate([[0.0], np.cumsum(loss)])
    cost = reviewed + missed
    # A threshold can only cut between different probabilities
    cut_allowed = np.concatenate([[True], p[1:] != p[:-1], [True]])
    k = int(np.argmin(np.where(cut_allowed, cost, np.inf)))
    return float(p[k - 1]) if k else float("inf")


def metrics(probability: np.ndarray, threshold: float, data: Split) -> dict[str, float]:
    """Metrics on one dataset."""
    flagged = probability >= threshold
    hits = int((flagged & (data.y == 1)).sum())
    return {
        "pr_auc": float(average_precision_score(data.y, probability)),
        "roc_auc": float(roc_auc_score(data.y, probability)),
        "brier": float(brier_score_loss(data.y, probability)),
        "threshold": threshold,
        "precision": hits / max(int(flagged.sum()), 1),
        "recall": hits / int((data.y == 1).sum()),
        "cost_share": total_cost(flagged, data) / total_cost(np.zeros_like(flagged), data),
    }
