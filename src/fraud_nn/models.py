"""Three classifiers with one interface: fit(train, val), then score(x)."""

import copy

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn
from xgboost import XGBClassifier

from .data import Split


class Logistic:
    """Logistic regression with balanced class weights."""

    def __init__(self, seed: int):
        self.model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)

    def fit(self, train: Split, val: Split) -> "Logistic":
        self.model.fit(train.x, train.y)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.model.decision_function(x)


class Boosting:
    """Gradient-boosted trees with early stopping on validation PR-AUC."""

    def __init__(self, seed: int):
        self.model = XGBClassifier(
            n_estimators=600,
            learning_rate=0.1,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            early_stopping_rounds=40,
            random_state=seed,
        )

    def fit(self, train: Split, val: Split) -> "Boosting":
        self.model.fit(train.x, train.y, eval_set=[(val.x, val.y)], verbose=False)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x, output_margin=True)


class Network:
    """Multilayer perceptron.

    Class imbalance is handled in the loss: frauds get a larger weight. The
    weight is the square root of the class ratio, a compromise between no
    correction and the full ratio of about 580.
    """

    def __init__(self, seed: int, epochs: int = 40, patience: int = 6):
        self.seed, self.epochs, self.patience = seed, epochs, patience

    def fit(self, train: Split, val: Split) -> "Network":
        torch.manual_seed(self.seed)
        self.net = nn.Sequential(
            nn.Linear(train.x.shape[1], 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )
        ratio = (train.y == 0).sum() / max((train.y == 1).sum(), 1)
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(np.sqrt(ratio))))
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-3)
        x, y = torch.from_numpy(train.x), torch.from_numpy(train.y.astype(np.float32))

        best, best_state, waited = -1.0, None, 0
        for _ in range(self.epochs):
            self.net.train()
            for batch in torch.randperm(len(x)).split(1024):
                if len(batch) < 2:  # batch normalisation needs two samples
                    continue
                optimiser.zero_grad()
                loss(self.net(x[batch]).squeeze(1), y[batch]).backward()
                optimiser.step()
            quality = average_precision_score(val.y, self.score(val.x))
            if quality > best:
                best, best_state, waited = quality, copy.deepcopy(self.net.state_dict()), 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def score(self, x: np.ndarray) -> np.ndarray:
        self.net.eval()
        return self.net(torch.from_numpy(x)).squeeze(1).numpy()


MODELS = {"Logistic regression": Logistic, "XGBoost": Boosting, "Neural network": Network}
