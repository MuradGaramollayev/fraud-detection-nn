"""Loading and splitting the public credit-card fraud dataset."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

OPENML_ID = 1597


@dataclass(frozen=True)
class Split:
    """Features, labels and transaction amounts of one part of the data."""

    x: np.ndarray
    y: np.ndarray
    amount: np.ndarray


def load(cache: Path) -> pd.DataFrame:
    """Download the dataset once (about 150 MB) and drop exact duplicates.

    Duplicates would otherwise appear in both training and test data.
    """
    frame = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="pandas", data_home=cache).frame
    frame["Class"] = frame["Class"].astype(int)
    return frame.drop_duplicates(ignore_index=True)


def split(frame: pd.DataFrame, seed: int) -> tuple[Split, Split, Split]:
    """Stratified 60/20/20 split into training, validation and test data.

    The amount is log-transformed. Scaling uses training statistics only.
    """
    x = frame.drop(columns="Class").to_numpy(dtype=np.float32, copy=True)
    y = frame["Class"].to_numpy()
    amount = frame["Amount"].to_numpy(dtype=float)
    x[:, frame.columns.get_loc("Amount")] = np.log1p(amount)
    rows = np.arange(len(y))
    train, rest = train_test_split(rows, test_size=0.4, stratify=y, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    mean, std = x[train].mean(axis=0), x[train].std(axis=0) + 1e-9
    x = (x - mean) / std
    return tuple(Split(x[part], y[part], amount[part]) for part in (train, val, test))
