"""Train and compare all models: python -m fraud_nn.train"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from .data import load, split
from .evaluate import PlattCalibrator, best_threshold, metrics
from .models import MODELS

ROOT = Path(__file__).resolve().parents[2]
COLOURS = {"Logistic regression": "#64748b", "XGBoost": "#b45309", "Neural network": "#1d4ed8"}


def run(frame, seed: int) -> dict:
    """One split: fit on training data, calibrate and choose on validation, report on test."""
    train, val, test = split(frame, seed)
    out = {}
    for name, model_class in MODELS.items():
        model = model_class(seed).fit(train, val)
        calibrate = PlattCalibrator().fit(model.score(val.x), val.y)
        threshold = best_threshold(calibrate(model.score(val.x)), val)
        probability = calibrate(model.score(test.x))
        out[name] = {"metrics": metrics(probability, threshold, test), "probability": probability}
    return {"models": out, "y": test.y}


def plot(result: dict, folder: Path) -> None:
    """Precision-recall and calibration curves for one split."""
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for name, item in result["models"].items():
        precision, recall, _ = precision_recall_curve(result["y"], item["probability"])
        axes[0].plot(recall, precision, color=COLOURS[name], lw=1.8, label=name)
        edges = [0, 0.001, 0.01, 0.1, 0.5, 1.0001]
        bins = np.digitize(item["probability"], edges) - 1
        used = [b for b in range(len(edges) - 1) if (bins == b).sum() >= 10]
        predicted = [item["probability"][bins == b].mean() for b in used]
        observed = [result["y"][bins == b].mean() for b in used]
        axes[1].plot(predicted, observed, "o-", color=COLOURS[name], lw=1.5, label=name)
    axes[1].plot([0, 1], [0, 1], ls=":", color="black", lw=1)
    axes[0].set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02))
    axes[1].set(xlabel="Predicted probability", ylabel="Observed fraud rate")
    axes[0].legend(frameon=False, loc="lower left")
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(folder / "curves.png")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data", help="dataset folder")
    parser.add_argument("--seeds", type=int, default=5, help="number of random splits")
    args = parser.parse_args()
    frame = load(args.cache)
    runs = [run(frame, seed) for seed in range(args.seeds)]
    summary = {}
    for name in MODELS:
        rows = [r["models"][name]["metrics"] for r in runs]
        summary[name] = {
            key: {
                "mean": float(np.mean([r[key] for r in rows])),
                "std": float(np.std([r[key] for r in rows])),
            }
            for key in rows[0]
        }
    results = {
        "rows": len(frame),
        "frauds": int(frame["Class"].sum()),
        "splits": args.seeds,
        "models": summary,
    }
    print(json.dumps(results, indent=2))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/results.json").write_text(json.dumps(results, indent=2) + "\n", newline="\n")
    plot(runs[0], ROOT / "docs/figures")


if __name__ == "__main__":
    main()
