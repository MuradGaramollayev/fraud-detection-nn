# Walkthrough

Plain-English notes for explaining this project in an interview.

## One-minute version

Only 0.17 % of the payments are frauds. I compare a small neural network with two simpler models in a fair way: same splits, same calibration, same rule for the threshold. XGBoost wins on PR-AUC. I report that openly, because the useful result is knowing when a neural network is not worth it.

## Follow the code

1. `data.py`: download, remove duplicates, split. The mean and standard deviation come from training data only.
2. `models.py`: three classes with `fit` and `score`. The network has layers of 64 and 32 units, batch normalisation and dropout. Training stops when validation PR-AUC no longer improves.
3. `evaluate.py`: calibration, cost and threshold.
4. `train.py`: repeats everything for five splits and writes the results.

## Questions to expect

**Why PR-AUC and not ROC-AUC?** With so few frauds, the false-positive rate stays tiny even when there are many false alarms. ROC-AUC is about 0.97 to 0.98 for all models and hides the difference.

**Why remove duplicates?** The same payment could be in training and in test data. The result would look better than it is.

**What does calibration do?** Class weights push scores up, so they are no longer probabilities. Platt scaling fits a small logistic curve to correct this.

**How is the threshold chosen?** I sort validation payments by probability and compute the cost for every possible cut. A review costs 5, a missed fraud costs its amount. The lowest cost wins.

**Why does the network lose?** The table has few frauds and already processed features. Trees handle this kind of data well with little tuning, and a network usually needs more data or more tuning.

**Why did you not use SMOTE?** Weighting the loss has the same goal without inventing data points.
