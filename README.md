# fraud-detection-nn

Card-fraud detection on heavily imbalanced public data: a small neural network compared with logistic regression and XGBoost.

[![CI](https://github.com/MuradGaramollayev/fraud-detection-nn/actions/workflows/ci.yml/badge.svg)](https://github.com/MuradGaramollayev/fraud-detection-nn/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> Reimplementation (2026) of my project for the Neural Networks course. The original code was lost.

## Results

Mean and standard deviation over five random splits, from `python -m fraud_nn.train` ([results/results.json](results/results.json)). After removing duplicates the data has 275,663 payments, of which 473 are frauds (0.17 %).

| Model | PR-AUC | Precision | Recall | Remaining cost |
|---|---|---|---|---|
| Logistic regression | 0.727 ± 0.077 | 0.62 ± 0.17 | 0.82 ± 0.05 | 27 % ± 5 % |
| XGBoost | **0.848 ± 0.033** | 0.83 ± 0.09 | 0.82 ± 0.05 | 26 % ± 6 % |
| Neural network | 0.764 ± 0.059 | 0.79 ± 0.14 | 0.79 ± 0.05 | 26 % ± 6 % |

**The neural network does not beat XGBoost.** It ranks payments slightly better than logistic regression and clearly worse than the boosted trees. With thresholds chosen by cost, all three models end up at about the same cost, and the differences are smaller than the spread between splits. For this kind of table, boosted trees are the sensible first choice.

"Remaining cost" is the cost of missed frauds plus reviews, relative to having no detection. Each review is assumed to cost 5 currency units.

![Precision-recall and calibration](docs/figures/curves.png)

The curves show the first split. Calibration is rough in the middle, where only a few payments fall.

## Method

```mermaid
flowchart LR
    D[Public dataset] --> U[Remove duplicates]
    U --> S[60 / 20 / 20 split,<br/>stratified]
    S --> T[Train three models]
    T --> C[Calibrate scores<br/>on validation data]
    C --> H[Choose threshold<br/>by cost]
    H --> R[Report on test data]
```

- **Imbalance:** class weights in logistic regression, a weighted loss in the network. No synthetic samples are created.
- **Metric:** PR-AUC. Accuracy would be 99.8 % for a model that never reports fraud.
- **Calibration:** Platt scaling on validation data, so that the output can be read as a probability.
- **Threshold:** the value with the lowest cost on validation data. The test data is used once, at the end.

## Quick start

```bash
pip install -e ".[dev]"
python -m fraud_nn.train      # downloads about 150 MB on the first run
pytest                        # uses synthetic data, no download
```

## Dataset

*Credit Card Fraud Detection*, Machine Learning Group, Université Libre de Bruxelles, two days of European card payments from September 2013. It is loaded from [OpenML (ID 1597)](https://www.openml.org/d/1597); the original is on [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) under the Database Contents License (DbCL). The data is not stored in this repository.

Reference: A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification", IEEE CIDM 2015.

## Limitations

- The features are anonymised principal components, so the model cannot be explained in business terms.
- Each test part contains only about 95 frauds. That is why the results vary between splits.
- The OpenML version has no time column. The split is random, while a real system would train on the past and predict the future. Real results would probably be lower.
- The data is from 2013 and covers two days. Fraud patterns change.
- Model settings were chosen by hand and not tuned. Careful tuning could change the ranking.

## Project status and history

Reimplementation from December 2026 of an earlier course project. The numbers above come from the new code, not from the original project. An AI coding assistant was used, as the commit trailers show.

## License

[MIT](LICENSE)
