# Credit Card Fraud Detection: ML dashboard

**Live dashboard:** https://benalayarania.github.io/credit-card-fraud-detection/

An exploratory analysis and a fraud detection model built on 284,807 real card transactions, shown in an interactive dashboard (D3.js, no framework).

![Full dashboard](screenshots/dashboard-full.png)

## Results

| Metric (test set: last 30% of transactions, by time) | Value |
|---|---|
| ROC-AUC | **0.982** |
| Average precision (PR-AUC) | **0.792** (random guessing: 0.0013) |
| At a 0.5 threshold | 88 of 108 frauds caught, 180 alerts, 48.9% precision, 81.5% recall |

Findings from the data:
- Fraud is only **0.17%** of transactions (492 of 284,807), so accuracy is meaningless: a model that never flags anything scores 99.8%. The dashboard therefore reports precision, recall and average precision.
- The fraud *rate* peaks at night, when legitimate volume is low.
- The median fraud (9.25) is smaller than the median legitimate payment (22.00).
- V14, V4, V11, V12 and V10 separate fraud best (Cohen's d above 1.6).

## Method

`build_data.py` (pure Python, no dependencies):
1. Reads `creditcard.csv` and computes the summary tables (per hour, per amount band, feature effect sizes, distribution of the strongest feature).
2. Trains a **class-weighted logistic regression** on V1–V28 and log(Amount), with standardized features and mini-batch gradient descent plus L2 regularization.
3. Uses a **time-based split**: it trains on the first 70% of transactions and tests on the last 30%, so the model is scored on transactions it has never seen, as it would be in production.
4. Writes ROC and precision–recall curves and a threshold table (confusion matrix and fraud amount caught or missed) to `data/*.json`.

`index.html` loads those JSON files and draws every chart with D3.js. The alert-threshold selector updates the confusion matrix, the metrics and the point on the precision–recall curve.

## Reproduce

1. Download the dataset from Kaggle: [mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The CSV is 150 MB, so it isn't in this repo.
2. Run:
   ```bash
   python build_data.py creditcard.csv data
   python -m http.server   # then open http://localhost:8000
   ```

## Next steps

- Gradient-boosted trees (XGBoost or LightGBM) and probability calibration
- Cost-based threshold choice (cost of a missed fraud vs. the cost of reviewing an alert)
- A real-time scoring API

## Data

Dataset by the Machine Learning Group of Université Libre de Bruxelles (ULB): transactions by European cardholders over two days in September 2013. V1–V28 are PCA components; the original features are confidential.

---
Rania Ben Alaya · [Portfolio](https://benalayarania.github.io/Portfolio-Minimal/) · [LinkedIn](https://linkedin.com/in/rania-ben-alaya)
