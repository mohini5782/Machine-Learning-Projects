# Machine Learning Projects

**Mohini Patil** · Python · pandas · scikit-learn · Matplotlib

## [01 · Housing price prediction](01-Housing-Price-Prediction/)

How much does a model gain from property details beyond floor area? On the same 164 held-out homes, multiple linear regression reduced mean absolute error by **33%** compared with an area-only baseline. Recursive feature elimination (RFE) reduced the number of predictors to ten with a small loss in predictive performance.

| Model | Features | Test R² | Mean absolute error |
|---|---:|---:|---:|
| Area only | 1 | 0.295 | 1,244,368 |
| Multiple linear regression | 13 | 0.673 | 835,899 |
| Regression with RFE | 10 | 0.652 | 873,925 |

[View the executed notebook](01-Housing-Price-Prediction/housing.ipynb) · [Explore the code](01-Housing-Price-Prediction/train.py) · [Compare results](01-Housing-Price-Prediction/results/metrics.csv)

![Predicted prices and residuals for the ten-feature housing model](01-Housing-Price-Prediction/results/diagnostics.png)

## Run locally

From the repository root with Python 3.12, run

```bash
python -m pip install -r requirements.txt
cd 01-Housing-Price-Prediction
python train.py
```

To explore the notebook interactively, run `python -m jupyter lab housing.ipynb` from the project folder.
