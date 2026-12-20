# Housing price prediction

Does adding property details improve on an area-only model? This portfolio version combines the multiple regression and recursive feature elimination (RFE) case studies and adds a simple baseline.

[Executed notebook](housing.ipynb) · [Training code](train.py) · [Dataset](data/Housing.csv) · [Full metrics](results/metrics.csv) · [Feature selection](results/selection.csv)

## Test results

| Model | Features | R² | MAE | RMSE |
|---|---:|---:|---:|---:|
| Area only | 1 | 0.295 | 1,244,368 | 1,663,465 |
| Multiple linear regression | 13 | 0.673 | 835,899 | 1,133,124 |
| Linear regression with RFE | 10 | 0.652 | 873,925 | 1,168,907 |

Using all features reduced mean absolute error by about 33% compared with area alone. Retaining ten features increased the error slightly relative to the full model. Error metrics use the original price units. The CSV does not establish a currency.

![Ten-feature price estimates and residuals](results/diagnostics.png)

Points above the horizontal zero line represent homes whose prices were underestimated.

## Method

The dataset has 545 observations, 12 original predictors and no missing values. The same 381 training homes and 164 test homes were used throughout (seed 100). Scaling and one-hot encoding were fitted on the training rows. Encoding produced 13 predictors. RFE removed one variable at a time until ten remained. This single split estimates performance within this sample.

After installing the [shared dependencies](../requirements.txt), run `python train.py` from this directory to regenerate the results.
