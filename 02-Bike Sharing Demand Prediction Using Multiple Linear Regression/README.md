# Bike-sharing demand prediction

**Mohini Patil** · Multiple linear regression · Recursive feature elimination

How closely can calendar and weather data estimate daily rentals? Average daily demand rose from 3,406 rentals in 2018 to 5,610 in 2019. A ten-feature linear model reduced mean absolute error by **58.3%** compared with always predicting the training mean.

[Executed notebook](bikes.ipynb) · [Python script](train.py) · [Data](data/day.csv) · [Metrics](results/metrics.csv) · [Coefficients](results/coefficients.csv)

![Monthly rental demand and estimates for 220 test days](results/demand.png)

## Results on 220 held-out days

| Model | R² | MAE in rentals | RMSE in rentals |
|---|---:|---:|---:|
| Training mean | −0.002 | 1,534 | 1,902 |
| Multiple linear regression | 0.804 | 640 | 842 |

Each dot represents a test day. Points above the diagonal indicate overestimates. The random split draws from both years, so the score measures performance on unseen days within this period. A future-year forecast would need chronological validation and weather information available in advance.

## Modeling decisions

1. Verify 730 unique dates and confirm that casual plus registered rentals equals the target, cnt. Exclude both components to prevent leakage. Remove the row ID, raw date and redundant apparent temperature.
2. Split into 510 training days and 220 test days with seed 100. Learn dummy categories and min-max scaling on training data.
3. Shortlist 15 predictors using RFE. Reproduce the original case study's manual exclusions based on significance and multicollinearity checks by removing humidity and the November, December, January and July indicators.
4. Fit the remaining ten predictors by ordinary least squares. Keep rentals in original units for error reporting. The coefficients on temperature and wind speed reflect their scaled ranges. They describe associations.

## Run

Install the shared dependencies from the repository root with `python -m pip install -r requirements.txt`. In this project folder run `python train.py` or open `bikes.ipynb` in Jupyter. This edition reproduces the original feature choices without rerunning the manual statistical decisions.
