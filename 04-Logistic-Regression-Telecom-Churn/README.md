# Telecom customer churn prediction with logistic regression

**Mohini Patil** · Python · pandas · scikit-learn · statsmodels

How many customers who leave can a retention team identify, and how many customers would it need to contact? At a churn probability cutoff of 0.30, the model flagged **797 of 2,110 test customers** and identified **423 of the 582 customers who left**.

[View the notebook](./Logistic-Regression-Telecom-Churn.ipynb) · [Data dictionary](./data/Telecom%20Churn%20Data%20Dictionary.csv) · [Related PySpark project](https://github.com/mohini5782/Telecom-Customer-Churn-Prediction-PySpark)

## Two approaches to the same churn problem

Both projects start from the same 7,043 customer IDs. This project examines how a probability cutoff changes the balance between catching churners and flagging customers who stay. The [PySpark decision tree project](https://github.com/mohini5782/Telecom-Customer-Churn-Prediction-PySpark) examines how tree depth affects generalization and how to implement the analysis with Spark.

| Design choice | This project | PySpark project |
| --- | --- | --- |
| Input | Three CSVs joined on customerID | One consolidated table |
| Processing | pandas and NumPy | Spark DataFrames, SQL and RDDs |
| Model | Logistic regression with statsmodels | Decision tree with Spark MLlib |
| Feature analysis | Recursive feature elimination, coefficient tests and variance inflation factors | Tree-based feature importance |
| Model evaluation | 70/30 train-test split, decision threshold analysis | 60/20/20 train-validation-test split, depth selection by validation ROC AUC |
| Main result | 72.68% recall at a 0.30 cutoff | 0.833 test ROC AUC |

Recall measures how many actual churners the model catches at one cutoff. ROC AUC measures how well a model ranks churners above customers who stay across thresholds. The projects use different test samples, so these numbers cannot establish which model performs better. A direct comparison would use the same held-out customers and the same outreach budget.

## Data preparation and modeling

| File | Information |
| --- | --- |
| [Churn data](./data/churn_data.csv) | Tenure, contract, phone service, billing, charges and churn outcome |
| [Customer data](./data/customer_data.csv) | Demographic and household attributes |
| [Internet data](./data/internet_data.csv) | Internet service, security, support, backup and streaming subscriptions |

1. Join the three tables on `customerID` and check the merged data for missing values.
2. Encode service and contract categories, then separate the churn label from the predictors.
3. Split the data using random seed 100. Fit the standard scaler to training values for tenure, monthly charges and total charges.
4. Shortlist 15 features with recursive feature elimination. Review statistical significance and multicollinearity before fitting the final logistic regression.
5. Examine the ROC and precision-recall curves. Classify customers as likely to churn when their predicted probability exceeds 0.30.

## Test results

The following counts come from the saved notebook output.

| Actual outcome | Predicted stay | Predicted churn |
| --- | ---: | ---: |
| Stayed | 1,154 | 374 |
| Churned | 159 | 423 |

| Metric | Result |
| --- | ---: |
| Accuracy | 74.74% |
| Recall | 72.68% |
| Precision | 53.07% |
| Specificity | 75.52% |

**What this means for outreach.** Of the 797 flagged customers, 423 churned and 374 stayed. The flagged group's churn rate was 53.07%, compared with 27.58% across the test set. The model missed 159 churners. A retention team could use these counts to weigh the cost of extra calls against the cost of missed customers. The analysis does not measure how many departures a call would prevent.

## Open and run

The notebook includes saved outputs for review on GitHub. To rerun locally, install pandas, NumPy, Matplotlib, Seaborn, scikit-learn, statsmodels and JupyterLab.

The original notebook reads bare CSV filenames. With the folder layout in this repository, open the notebook from the project folder and update its three input paths in a local copy.

```python
churn_data = pd.read_csv("data/churn_data.csv")
customer_data = pd.read_csv("data/customer_data.csv")
internet_data = pd.read_csv("data/internet_data.csv")
```

For recent versions of scikit-learn, use `RFE(logreg, n_features_to_select=15)`. The original notebook may require additional adjustments for newer library versions.

[Back to Machine Learning Projects](../README.md)
