# Online retail customer segmentation

**Project 05 · Unsupervised learning · K-Means and hierarchical clustering**

Which customers purchased recently, which generated the most activity, and which accounted for the highest transaction value? This project groups retail customers using three measures of purchase behavior.

[View the original notebook](./Clustering+Python+Lab.ipynb) · [Retail data](./data/Online_Retail.zip) · [K-Means exercise](./data/Clustering_activity_K_Means.xlsx) · [Worked solution](./data/Clustering_activity_K_Means+Solution.xlsx)

## From transactions to customer profiles

| Stage | Count |
| --- | ---: |
| Original transaction lines | 541,909 |
| Rows with complete values | 406,829 |
| Distinct identified customers | 4,372 |
| Customer profiles after outlier filtering | 4,293 |

- **Recency** measures days since the customer's last recorded activity relative to the latest invoice in the dataset.
- **Frequency** counts invoice lines per customer. A single order with multiple products can count more than once.
- **Monetary value** sums quantity multiplied by unit price for each customer.

## Comparing clustering methods

The notebook standardizes all three measures and evaluates K-Means with two through eight clusters using within-cluster sums of squares and silhouette scores. It also compares single and complete linkage with dendrograms, then cuts the complete-linkage tree into three groups.

| K-Means clusters | Saved silhouette score |
| --- | ---: |
| 2 | 0.542 |
| 3 | 0.508 |
| 4 | 0.481 |

The notebook uses three clusters for profiling. Two clusters had the highest silhouette score in the saved run. The three-group solution offers an additional segment to inspect at the cost of some separation. The original notebook does not fix a K-Means seed, so results can vary.

## Run locally

From this project directory, run the following commands. The middle command extracts the original CSV under the name expected by the notebook.

```bash
python -m pip install -r requirements.txt
python -m zipfile -e data/Online_Retail.zip .
python -m jupyter lab "Clustering+Python+Lab.ipynb"
```

The Excel workbooks are standalone learning materials. The notebook reads only the retail CSV. The counts and scores above describe the supplied data and saved notebook outputs.

[Back to Machine Learning Projects](../README.md)
