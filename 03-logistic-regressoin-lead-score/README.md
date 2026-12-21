# Lead Scoring Using Logistic Regression

## Project Overview

This project develops a predictive lead scoring model for X Education, an online education company, to identify prospective customers who are most likely to enroll in its courses.

Using historical customer engagement, demographic, and behavioral data, the model assigns a lead score between 0 and 100 based on the predicted probability of conversion. Higher scores indicate a greater likelihood of conversion, enabling sales teams to prioritize potential customers and allocate resources efficiently.

## Business Problem

X Education generates leads through various marketing channels, including website visits, online advertisements, referrals, and direct inquiries. However, only a limited percentage of these leads convert into paying customers.

The company aims to improve its lead conversion rate by identifying high-potential leads and focusing sales efforts on customers who are more likely to convert.

## Project Objectives

- Identify the key factors influencing lead conversion.
- Perform exploratory data analysis to understand customer behavior.
- Develop a logistic regression model to predict conversion probability.
- Identify statistically significant predictor variables.
- Determine an appropriate probability classification threshold.
- Generate lead scores between 0 and 100.
- Provide business recommendations to improve sales targeting.

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Data analysis and model development |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Feature selection, preprocessing and model evaluation |
| Statsmodels | Statistical modeling and hypothesis testing |
| Jupyter Notebook | Interactive analysis and documentation |

## Repository Structure

```text
03-Logistic-Regression-Lead-Score/
├── README.md
├── Lead_Score.ipynb
├── requirements.txt
└── data/
    ├── Leads.csv
    └── Leads Data Dictionary.xlsx
```

## Dataset Description

The dataset contains information about prospective customers, their interactions with the company's website, marketing channels, occupation, and conversion outcomes.

| Attribute | Details |
|-----------|---------|
| Original records | 9,240 |
| Original attributes | 37 |
| Records after preprocessing | 9,090 |
| Training records | 6,363 |
| Testing records | 2,727 |
| Target variable | Converted |
| Problem type | Binary Classification |
| Algorithm | Logistic Regression |
| Train-test split | 70:30 |

### Dataset Files

- [Leads Dataset](./data/Leads.csv)
- [Data Dictionary](./data/Leads%20Data%20Dictionary.xlsx)
- [Jupyter Notebook](./Lead_Score.ipynb)

### Target Variable

| Value | Description |
|-------|-------------|
| 0 | Lead did not convert |
| 1 | Lead successfully converted |

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Lead Dataset] --> B[Data Understanding]
    B --> C[Data Cleaning]
    C --> D[Exploratory Data Analysis]
    D --> E[Outlier Treatment]
    E --> F[Categorical Encoding]
    F --> G[Train-Test Split]
    G --> H[Feature Scaling]
    H --> I[Recursive Feature Elimination]
    I --> J[Logistic Regression]
    J --> K[P-Value and VIF Analysis]
    K --> L[Model Refinement]
    L --> M[ROC Curve Analysis]
    M --> N[Threshold Selection]
    N --> O[Model Evaluation]
    O --> P[Lead Score Generation]
    P --> Q[Business Recommendations]

    style A fill:#1565C0,color:#fff
    style D fill:#00897B,color:#fff
    style I fill:#7B1FA2,color:#fff
    style J fill:#E65100,color:#fff
    style O fill:#1565C0,color:#fff
    style P fill:#2E7D32,color:#fff
    style Q fill:#00695C,color:#fff
```

## 1. Data Cleaning and Preprocessing

The following preprocessing techniques were applied to improve data quality and prepare the dataset for machine learning.

- Replaced placeholder values such as `Select` with missing values.
- Removed irrelevant identifiers and redundant attributes.
- Removed columns containing more than 40% missing values.
- Handled missing values using appropriate imputation techniques.
- Standardized inconsistent categorical values.
- Converted numerical attributes into appropriate data types.
- Treated extreme values using percentile-based filtering.
- Created dummy variables for categorical features.
- Applied MinMaxScaler to numerical predictors.

## 2. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the distribution of variables and their relationships with lead conversion.

### Univariate Analysis

- Lead Origin
- Lead Source
- Last Activity
- Specialization
- Current Occupation
- Total Visits
- Total Time Spent on Website
- Page Views Per Visit

### Bivariate Analysis

- Lead Source vs Conversion
- Lead Origin vs Conversion
- Occupation vs Conversion
- Website Engagement vs Conversion
- Last Activity vs Conversion
- Specialization vs Conversion

### Visualization Techniques

- Count Plots
- Box Plots
- Distribution Plots
- Correlation Heatmaps
- ROC Curves
- Precision-Recall Curves

## 3. Feature Engineering and Selection

### Categorical Encoding

Categorical variables were transformed into numerical representations using dummy variable encoding.

### Feature Scaling

MinMaxScaler was applied to the following numerical features:

- Total Visits
- Total Time Spent on Website
- Page Views Per Visit

### Recursive Feature Elimination (RFE)

Recursive Feature Elimination was used to shortlist 15 predictors based on their contribution to the logistic regression model.

### Statistical Feature Selection

The model was further refined using:

- P-value analysis to assess statistical significance.
- Variance Inflation Factor (VIF) to identify multicollinearity.
- Iterative elimination of redundant and statistically insignificant predictors.

## 4. Final Selected Features

Nine predictors were retained in the final logistic regression model.

| Feature | Description |
|---------|-------------|
| Total Time Spent on Website | Customer engagement with the website |
| Lead Origin - Lead Add Form | Leads generated through lead submission forms |
| Lead Source - Olark Chat | Leads acquired through online chat |
| Last Activity - SMS Sent | SMS communication activity |
| Last Activity - Email Bounced | Unsuccessful email delivery |
| Current Occupation - Student | Customers identified as students |
| Current Occupation - Unemployed | Customers identified as unemployed |
| Last Notable Activity - Modified | Recent modification to lead information |
| Last Notable Activity - Olark Chat Conversation | Customer interaction through online chat |

## 5. Model Development

Logistic Regression was implemented to estimate the probability of a lead converting into a paying customer.

The model uses the sigmoid function to transform a linear combination of predictor variables into a probability between 0 and 1.

$$
P(Y=1|X)=\frac{1}{1+e^{-(\beta_0+\beta_1X_1+\cdots+\beta_nX_n)}}
$$

### Model Configuration

| Parameter | Value |
|-----------|-------|
| Algorithm | Logistic Regression |
| Statistical Model | Generalized Linear Model |
| Distribution | Binomial |
| Feature Selection | RFE and Statistical Analysis |
| Scaling Technique | MinMaxScaler |
| Training Data | 70% |
| Testing Data | 30% |
| Random State | 100 |
| Classification Threshold | 0.30 |

## 6. Classification Threshold Selection

Different probability thresholds were evaluated to understand the trade-off between sensitivity, specificity, precision, and recall.

A classification threshold of 0.30 was selected to prioritize identifying potential converters and reduce missed conversion opportunities.

| Predicted Probability | Classification |
|-----------------------|----------------|
| Greater than 0.30 | Potential Converter |
| Less than or equal to 0.30 | Lower-Priority Lead |

## 7. Model Evaluation

The final model was evaluated using the unseen test dataset containing 2,727 records.

### Test Performance

| Evaluation Metric | Score |
|-------------------|------:|
| Accuracy | 79.21% |
| Precision | 70.03% |
| Recall / Sensitivity | 81.91% |
| Specificity | 77.47% |

### Confusion Matrix

| Actual / Predicted | Not Converted | Converted |
|--------------------|--------------:|----------:|
| Not Converted | 1,286 | 374 |
| Converted | 193 | 874 |

### Performance Interpretation

- Correctly identified 874 out of 1,067 actual converters.
- Correctly classified 1,286 non-converting leads.
- Achieved 81.91% recall, capturing a majority of actual converters.
- Achieved 70.03% precision among predicted converters.
- Classified 1,248 leads as potential converters.

## 8. Lead Score Generation

A lead score ranging from 0 to 100 was generated by multiplying the predicted conversion probability by 100 and rounding to the nearest integer.

$$
Lead\ Score = round(P(Conversion)\times100)
$$

### Illustrative Lead Scores

| Lead | Predicted Probability | Lead Score |
|------|----------------------:|-----------:|
| Lead A | 0.95 | 95 |
| Lead B | 0.82 | 82 |
| Lead C | 0.67 | 67 |
| Lead D | 0.35 | 35 |
| Lead E | 0.12 | 12 |

Higher-scoring leads can be prioritized for sales outreach, subject to business requirements and available resources.

## 9. Business Insights and Recommendations

### Customer Engagement

- Analyze website engagement to identify customers showing interest in course offerings.
- Improve website content and customer interactions to encourage meaningful engagement.

### Marketing Strategy

- Evaluate lead acquisition channels based on conversion performance.
- Monitor online chat and lead submission form effectiveness.
- Investigate unsuccessful email deliveries to improve communication quality.

### Sales Optimization

- Prioritize follow-up activities using predicted conversion probabilities.
- Adjust classification thresholds based on sales team capacity.
- Develop targeted communication strategies for different customer segments.
- Monitor actual conversion outcomes to evaluate the effectiveness of lead scoring.

## 10. Model Limitations

- The model was developed using historical customer data.
- Customer behavior and marketing effectiveness may change over time.
- Some preprocessing decisions were made before the train-test split.
- Activity-based predictors require validation to ensure they are available at the time of scoring.
- Predicted conversion probabilities do not establish the causal impact of sales outreach.

## 11. Future Enhancements

- Compare Logistic Regression with Random Forest and XGBoost.
- Implement cross-validation and hyperparameter tuning.
- Evaluate probability calibration.
- Develop an interactive lead scoring dashboard using Streamlit or Power BI.
- Deploy the trained model using FastAPI.
- Implement model performance monitoring and data drift detection.

## 12. How to Run the Project

### Step 1 - Clone the Repository

```bash
git clone https://github.com/mohini5782/Machine-Learning-Projects.git
```

### Step 2 - Navigate to the Project Directory

```bash
cd Machine-Learning-Projects/03-Logistic-Regression-Lead-Score
```

### Step 3 - Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 - Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `Lead_Score.ipynb` and execute the cells sequentially.

## 13. Key Skills Demonstrated

- Machine Learning
- Binary Classification
- Logistic Regression
- Predictive Analytics
- Data Cleaning and Preprocessing
- Exploratory Data Analysis
- Feature Engineering
- Recursive Feature Elimination
- Multicollinearity Analysis
- Statistical Hypothesis Testing
- ROC Curve Analysis
- Classification Threshold Optimization
- Model Evaluation
- Customer Analytics
- Business Decision Support

## Contributors

- Mohini Patil

---

[Back to Machine Learning Projects](../README.md)
