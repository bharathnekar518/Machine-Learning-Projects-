
# End-to-End Customer Analytics: From Statistical Inference to Predictive Machine Learning

## 📌 Project Overview

This repository contains an end-to-end data pipeline designed to ingest, clean, and analyze customer journey data. The project bridges the gap between traditional statistical inference, modern machine learning pipeline design, and relational database architecture.

Before building predictive models, rigorous **statistical hypothesis testing** was performed to validate assumptions, conduct feature selection, and prove that observed customer behavior patterns were statistically significant rather than random noise.

---

## 📊 Phase 1: Statistical Analysis & Hypothesis Testing

To establish a solid scientific foundation for our data features, four primary types of hypothesis tests were executed during the Exploratory Data Analysis (EDA) phase:

### 1. Z-Test: Baseline Population Comparison

* **Use Case:** Evaluated whether a new UI layout or marketing campaign significantly increased the customer conversion rate compared to the historically established baseline conversion rate of the entire user base.
* **Hypothesis:** * $H_0$: The sample conversion rate equals the historical population conversion rate.
* $H_1$: The sample conversion rate is significantly higher.


* **Python Implementation:** Utilized `scipy.stats.norm` to calculate critical values and compute two-tailed p-values via:
```python
p_value = 2 * (1 - norm.cdf(abs(z_score)))

```



### 2. Student’s T-Test: Two-Group Feature Analysis

* **Use Case:** Implemented an **Independent Two-Sample T-Test (Welch's T-Test)** to analyze whether there is a statistically significant difference in the average platform session time or total spending between two separate segments (e.g., Churned vs. Retained users).
* **Hypothesis:** * $H_0$: The mean spending of Group A equals the mean spending of Group B.
* $H_1$: The mean spendings are significantly different.


* **Python Implementation:** Handled via `scipy.stats.ttest_ind(group_A, group_B, equal_var=False)` to safely account for unequal variances between the customer segments.

### 3. ANOVA (Analysis of Variance): Multi-Segment Evaluation

* **Use Case:** Used **One-Way ANOVA** to compare the average purchase values across multiple customer acquisition channels simultaneously (e.g., Organic Search vs. Paid Ads vs. Social Media referrals) to ensure marketing budget allocation was backed by data.
* **Hypothesis:** * $H_0$: The average purchase value is identical across all acquisition channels.
* $H_1$: At least one acquisition channel has a significantly different average purchase value.


* **Python Implementation:** Handled via `scipy.stats.f_oneway()` followed by post-hoc testing to isolate the top-performing customer tiers.

### 4. Chi-Square ($\chi^2$) Test of Independence: Categorical Feature Selection

* **Use Case:** Applied to categorical variables to determine if customer churn (Yes/No) is dependent on a customer's subscription tier (Basic, Premium, Enterprise). This acted as a vital feature selection filter before training our ML models.
* **Hypothesis:** * $H_0$: Customer churn is independent of the subscription tier.
* $H_1$: There is a significant dependency between churn and subscription tiers.


* **Python Implementation:** Computed using `scipy.stats.chi2_contingency()` on cross-tabulated customer frequency counts.

---

## 🛠️ Phase 2: Technical Workflow & Architecture

```
[ messy raw data ] ──> (Python/Pandas cleaning) ──> [ PostgreSQL Database ]
                                                             │
[ Power BI Dashboard ] <── (Machine Learning Models) <───────┘

```

### 1. Data Ingestion & Preprocessing (Python & Pandas)

* Handled missing values, treated outliers, and enforced uniform data types across messy customer journey records to establish a clean source of truth.

### 2. Data Architecture & Extraction (PostgreSQL & SQL)

* Architected and optimized a relational database schema within **PostgreSQL (PgAdmin)**, establishing primary/foreign keys to maintain strict data integrity.
* Engineered complex SQL queries using window functions and joins to extract key operational metrics and aggregate user touchpoints.

### 3. Predictive Modeling (Machine Learning)

* Developed and evaluated predictive Machine Learning models using **Scikit-Learn** (such as Random Forest Classifiers or Gradient Boosting) to forecast customer behavior and predict risk scores.
* Engineered custom features informed directly by our Phase 1 statistical tests to optimize model performance.

### 4. Insight Visualization (Power BI)

* Designed and deployed an interactive **Power BI** dashboard to visualize key customer performance indicators (KPIs) and predictive model outputs, translating raw data into actionable visual insights for stakeholders.

---

## 💻 Tech Stack Used

* **Languages:** Python (Pandas, NumPy, Scikit-Learn, SciPy), SQL
* **Database Management:** PostgreSQL (PgAdmin)
* **Business Intelligence:** Power BI
* **Environment:** Jupyter Notebook / VS Code
