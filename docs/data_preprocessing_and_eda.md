# Data Preprocessing and Exploratory Data Analysis

## 1. Dataset Overview

- **Dataset:** Customer Personality Analysis
- **Publisher:** Akash Patel (Imakash3011)
- **Source:** https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis
- **Original filename:** marketing_campaign.csv
- **Licence:** CC0: Public Domain
- **Original records:** 2,240
- **Original features:** 29

> Note: Complete the source URL, download date and licence using the original dataset page. Do not assume or invent licence details.

## 2. Data Inspection

The original dataset was inspected before preprocessing to understand its structure and quality.

The inspection included:

- Dataset dimensions and column names.
- Data types and sample records.
- Descriptive statistics for numerical features.
- Missing-value checks.
- Duplicate-row and duplicate-customer-ID checks.
- Validation of customer identifiers.
- Inspection of the customer enrolment date field, `Dt_Customer`.

## 3. Data Preprocessing

The preprocessing workflow was implemented in `src/preprocessing.py` to make the cleaning process reproducible.

The main steps were:

1. Loaded the original dataset from `data/raw/marketing_campaign.csv` using the tab delimiter.
2. Checked that customer IDs were present and unique.
3. Converted `Income` to a numeric data type.
4. Investigated suspicious income records and flagged income outliers.
5. Handled missing income values using median imputation grouped by `Education` and `Marital_Status`, with a global median fallback where required.
6. Converted `Dt_Customer` into a date field using the documented date format.
7. Checked missing values, duplicate rows and duplicate customer IDs.
8. Saved the cleaned dataset and cleaning summary.

### 3.1 Missing-Value Handling

The original dataset contained 24 missing income values. During preprocessing, one additional suspicious income record (Customer ID: `9432`) was investigated and treated as missing for imputation.

Missing income values were handled using median imputation grouped by `Education` and `Marital_Status`, with a global median fallback where required.

| Validation | Result |
|---|---:|
| Missing income before cleaning | 24 |
| Additional suspicious income records treated as missing | 1 |
| Total records marked for imputation | 25 |
| Missing income after cleaning | 0 |

The `Income_Imputed` flag identifies all 25 records whose income values were imputed. The `Income_Outlier_Flag` separately records identified income outliers for audit purposes.

### 3.2 Duplicate Checks

Duplicate rows and duplicate customer IDs were inspected during preprocessing. No duplicate rows or duplicate customer IDs were found in the original dataset.

| Validation | Result |
|---|---:|
| Duplicate rows | 0 |
| Duplicate customer IDs | 0 |
| Rows retained | 2,240 |

### 3.3 Outlier Investigation

Income values were investigated using an outlier-checking procedure.

- Suspicious income records were investigated.
- Identified income outliers were flagged rather than automatically removed.
- Income imputation was applied where required by the cleaning procedure.
- Valid high-spending customers were not automatically removed solely because their values were high.

An outlier flag indicates an unusual value; it does not by itself prove that the record is incorrect.

## 4. Feature Engineering

Five additional features were created during preprocessing.

| Feature | Description |
|---|---|
| `Income_Outlier_Flag` | Indicates whether an income value was flagged as an outlier. |
| `Income_Imputed` | Indicates whether the income value was imputed. |
| `Total_Spending` | Sum of spending across the six product-category spending columns. |
| `Total_Purchases` | Sum of purchases across the three purchase-channel count columns. |
| `Total_Children` | Sum of `Kidhome` and `Teenhome`. |

These features support customer behaviour analysis and downstream modelling.

## 5. Data Dictionary and Feature Selection Recommendations

A data dictionary was generated for all 34 cleaned features. It includes feature descriptions, data types, missing-value information and the intended use of each feature.

### 5.1 Recommended Clustering Features

The following numerical features are recommended as an initial set for customer clustering, subject to modelling checks:

- `Income`
- `Total_Spending`
- `Recency`
- `NumWebPurchases`
- `NumCatalogPurchases`
- `NumStorePurchases`

These features describe customer income, spending, purchase recency and purchasing-channel activity.

### 5.2 Profile-Only Features

The following types of variables can be retained for describing and interpreting customer clusters, rather than automatically using them as clustering inputs:

- Demographic attributes, such as `Year_Birth` and `Education`.
- Household attributes, such as `Marital_Status`, `Kidhome` and `Teenhome`.
- Campaign-response variables.
- Other customer profile and engagement attributes where their use as clustering inputs has not been justified.

Final feature selection should be confirmed by the machine-learning owner and documented alongside the model.

### 5.3 Identifier

- `ID` is retained to identify customers and join customer-level outputs across project components.
- `ID` must not be used as a numerical clustering feature.

## 6. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed using `notebooks/02_Exploratory_Analysis.ipynb`.

The analysis covers:

### 6.1 Data Quality

- Missing-value checks and comparisons.
- Duplicate checks.
- Data completeness.
- Raw and cleaned dataset validation.

### 6.2 Customer Demographics

- Customer age distribution.
- Education distribution.
- Marital-status distribution.
- Income distribution.
- Income distribution by education.

### 6.3 Spending Behaviour

- Spending by product category.
- Overall customer spending distribution.
- Income versus total spending.
- Education and spending relationships.
- Marital status and spending relationships.
- Age and spending relationships.

### 6.4 Purchasing Behaviour

- Purchases across web, catalogue and store channels.
- Customer purchase-frequency distribution.
- Recency distribution.
- Recency versus purchase-frequency relationship.
- Purchase frequency versus total spending.

### 6.5 Campaign Engagement

- Campaign acceptance and response patterns.
- Customer engagement patterns where supported by the available variables.

### 6.6 Visualisation Standards

EDA figures are saved in `outputs/figures/`. Each figure should include:

- A descriptive title.
- Clearly labelled axes where applicable.
- Readable units or category labels.
- A short interpretation in the notebook explaining the main observation and its relevance.

The income-versus-spending visualisation should be a scatterplot, as specified in the project plan.

## 7. Correlation Analysis

A correlation heatmap was generated to examine relationships among numerical customer attributes.

The analysis helps identify associations between variables such as income, purchase activity and spending.

Correlation describes the strength and direction of a linear association. It does not establish that one variable causes another.

The heatmap is saved as:

`outputs/figures/23_correlation_heatmap.png`

Constant or non-varying columns may not provide meaningful correlation values and should be treated accordingly when interpreting the heatmap.

## 8. Supplementary Customer Analytics: RFM Analysis

A supplementary RFM-based customer analysis was created to support descriptive customer profiling and marketing interpretation.

The analysis uses customer recency, purchase activity and spending to derive RFM scores and descriptive customer groups.

The supplementary outputs include:

- `customer_rfm_segmentation.csv`
- `rfm_segment_summary.csv`
- `customer_rfm_marketing_recommendations.csv`
- `customer_marketing_strategy_summary.csv`
- `customer_analytics_dashboard.png`

This RFM analysis is an additional descriptive analysis. It is separate from the K-Means clustering model being developed and evaluated by the machine-learning workstream. RFM groups must not be presented as K-Means clusters.

## 9. Customer Analytics Dashboard

A supplementary customer analytics dashboard was created to summarise the RFM and marketing analysis.

It contains:

- Customer Segment Distribution.
- Average Spending by Segment.
- RFM Score Distribution.
- Marketing Strategy by Customer Segment.

This dashboard is an analytical summary produced as part of the EDA work. It is not the final integrated Streamlit dashboard assigned to the dashboard and integration workstream.

## 10. Final Validation

The preprocessing workflow was validated using the generated cleaning summary and the cleaned dataset.

| Validation | Result |
|---|---:|
| Original customer records | 2,240 |
| Cleaned customer records retained | 2,240 |
| Original features | 29 |
| Cleaned features | 34 |
| Engineered features added | 5 |
| Rows removed | 0 |
| Unique customer IDs | 2,240 |
| Missing values after cleaning | 0 |
| Duplicate rows after cleaning | 0 |
| Missing income values after cleaning | 0 |

All 2,240 customer records were retained during preprocessing. Five engineered features were added, resulting in a cleaned dataset containing 34 columns. No missing values or duplicate rows remained in the cleaned dataset.

## 11. Data Limitations

- The dataset represents historical customer behaviour and may not reflect future purchasing patterns.
- Income values required investigation and imputation; imputed values are estimates rather than observed values.
- Outlier flags identify unusual observations but do not prove that those observations are erroneous.
- Campaign responses in historical data do not guarantee future campaign success.
- Correlations between customer attributes do not establish causal relationships.
- Demographic attributes should be interpreted carefully and should not be used to make unsupported assumptions about individual customers.
- Clustering outcomes depend on feature selection, scaling, distance calculations and model configuration.

## 12. Handover to the Project Team

The following outputs and information should be shared with the machine-learning, explainability/decision-support and dashboard workstreams.

### 12.1 Files to Handover

- `data/processed/customers_cleaned.csv`
- `outputs/tables/data_dictionary.csv`
- `outputs/tables/cleaning_summary.csv`
- `src/preprocessing.py`

### 12.2 Handover Information

- Cleaned dataset schema and feature definitions.
- Customer identifier (`ID`) for joining customer-level results.
- Recommended initial clustering features.
- Profile-only features.
- Missing-value and imputation decisions.
- Outlier investigation and flagging decisions.
- Notes about engineered features and their definitions.

### 12.3 Integration Notes

- Keep `ID` available in customer-level outputs so results can be joined back to customer records.
- Exclude `ID` from clustering inputs.
- Apply any required scaling or encoding in the modelling workflow and document those transformations.
- Confirm the final feature list with the machine-learning owner before training.
- Share the final cluster assignments and agreed output schema with the explainability and dashboard workstreams.

## 13. Output Files and Project Structure

Key files produced for the Data Engineering and EDA contribution:

```text
data/
├── raw/
│   └── marketing_campaign.csv
└── processed/
    ├── customers_cleaned.csv
    ├── cleaning_summary.csv
    └── data_dictionary.csv

docs/
└── data_preprocessing_and_eda.md

notebooks/
├── 01_Data_Preprocessing.ipynb
└── 02_Exploratory_Analysis.ipynb

outputs/
├── figures/
│   ├── 01_missing_values_comparison.png
│   ├── ...
│   └── 23_correlation_heatmap.png
└── tables/
    ├── cleaning_summary.csv
    └── data_dictionary.csv

src/
├── create_data_dictionary.py
└── preprocessing.py
```

The RFM supplementary CSV outputs and dashboard image are also saved in the project folders.

## 14. Reproducibility

The main preprocessing workflow is implemented in:

`src/preprocessing.py`

Run it from the project root using the project's Python environment:

```bash
python src/preprocessing.py
```

The script reads the raw dataset and regenerates the cleaned customer dataset and cleaning summary in their documented output locations.

The data dictionary can be regenerated using:

```bash
python src/create_data_dictionary.py
```

The notebooks document the preprocessing and EDA workflow and should be kept executed with their relevant outputs and interpretations.

---

**Contribution:** Avila — Data Engineering and Exploratory Data Analysis  
**Project:** XAI-MarketingDSS — Explainable AI-Based Decision Support System for Marketing and Customer Segmentation