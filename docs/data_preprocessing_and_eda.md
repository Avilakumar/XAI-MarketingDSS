
# Data Preprocessing and Exploratory Data Analysis

## 1. Dataset Overview
- Dataset: Marketing Campaign Dataset
- Total Customers: 2,240
- Original Features: 29
- Cleaned Features: 34

## 2. Data Preprocessing
- Loaded the original dataset.
- Validated customer IDs.
- Converted Income into numeric format.
- Investigated suspicious income records.
- Applied group median imputation.
- Converted customer enrollment dates.
- Checked missing values and duplicates.

## 3. Feature Engineering
Created five additional features:
- Income_Outlier_Flag
- Income_Imputed
- Total_Spending
- Total_Purchases
- Total_Children

## 4. Data Dictionary
Generated a data dictionary containing
all 34 features, descriptions, data types,
missing values and feature purposes.

## 5. Exploratory Data Analysis
Performed analysis on:
- Customer demographics
- Income distribution
- Product category spending
- Purchasing channels
- Campaign acceptance
- Customer spending behaviour
- Customer purchase frequency

## 6. Correlation Analysis
Generated a customer behaviour correlation
heatmap to identify relationships between
numerical features.

## 7. Customer Analytics Dashboard
Created a dashboard containing:
- Customer Segment Distribution
- Average Spending by Segment
- RFM Score Distribution
- Marketing Strategy by Customer Segment

## 8. Final Validation
- 2,240 customer records retained.
- 34 final features.
- 2,240 unique customer IDs.
- Zero missing income values.
- Engineered features successfully generated.

## 9. Output Files
- data/processed/customers_cleaned.csv
- outputs/tables/cleaning_summary.csv
- outputs/tables/data_dictionary.csv
- outputs/figures/
- notebooks/02_Exploratory_Analysis.ipynb
