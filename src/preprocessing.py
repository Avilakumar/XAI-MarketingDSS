
import pandas as pd
from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "marketing_campaign.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "tables"


# ==========================================
# 2. LOAD RAW DATA
# ==========================================

def load_data():
    """Load the original tab-separated customer dataset."""

    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH, sep="\t")

    print("Raw dataset loaded successfully.")
    print("Original shape:", df.shape)

    return df


# ==========================================
# 3. DATA CLEANING
# ==========================================

def clean_data(df):

    df = df.copy()

    original_rows = len(df)
    original_columns = len(df.columns)

    original_missing_income = df["Income"].isna().sum()

    # Validate customer identifiers
    if df["ID"].isna().any():
        raise ValueError("Missing customer IDs detected.")

    if df["ID"].duplicated().any():
        raise ValueError("Duplicate customer IDs detected.")

    # Convert income to numeric
    df["Income"] = pd.to_numeric(
        df["Income"], errors="coerce"
    )

    # Identify potential IQR outliers
    q1 = df["Income"].quantile(0.25)
    q3 = df["Income"].quantile(0.75)
    iqr = q3 - q1

    upper_limit = q3 + (1.5 * iqr)

    df["Income_Outlier_Flag"] = (
        df["Income"] > upper_limit
    )

    # Flag the specifically investigated suspicious record
    suspicious_income = df["ID"].eq(9432)

    # Treat suspicious income as missing, not the whole customer
    df.loc[suspicious_income, "Income"] = float("nan")

    # Record which customers need income imputation
    df["Income_Imputed"] = df["Income"].isna()

    # Group median imputation
    group_medians = df.groupby(
        ["Education", "Marital_Status"],
        observed=True
    )["Income"].transform("median")

    df["Income"] = df["Income"].fillna(group_medians)

    # Global median fallback
    overall_median = df["Income"].median()

    df["Income"] = df["Income"].fillna(overall_median)

    # Validate income
    if df["Income"].isna().any():
        raise ValueError("Income still contains missing values.")

    # Convert customer date
    df["Dt_Customer"] = pd.to_datetime(
        df["Dt_Customer"],
        format="%d-%m-%Y",
        errors="coerce"
    )

    if df["Dt_Customer"].isna().any():
        raise ValueError("Invalid customer dates detected.")

    print("\nData cleaning completed.")

    # Cleaning summary
    summary = pd.DataFrame({
        "Metric": [
            "Original rows",
            "Original columns",
            "Missing income before cleaning",
            "Suspicious income records investigated",
            "Potential IQR income outliers",
            "Income values imputed",
            "Duplicate rows",
            "Duplicate customer IDs",
            "Rows retained",
            "Missing income after cleaning"
        ],
        "Value": [
            original_rows,
            original_columns,
            original_missing_income,
            int(suspicious_income.sum()),
            int(df["Income_Outlier_Flag"].sum()),
            int(df["Income_Imputed"].sum()),
            int(df.duplicated().sum()),
            int(df["ID"].duplicated().sum()),
            len(df),
            int(df["Income"].isna().sum())
        ]
    })

    return df, summary


# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================

def create_features(df):

    df = df.copy()

    # Total product spending
    spending_columns = [
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds"
    ]

    df["Total_Spending"] = df[spending_columns].sum(axis=1)

    # Total purchases across shopping channels
    purchase_columns = [
        "NumWebPurchases",
        "NumCatalogPurchases",
        "NumStorePurchases"
    ]

    df["Total_Purchases"] = df[purchase_columns].sum(axis=1)

    # Total household children
    df["Total_Children"] = (
        df["Kidhome"] + df["Teenhome"]
    )

    return df


# ==========================================
# 5. SAVE PROCESSED DATA
# ==========================================

def save_outputs(df, summary):

    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.mkdir(parents=True, exist_ok=True)

    cleaned_file = PROCESSED_PATH / "customers_cleaned.csv"

    summary_file = SUMMARY_PATH / "cleaning_summary.csv"

    df.to_csv(cleaned_file, index=False)

    summary.to_csv(summary_file, index=False)

    print("\nFiles saved successfully:")
    print(cleaned_file)
    print(summary_file)


# ==========================================
# 6. MAIN EXECUTION
# ==========================================

def main():

    df = load_data()

    df, summary = clean_data(df)

    df = create_features(df)

    save_outputs(df, summary)

    print("\n========== FINAL VALIDATION ==========")

    print("Final shape:", df.shape)
    print("Unique customer IDs:", df["ID"].nunique())
    print("Missing income:", df["Income"].isna().sum())
    print("Total spending created:", "Total_Spending" in df.columns)
    print("Total purchases created:", "Total_Purchases" in df.columns)
    print("Total children created:", "Total_Children" in df.columns)

    print("\n========== PREPROCESSING COMPLETED ==========")


if __name__ == "__main__":
    main()
