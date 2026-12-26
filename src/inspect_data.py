
import pandas as pd
from pathlib import Path

# Dataset location
DATA_PATH = Path("data/raw/marketing_campaign.csv")

# Check whether file exists
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

# Read dataset and infer delimiter
df = pd.read_csv(DATA_PATH, sep=None, engine="python")

print("\n========== DATASET OVERVIEW ==========")

# Shape
print("\nDataset Shape:")
print(df.shape)

# Columns
print("\nColumn Names:")
print(df.columns.tolist())

# Data types
print("\nData Types:")
print(df.dtypes)

# First five records
print("\nFirst Five Records:")
print(df.head())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Unique customer IDs
if "ID" in df.columns:
    print("\nUnique Customer IDs:")
    print(df["ID"].nunique())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe(include="all").T)


# ==========================================
# DETAILED DATA QUALITY INVESTIGATION
# ==========================================

print("\n========== MISSING VALUE ANALYSIS ==========")

missing = df.isnull().sum()

missing_report = pd.DataFrame({
    "Missing_Count": missing,
    "Missing_Percentage": (missing / len(df)) * 100
})

print(missing_report[missing_report["Missing_Count"] > 0])


print("\n========== CUSTOMER ID VALIDATION ==========")

print("Total IDs:", len(df["ID"]))
print("Unique IDs:", df["ID"].nunique())
print("Duplicate IDs:", df["ID"].duplicated().sum())
print("Minimum ID:", df["ID"].min())
print("Maximum ID:", df["ID"].max())


print("\n========== DATE ANALYSIS ==========")

dates = pd.to_datetime(
    df["Dt_Customer"],
    format="%d-%m-%Y",
    errors="coerce"
)

print("Invalid dates:", dates.isna().sum())
print("Earliest customer date:", dates.min())
print("Latest customer date:", dates.max())


print("\n========== DATA TYPE CLASSIFICATION ==========")

print(df.dtypes.value_counts())

print("\n========== INCOME ANALYSIS ==========")

print(df["Income"].describe())

print("Missing income records:")
print(df[df["Income"].isnull()][["ID", "Income"]].head(10))


print("\n========== INSPECTION COMPLETED ==========")
