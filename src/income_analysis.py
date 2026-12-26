
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/marketing_campaign.csv")

df = pd.read_csv(DATA_PATH, sep="\t")

print("\n========== INCOME OUTLIER ANALYSIS ==========")

# Calculate quartiles
Q1 = df["Income"].quantile(0.25)
Q3 = df["Income"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower limit:", lower_limit)
print("Upper limit:", upper_limit)

# Identify potential outliers
outliers = df[
    (df["Income"] < lower_limit) |
    (df["Income"] > upper_limit)
]

print("\nPotential income outliers:")
print(outliers[["ID", "Income", "Education", "Marital_Status"]])

print("\nNumber of potential outliers:", len(outliers))

# Highest income records
print("\nTop 15 income records:")
print(
    df.nlargest(15, "Income")[
        ["ID", "Income", "Education", "Marital_Status"]
    ]
)

# Investigate missing income records
print("\n========== MISSING INCOME ANALYSIS ==========")

missing_income = df[df["Income"].isnull()]

print(
    missing_income[
        [
            "ID",
            "Education",
            "Marital_Status",
            "Kidhome",
            "Teenhome",
            "MntWines",
            "MntMeatProducts",
            "Recency"
        ]
    ].to_string(index=False)
)

print("\n========== ANALYSIS COMPLETED ==========")
