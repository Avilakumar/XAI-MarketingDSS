
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/customers_cleaned.csv"
OUTPUT_PATH = ROOT / "outputs/tables/data_dictionary.csv"

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Dt_Customer"]
)



definitions = {
    "ID": ("Customer identification number", "Identifier only"),
    "Year_Birth": ("Customer birth year", "Profile only"),
    "Education": ("Customer education level", "Profile only"),
    "Marital_Status": ("Customer marital status", "Profile only"),
    "Income": ("Customer annual household income", "Clustering"),
    "Kidhome": ("Number of young children in household", "Profile only"),
    "Teenhome": ("Number of teenagers in household", "Profile only"),
    "Dt_Customer": ("Date customer enrolled", "Profile only"),
    "Recency": ("Days since last purchase", "Clustering"),
    "MntWines": ("Amount spent on wine products", "Profile only"),
    "MntFruits": ("Amount spent on fruit products", "Profile only"),
    "MntMeatProducts": ("Amount spent on meat products", "Profile only"),
    "MntFishProducts": ("Amount spent on fish products", "Profile only"),
    "MntSweetProducts": ("Amount spent on sweet products", "Profile only"),
    "MntGoldProds": ("Amount spent on gold products", "Profile only"),
    "NumDealsPurchases": ("Purchases made using discounts", "Profile only"),
    "NumWebPurchases": ("Purchases through website", "Clustering"),
    "NumCatalogPurchases": ("Purchases through catalogue", "Clustering"),
    "NumStorePurchases": ("Purchases through physical stores", "Clustering"),
    "NumWebVisitsMonth": ("Website visits during last month", "Profile only"),
    "AcceptedCmp3": ("Accepted campaign 3", "Profile only"),
    "AcceptedCmp4": ("Accepted campaign 4", "Profile only"),
    "AcceptedCmp5": ("Accepted campaign 5", "Profile only"),
    "AcceptedCmp1": ("Accepted campaign 1", "Profile only"),
    "AcceptedCmp2": ("Accepted campaign 2", "Profile only"),
    "Complain": ("Customer complaint indicator", "Profile only"),
    "Z_CostContact": ("Contact cost constant", "Profile only"),
    "Z_Revenue": ("Revenue constant", "Profile only"),
    "Response": ("Accepted the latest campaign", "Profile only"),
    "Income_Outlier_Flag": ("Potential income outlier indicator", "Audit only"),
    "Income_Imputed": ("Income was missing or flagged and imputed", "Audit only"),
    "Total_Spending": ("Combined spending across six product categories", "Clustering"),
    "Total_Purchases": ("Combined purchases across three channels", "Profile only"),
    "Total_Children": ("Combined number of children and teenagers", "Profile only")
}

# Validate feature definitions
missing_definitions = set(df.columns) - set(definitions.keys())

if missing_definitions:
    raise ValueError(
        f"Missing feature definitions: {missing_definitions}"
    )

rows = []

for column in df.columns:
    description, purpose = definitions[column]

    rows.append({
        "Feature": column,
        "Data_Type": str(df[column].dtype),
        "Description": description,
        "Missing_Values": int(df[column].isna().sum()),
        "Purpose": purpose
    })

dictionary = pd.DataFrame(rows)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
dictionary.to_csv(OUTPUT_PATH, index=False)

print("Data dictionary generated successfully!")
print("Total features:", len(dictionary))
print("\nFeature purpose:")
print(dictionary["Purpose"].value_counts())
print("\nSaved to:", OUTPUT_PATH)
