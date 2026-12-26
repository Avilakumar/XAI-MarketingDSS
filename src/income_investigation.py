
import pandas as pd

df = pd.read_csv(
    "data/raw/marketing_campaign.csv",
    sep="\t"
)

print("\n========== CUSTOMER 9432 ==========")

customer = df[df["ID"] == 9432]

print(customer.T.to_string())

print("\n========== OTHER HIGH-INCOME CUSTOMERS ==========")

high_income = df[df["Income"] > 118350.5]

print(
    high_income[
        ["ID", "Income", "Education", "Marital_Status",
         "MntWines", "MntMeatProducts", "NumWebPurchases",
         "NumStorePurchases"]
    ].sort_values("Income", ascending=False).to_string(index=False)
)

print("\n========== INCOME MEDIAN ==========")

print("Overall median:", df["Income"].median())

print("\n========== GROUP MEDIANS ==========")

print(
    df.groupby(
        ["Education", "Marital_Status"],
        observed=True
    )["Income"].median().round(2)
)

print("\n========== INVESTIGATION COMPLETED ==========")
