"""
Cleans the real loan approval dataset (data/loan_data_raw.csv) into
data/loan_data.csv, ready for training.

Source: "Loan Approval Prediction Dataset" (Kaggle), provided by the user.
Real applicant data — no synthetic generation involved.

Cleaning steps:
  - Strip whitespace from column names and string values (raw file has
    leading spaces like " Graduate", " Approved")
  - Clip the one implausible negative asset value to 0
  - No missing values or duplicates in the source data, so no rows are
    dropped
"""

import os

import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(_THIS_DIR, "loan_data_raw.csv")
OUT_PATH = os.path.join(_THIS_DIR, "loan_data.csv")

df = pd.read_csv(RAW_PATH)
df.columns = df.columns.str.strip()

# strip whitespace from string columns
for col in ["education", "self_employed", "loan_status"]:
    df[col] = df[col].str.strip()

# drop the identifier column, not a real feature
df = df.drop(columns=["loan_id"])

# clip the one implausible negative asset value
df["residential_assets_value"] = df["residential_assets_value"].clip(lower=0)

print(f"Shape: {df.shape}")
print(df.head())
print(df["loan_status"].value_counts())

df.to_csv(OUT_PATH, index=False)
print(f"Saved cleaned dataset to {OUT_PATH}")
