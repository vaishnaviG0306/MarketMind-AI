
from pathlib import Path

import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" RANDOM FOREST SAMPLE INSPECTION")
print("===================================\n")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FILE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_training_v1"
    / "random_forest_train_sample.parquet"
)

df = pd.read_parquet(FILE_PATH)

print("1. DATASET INFORMATION")
print("Total records:", f"{len(df):,}")
print("Total columns:", len(df.columns))
print("Memory usage:", round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2), "MB")

print("\n2. PRODUCT-STORE COVERAGE")

unique_series = df["id"].nunique()

print("Unique product-store combinations:", f"{unique_series:,}")
print("Expected combinations: 30,490")

records_per_series = df.groupby("id").size()

print("\nRecords per product-store combination:")
print(records_per_series.describe())

print("Minimum records:", records_per_series.min())
print("Maximum records:", records_per_series.max())

print("\n3. TARGET VARIABLE CHECK")

print("Target: units_sold")
print(df["units_sold"].describe())

print("Missing target values:", df["units_sold"].isna().sum())
print("Negative sales records:", (df["units_sold"] < 0).sum())

print("\n4. FEATURE MISSING VALUE CHECK")

missing_values = df.isna().sum()

print(missing_values[missing_values > 0])

if missing_values.sum() == 0:
    print("No missing values found.")

print("\n5. CATEGORICAL FEATURE CHECK")

categorical_columns = [
    "item_id",
    "store_id",
    "cat_id",
    "dept_id",
    "state_id",
]

for column in categorical_columns:
    print(
        f"{column}: "
        f"{df[column].nunique()} unique encoded values"
    )

print("\n6. FEATURE PREVIEW")

print(df.head(10).to_string(index=False))

print("\n7. VALIDATION SUMMARY")

checks = {
    "Expected record count": len(df) == 304900,
    "Expected product-store combinations": unique_series == 30490,
    "Exactly 10 records per combination": (
        records_per_series.eq(10).all()
    ),
    "No missing target values": df["units_sold"].isna().sum() == 0,
    "No negative sales": (df["units_sold"] < 0).sum() == 0,
    "No missing feature values": missing_values.sum() == 0,
}

for check, passed in checks.items():
    print(f"{check}: {'PASS' if passed else 'FAIL'}")

print("\nInspection completed.")
