from pathlib import Path
import numpy as np
import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" HISTORICAL FEATURE VALIDATION")
print("===================================\n")

file_path = Path(
    "data/processed/sales_features_v1/part_0001.parquet"
)

if not file_path.exists():
    raise FileNotFoundError(file_path)

df = pd.read_parquet(file_path)

df = df.sort_values(["id", "date"]).reset_index(drop=True)

required_features = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
]

print("1. DATA INFORMATION")
print(f"Records: {len(df):,}")
print(f"Product-store combinations: {df['id'].nunique():,}")

print("\n2. FEATURE AVAILABILITY")

for feature in required_features:
    print(
        f"{feature}: "
        f"{'PRESENT' if feature in df.columns else 'MISSING'}"
    )

missing_features = [
    feature
    for feature in required_features
    if feature not in df.columns
]

if missing_features:
    raise ValueError(f"Missing features: {missing_features}")

# Recalculate expected historical features independently.
grouped = df.groupby("id", sort=False)["units_sold"]

expected = {
    "lag_1": grouped.shift(1),
    "lag_7": grouped.shift(7),
    "lag_14": grouped.shift(14),
    "lag_28": grouped.shift(28),
    "rolling_mean_7": grouped.transform(
        lambda s: s.shift(1).rolling(7, min_periods=7).mean()
    ),
    "rolling_mean_28": grouped.transform(
        lambda s: s.shift(1).rolling(28, min_periods=28).mean()
    ),
}

print("\n3. FEATURE VALUE VALIDATION")

all_passed = True

for feature in required_features:
    actual = df[feature].to_numpy(dtype=float)
    expected_values = expected[feature].to_numpy(dtype=float)

    passed = np.allclose(
        actual,
        expected_values,
        rtol=1e-5,
        atol=1e-5,
        equal_nan=True,
    )

    print(f"{feature}: {'PASS' if passed else 'FAIL'}")

    if not passed:
        all_passed = False

print("\n4. EXPECTED INITIAL MISSING VALUES")

for feature in required_features:
    print(f"{feature}: {df[feature].isna().sum():,}")

print("\n5. SAMPLE FEATURE RECORDS")

sample_id = df["id"].iloc[0]

sample = df[df["id"] == sample_id][
    [
        "date",
        "units_sold",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28",
    ]
]

print(sample.iloc[25:35].to_string(index=False))

print("\n===================================")

if all_passed:
    print("ALL FEATURE VALUE CHECKS PASSED")
else:
    print("FEATURE VALIDATION FAILED")

print("===================================")