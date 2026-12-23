
from pathlib import Path

import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" RANDOM FOREST TRAINING DATA PREPARATION")
print("===================================\n")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "sales_features_v1"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "ml_training_v1"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "random_forest_train_sample.parquet"

TRAIN_END_DAY = 1885
SAMPLES_PER_SERIES = 10
RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "id",
    "item_id",
    "store_id",
    "cat_id",
    "dept_id",
    "state_id",
    "units_sold",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "sell_price",
    "wday",
    "month",
    "year",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]

partition_files = sorted(INPUT_DIR.glob("part_*.parquet"))

if not partition_files:
    raise FileNotFoundError(f"No partitions found in {INPUT_DIR}")

sampled_parts = []
total_series = 0

print("Partitions found:", len(partition_files))
print("Training period: d_1 to d_1885")
print("Samples per product-store series:", SAMPLES_PER_SERIES)

for index, file_path in enumerate(partition_files, start=1):

    df = pd.read_parquet(file_path)

    # Keep only the training period
    day_number = df["d"].str.extract(r"(\d+)")[0].astype(int)
    df = df.loc[day_number <= TRAIN_END_DAY].copy()

    # Remove unavailable historical features
    df = df.dropna(
        subset=[
            "lag_1",
            "lag_7",
            "lag_14",
            "lag_28",
            "rolling_mean_7",
            "rolling_mean_28",
        ]
    )

    # Select model columns
    df = df[FEATURE_COLUMNS]

    # Ensure each product-store series contributes 10 records
    series_counts = df.groupby("id").size()

    if (series_counts < SAMPLES_PER_SERIES).any():
        raise ValueError(
            f"Not enough eligible records in {file_path.name}"
        )

    sampled = (
        df.groupby("id", group_keys=False)
        .sample(
            n=SAMPLES_PER_SERIES,
            random_state=RANDOM_STATE
        )
    )

    sampled_parts.append(sampled)
    total_series += sampled["id"].nunique()

    print(
        f"Processed {index}/{len(partition_files)}: "
        f"{file_path.name} | "
        f"Rows sampled: {len(sampled):,}"
    )

# Combine all partition samples
training_sample = pd.concat(
    sampled_parts,
    ignore_index=True
)

# Encode categorical identifiers as numeric codes
categorical_columns = [
    "item_id",
    "store_id",
    "cat_id",
    "dept_id",
    "state_id",
]

for column in categorical_columns:
    training_sample[column] = (
        training_sample[column].astype("category").cat.codes
    )

# Add a missing-price indicator
training_sample["price_missing"] = (
    training_sample["sell_price"].isna().astype("int8")
)

# Fill missing prices with a marker
training_sample["sell_price"] = (
    training_sample["sell_price"].fillna(-1)
)

# Save the training sample
training_sample.to_parquet(
    OUTPUT_FILE,
    index=False,
    compression="snappy"
)

print("\n========== PREPARATION SUMMARY ==========")
print("Partitions processed:", len(partition_files))
print("Product-store combinations:", total_series)
print("Training records:", f"{len(training_sample):,}")
print("Expected records:", f"{30_490 * SAMPLES_PER_SERIES:,}")
print("Validation records included: No")
print("Missing-price indicator: Added")
print("Output:", OUTPUT_FILE)

print("\nSample preview:")
print(training_sample.head())

print("\nTraining sample preparation completed.")
