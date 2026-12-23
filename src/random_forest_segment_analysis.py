
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" RANDOM FOREST SEGMENT PERFORMANCE ANALYSIS")
print("===================================\n")

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"

MODEL_FILE = (
    ROOT / "models" / "random_forest"
    / "random_forest_model.joblib"
)

OUTPUT_DIR = ROOT / "reports" / "generated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_OUTPUT = OUTPUT_DIR / "random_forest_category_performance.csv"
STORE_OUTPUT = OUTPUT_DIR / "random_forest_store_performance.csv"

TRAIN_END = 1885

CATEGORICAL_COLUMNS = [
    "item_id",
    "store_id",
    "cat_id",
    "dept_id",
    "state_id",
]

FEATURE_COLUMNS = [
    "item_id",
    "store_id",
    "cat_id",
    "dept_id",
    "state_id",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "sell_price",
    "price_missing",
    "wday",
    "month",
    "year",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]

print("1. LOADING TRAINED MODEL")

model = joblib.load(MODEL_FILE)

print("Random Forest model loaded successfully.")

partition_files = sorted(FEATURE_DIR.glob("part_*.parquet"))

if not partition_files:
    raise FileNotFoundError("No feature partitions found.")

# --------------------------------------------------
# 2. Build the same category mappings used in training
# --------------------------------------------------

print("\n2. BUILDING CATEGORY MAPPINGS")

category_values = {
    column: set()
    for column in CATEGORICAL_COLUMNS
}

for index, file_path in enumerate(partition_files, start=1):

    part = pd.read_parquet(
        file_path,
        columns=CATEGORICAL_COLUMNS
    )

    for column in CATEGORICAL_COLUMNS:
        category_values[column].update(
            part[column].dropna().unique()
        )

    if index % 30 == 0:
        print(f"Scanned {index}/{len(partition_files)} partitions")

category_maps = {
    column: {
        value: code
        for code, value in enumerate(sorted(values))
    }
    for column, values in category_values.items()
}

print("Category mappings prepared.")

# --------------------------------------------------
# 3. Prepare metric accumulators
# --------------------------------------------------

category_stats = {}
store_stats = {}

def update_stats(stats, key, actual, predicted):

    if key not in stats:
        stats[key] = {
            "records": 0,
            "actual_sales": 0.0,
            "forecast_sales": 0.0,
            "absolute_error": 0.0,
            "squared_error": 0.0,
        }

    errors = actual - predicted

    stats[key]["records"] += len(actual)
    stats[key]["actual_sales"] += actual.sum()
    stats[key]["forecast_sales"] += predicted.sum()
    stats[key]["absolute_error"] += np.abs(errors).sum()
    stats[key]["squared_error"] += np.square(errors).sum()


# --------------------------------------------------
# 4. Evaluate every validation partition
# --------------------------------------------------

print("\n3. ANALYZING CATEGORY AND STORE PERFORMANCE")

for index, file_path in enumerate(partition_files, start=1):

    df = pd.read_parquet(file_path)

    day_number = df["d"].str.extract(r"(\d+)")[0].astype(int)

    validation = df.loc[day_number > TRAIN_END].copy()

    if validation.empty:
        continue

    # Encode identifiers using the original training mappings
    for column in CATEGORICAL_COLUMNS:
        validation[column] = validation[column].map(
            category_maps[column]
        )

        if validation[column].isna().any():
            raise ValueError(f"Unknown category in {column}")

    # Handle missing prices
    validation["price_missing"] = (
        validation["sell_price"].isna().astype("int8")
    )

    validation["sell_price"] = (
        validation["sell_price"].fillna(-1)
    )

    X = validation[FEATURE_COLUMNS].astype("float32")

    actual = validation["units_sold"].to_numpy(
        dtype=np.float64
    )

    predicted = np.maximum(model.predict(X), 0)

    # Aggregate category metrics
    for category, group_index in validation.groupby(
        "cat_id"
    ).indices.items():

        positions = np.asarray(group_index)

        update_stats(
            category_stats,
            category,
            actual[positions],
            predicted[positions],
        )

    # Aggregate store metrics
    for store, group_index in validation.groupby(
        "store_id"
    ).indices.items():

        positions = np.asarray(group_index)

        update_stats(
            store_stats,
            store,
            actual[positions],
            predicted[positions],
        )

    if index % 20 == 0:
        print(f"Processed {index}/{len(partition_files)} partitions")


# --------------------------------------------------
# 5. Convert accumulated statistics into reports
# --------------------------------------------------

def create_report(stats, segment_name):

    rows = []

    for segment, values in stats.items():

        records = values["records"]
        actual_sales = values["actual_sales"]

        mae = values["absolute_error"] / records

        rmse = np.sqrt(
            values["squared_error"] / records
        )

        wape = (
            values["absolute_error"] / actual_sales * 100
            if actual_sales > 0 else np.nan
        )

        rows.append({
            segment_name: segment,
            "records": records,
            "mae": mae,
            "rmse": rmse,
            "wape_percent": wape,
            "actual_sales": actual_sales,
            "forecast_sales": values["forecast_sales"],
        })

    return pd.DataFrame(rows).sort_values(
        "wape_percent"
    )


category_report = create_report(
    category_stats,
    "category"
)

store_report = create_report(
    store_stats,
    "store"
)

# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

print("\n========== CATEGORY PERFORMANCE ==========")
print(category_report.to_string(index=False))

print("\n========== STORE PERFORMANCE ==========")
print(store_report.to_string(index=False))

# --------------------------------------------------
# 7. Save reports
# --------------------------------------------------

category_report.to_csv(CATEGORY_OUTPUT, index=False)
store_report.to_csv(STORE_OUTPUT, index=False)

print("\n========== ANALYSIS SUMMARY ==========")

print("Categories analyzed:", len(category_report))
print("Stores analyzed:", len(store_report))

print(
    "Best category:",
    category_report.iloc[0]["category"]
)

print(
    "Most challenging category:",
    category_report.iloc[-1]["category"]
)

print(
    "Best store:",
    store_report.iloc[0]["store"]
)

print(
    "Most challenging store:",
    store_report.iloc[-1]["store"]
)

print("\nSaved category report:", CATEGORY_OUTPUT)
print("Saved store report:", STORE_OUTPUT)

print("\nRandom Forest segment analysis completed.")
