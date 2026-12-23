
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" RANDOM FOREST VS MOVING AVERAGE")
print(" SEGMENT COMPARISON")
print("===================================\n")

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"
MODEL_FILE = ROOT / "models" / "random_forest" / "random_forest_model.joblib"

OUTPUT_DIR = ROOT / "reports" / "generated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = 1885

FEATURE_COLUMNS = [
    "item_id", "store_id", "cat_id", "dept_id", "state_id",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
    "sell_price", "price_missing",
    "wday", "month", "year",
    "snap_CA", "snap_TX", "snap_WI",
]

CATEGORICAL_COLUMNS = [
    "item_id", "store_id", "cat_id", "dept_id", "state_id"
]

MODEL_NAMES = ["28_day_moving_average", "random_forest"]

print("1. Loading Random Forest model...")
model = joblib.load(MODEL_FILE)
print("Model loaded successfully.")

partition_files = sorted(FEATURE_DIR.glob("part_*.parquet"))

if not partition_files:
    raise FileNotFoundError("No feature partitions found.")

# Build the same identifier mappings used during Random Forest training.
print("\n2. Preparing identifier mappings...")

category_values = {
    column: set() for column in CATEGORICAL_COLUMNS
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

print("Identifier mappings prepared.")

# Store the accumulated errors and sales totals.
stats = {
    "category": {},
    "store_id": {},
}


def update_stats(segment_stats, segment, model_name, actual, predicted):

    if segment not in segment_stats:
        segment_stats[segment] = {}

    if model_name not in segment_stats[segment]:
        segment_stats[segment][model_name] = {
            "records": 0,
            "actual_sales": 0.0,
            "forecast_sales": 0.0,
            "absolute_error": 0.0,
            "squared_error": 0.0,
        }

    values = segment_stats[segment][model_name]
    errors = actual - predicted

    values["records"] += len(actual)
    values["actual_sales"] += actual.sum()
    values["forecast_sales"] += predicted.sum()
    values["absolute_error"] += np.abs(errors).sum()
    values["squared_error"] += np.square(errors).sum()


def calculate_metrics(values):

    records = values["records"]
    actual_sales = values["actual_sales"]

    return {
        "records": records,
        "mae": values["absolute_error"] / records,
        "rmse": np.sqrt(values["squared_error"] / records),
        "wape_percent": (
            values["absolute_error"] / actual_sales * 100
            if actual_sales > 0 else np.nan
        ),
        "actual_sales": actual_sales,
        "forecast_sales": values["forecast_sales"],
    }


# Evaluate both models on the same validation records.
print("\n3. Evaluating both models...")

for index, file_path in enumerate(partition_files, start=1):

    df = pd.read_parquet(file_path)

    day_number = df["d"].str.extract(r"(\d+)")[0].astype(int)

    validation = df.loc[day_number > TRAIN_END].copy()

    if validation.empty:
        continue

    # Keep original business names for segment reporting.
    category_labels = validation["cat_id"].copy()
    store_labels = validation["store_id"].copy()

    # Prepare Random Forest input using training mappings.
    for column in CATEGORICAL_COLUMNS:
        validation[column] = validation[column].map(
            category_maps[column]
        )

        if validation[column].isna().any():
            raise ValueError(f"Unknown identifier in {column}")

    validation["price_missing"] = (
        validation["sell_price"].isna().astype("int8")
    )

    validation["sell_price"] = validation["sell_price"].fillna(-1)

    X = validation[FEATURE_COLUMNS].astype("float32")

    actual = validation["units_sold"].to_numpy(dtype=np.float64)

    # Model 1: Previous 28-day average.
    moving_average_prediction = np.maximum(
        validation["rolling_mean_28"].to_numpy(dtype=np.float64),
        0
    )

    # Model 2: Random Forest.
    random_forest_prediction = np.maximum(
        model.predict(X),
        0
    )

    evaluation = pd.DataFrame({
        "category": category_labels.to_numpy(),
        "store_id": store_labels.to_numpy(),
        "actual": actual,
        "moving_average": moving_average_prediction,
        "random_forest": random_forest_prediction,
    })

    # Accumulate category-level metrics.
    for category, group in evaluation.groupby("category"):

        actual_values = group["actual"].to_numpy()

        update_stats(
            stats["category"],
            category,
            "28_day_moving_average",
            actual_values,
            group["moving_average"].to_numpy()
        )

        update_stats(
            stats["category"],
            category,
            "random_forest",
            actual_values,
            group["random_forest"].to_numpy()
        )

    # Accumulate store-level metrics.
    for store, group in evaluation.groupby("store_id"):

        actual_values = group["actual"].to_numpy()

        update_stats(
            stats["store_id"],
            store,
            "28_day_moving_average",
            actual_values,
            group["moving_average"].to_numpy()
        )

        update_stats(
            stats["store_id"],
            store,
            "random_forest",
            actual_values,
            group["random_forest"].to_numpy()
        )

    if index % 20 == 0:
        print(f"Processed {index}/{len(partition_files)} partitions")


# Create a side-by-side comparison report.
def create_comparison(segment_stats, segment_column):

    rows = []

    for segment, model_results in segment_stats.items():

        baseline = calculate_metrics(
            model_results["28_day_moving_average"]
        )

        rf = calculate_metrics(
            model_results["random_forest"]
        )

        improvement = (
            baseline["wape_percent"] - rf["wape_percent"]
        )

        relative_improvement = (
            improvement / baseline["wape_percent"] * 100
            if baseline["wape_percent"] > 0 else np.nan
        )

        rows.append({
            segment_column: segment,
            "records": rf["records"],
            "baseline_mae": baseline["mae"],
            "random_forest_mae": rf["mae"],
            "baseline_rmse": baseline["rmse"],
            "random_forest_rmse": rf["rmse"],
            "baseline_wape": baseline["wape_percent"],
            "random_forest_wape": rf["wape_percent"],
            "wape_improvement_pp": improvement,
            "relative_wape_improvement_percent": relative_improvement,
        })

    return pd.DataFrame(rows).sort_values(
        "random_forest_wape"
    )


category_report = create_comparison(
    stats["category"],
    "category"
)

store_report = create_comparison(
    stats["store_id"],
    "store_id"
)

# Save the results.
category_path = OUTPUT_DIR / "rf_vs_baseline_category_comparison.csv"
store_path = OUTPUT_DIR / "rf_vs_baseline_store_comparison.csv"

category_report.to_csv(category_path, index=False)
store_report.to_csv(store_path, index=False)

# Display results.
print("\n========== CATEGORY COMPARISON ==========")
print(category_report.round(3).to_string(index=False))

print("\n========== STORE COMPARISON ==========")
print(store_report.round(3).to_string(index=False))

print("\n========== SUMMARY ==========")

print(
    "Categories where Random Forest improved WAPE:",
    int((category_report["wape_improvement_pp"] > 0).sum()),
    "out of",
    len(category_report)
)

print(
    "Stores where Random Forest improved WAPE:",
    int((store_report["wape_improvement_pp"] > 0).sum()),
    "out of",
    len(store_report)
)

print("\nSaved category comparison:", category_path)
print("Saved store comparison:", store_path)

print("\nSegment comparison completed successfully.")
