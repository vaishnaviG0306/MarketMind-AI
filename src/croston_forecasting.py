
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" CROSTON INTERMITTENT DEMAND FORECASTING")
print("===================================\n")

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"
MODEL_FILE = ROOT / "models" / "random_forest" / "random_forest_model.joblib"

OUTPUT_DIR = ROOT / "reports" / "generated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "croston_segment_comparison.csv"

TRAIN_END = 1885
ALPHA = 0.10

CATEGORICAL_COLUMNS = [
    "item_id", "store_id", "cat_id", "dept_id", "state_id"
]

FEATURE_COLUMNS = [
    "item_id", "store_id", "cat_id", "dept_id", "state_id",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
    "sell_price", "price_missing",
    "wday", "month", "year",
    "snap_CA", "snap_TX", "snap_WI",
]

print("1. Loading Random Forest model...")

model = joblib.load(MODEL_FILE)

partition_files = sorted(FEATURE_DIR.glob("part_*.parquet"))

if not partition_files:
    raise FileNotFoundError("No feature partitions found.")

print("Random Forest model loaded.")
print("Partitions found:", len(partition_files))


# --------------------------------------------------
# 2. Rebuild the same identifier mappings as training
# --------------------------------------------------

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


# --------------------------------------------------
# 3. Croston forecasting function
# --------------------------------------------------

def croston_forecast(training_sales, validation_sales, alpha=0.10):

    training_sales = np.asarray(
        training_sales, dtype=np.float64
    )

    validation_sales = np.asarray(
        validation_sales, dtype=np.float64
    )

    positive_sales = training_sales[training_sales > 0]

    # If there were no historical sales, predict zero.
    if len(positive_sales) == 0:
        return np.zeros(len(validation_sales))

    # Initial average quantity sold when a sale occurs.
    demand_size = positive_sales.mean()

    # Initial average number of days between sales.
    demand_interval = len(training_sales) / len(positive_sales)

    days_since_last_sale = 0
    predictions = []

    for actual in validation_sales:

        # Predict before observing today's actual sales.
        forecast = demand_size / demand_interval
        predictions.append(forecast)

        days_since_last_sale += 1

        # Update only when an actual sale occurs.
        if actual > 0:

            demand_size = (
                alpha * actual
                + (1 - alpha) * demand_size
            )

            demand_interval = (
                alpha * days_since_last_sale
                + (1 - alpha) * demand_interval
            )

            days_since_last_sale = 0

    return np.asarray(predictions)


# --------------------------------------------------
# 4. Metric accumulation
# --------------------------------------------------

segments = ["HOBBIES", "CA_4"]

model_names = [
    "28_day_moving_average",
    "random_forest",
    "croston",
]

stats = {
    segment: {
        model_name: {
            "records": 0,
            "actual_sales": 0.0,
            "forecast_sales": 0.0,
            "absolute_error": 0.0,
            "squared_error": 0.0,
        }
        for model_name in model_names
    }
    for segment in segments
}


def update_stats(segment, model_name, actual, predicted):

    values = stats[segment][model_name]

    errors = actual - predicted

    values["records"] += len(actual)
    values["actual_sales"] += actual.sum()
    values["forecast_sales"] += predicted.sum()
    values["absolute_error"] += np.abs(errors).sum()
    values["squared_error"] += np.square(errors).sum()


# --------------------------------------------------
# 5. Evaluate selected products and stores
# --------------------------------------------------

print("\n3. ANALYZING HOBBIES AND CA_4")

for index, file_path in enumerate(partition_files, start=1):

    df = pd.read_parquet(file_path)

    day_number = df["d"].str.extract(r"(\d+)")[0].astype(int)

    # Select HOBBIES products across all stores,
    # and all products from CA_4.
    selected = df.loc[
        (df["cat_id"] == "HOBBIES")
        | (df["store_id"] == "CA_4")
    ].copy()

    if selected.empty:
        continue

    selected["day_number"] = day_number.loc[selected.index]

    # Training and validation records.
    training = selected.loc[
        selected["day_number"] <= TRAIN_END
    ]

    validation = selected.loc[
        selected["day_number"] > TRAIN_END
    ].copy()

    if validation.empty:
        continue

    # Prepare Random Forest input.
    for column in CATEGORICAL_COLUMNS:

        validation[column] = validation[column].map(
            category_maps[column]
        )

        if validation[column].isna().any():
            raise ValueError(f"Unknown identifier in {column}")

    validation["price_missing"] = (
        validation["sell_price"].isna().astype("int8")
    )

    validation["sell_price"] = (
        validation["sell_price"].fillna(-1)
    )

    X = validation[FEATURE_COLUMNS].astype("float32")

    rf_predictions = np.maximum(model.predict(X), 0)

    validation["rf_prediction"] = rf_predictions

    validation["croston_prediction"] = np.nan

    # Calculate Croston predictions separately for each series.
    for series_id, validation_group in validation.groupby("id"):

        training_group = training.loc[
            training["id"] == series_id
        ].sort_values("day_number")

        validation_indices = validation_group.sort_values(
            "day_number"
        ).index

        training_sales = training_group["units_sold"].to_numpy()

        validation_sales = (
            validation.loc[validation_indices, "units_sold"]
            .to_numpy()
        )

        predictions = croston_forecast(
            training_sales,
            validation_sales,
            ALPHA
        )

        validation.loc[
            validation_indices, "croston_prediction"
        ] = predictions

    validation["moving_average_prediction"] = np.maximum(
        validation["rolling_mean_28"].to_numpy(dtype=np.float64),
        0
    )

    # Compare the three models on exactly the same records.
    actual_all = validation["units_sold"].to_numpy(
        dtype=np.float64
    )

    for segment in segments:

        if segment == "HOBBIES":
            group = validation.loc[
                validation["cat_id"] == category_maps["cat_id"]["HOBBIES"]
            ]
        else:
            group = validation.loc[
                validation["store_id"] == category_maps["store_id"]["CA_4"]
            ]

        if group.empty:
            continue

        actual = group["units_sold"].to_numpy(dtype=np.float64)

        update_stats(
            segment,
            "28_day_moving_average",
            actual,
            group["moving_average_prediction"].to_numpy()
        )

        update_stats(
            segment,
            "random_forest",
            actual,
            group["rf_prediction"].to_numpy()
        )

        update_stats(
            segment,
            "croston",
            actual,
            group["croston_prediction"].to_numpy()
        )

    if index % 20 == 0:
        print(f"Processed {index}/{len(partition_files)} partitions")


# --------------------------------------------------
# 6. Calculate and display metrics
# --------------------------------------------------

def calculate_metrics(values):

    records = values["records"]
    actual_sales = values["actual_sales"]

    return {
        "records": records,
        "mae": values["absolute_error"] / records,
        "rmse": np.sqrt(values["squared_error"] / records),
        "wape": (
            values["absolute_error"] / actual_sales * 100
            if actual_sales > 0 else np.nan
        ),
        "actual_sales": actual_sales,
        "forecast_sales": values["forecast_sales"],
    }


rows = []

for segment in segments:

    for model_name in model_names:

        metrics = calculate_metrics(
            stats[segment][model_name]
        )

        rows.append({
            "segment": segment,
            "model": model_name,
            **metrics,
        })

report = pd.DataFrame(rows)

report.to_csv(OUTPUT_FILE, index=False)

print("\n========== CROSTON MODEL COMPARISON ==========")
print(report.round(3).to_string(index=False))

print("\n========== BEST MODEL BY SEGMENT ==========")

for segment in segments:

    segment_report = report.loc[
        report["segment"] == segment
    ]

    best = segment_report.loc[
        segment_report["wape"].idxmin()
    ]

    print(
        f"{segment}: {best['model']} "
        f"(WAPE: {best['wape']:.2f}%)"
    )

print("\nSaved report:", OUTPUT_FILE)
print("\nCroston forecasting analysis completed.")
