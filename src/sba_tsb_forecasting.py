
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" SBA AND TSB INTERMITTENT FORECASTING")
print("===================================\n")

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"
MODEL_FILE = ROOT / "models" / "random_forest" / "random_forest_model.joblib"

OUTPUT_DIR = ROOT / "reports" / "generated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "intermittent_model_comparison.csv"

TRAIN_END = 1885

# Smoothing parameters for the experiments.
ALPHA = 0.10
BETA = 0.10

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

SEGMENTS = ["HOBBIES", "CA_4"]

MODELS = [
    "28_day_moving_average",
    "random_forest",
    "croston",
    "sba",
    "tsb",
]

print("1. Loading existing Random Forest model...")

model = joblib.load(MODEL_FILE)

partition_files = sorted(FEATURE_DIR.glob("part_*.parquet"))

if not partition_files:
    raise FileNotFoundError("No feature partitions found.")

print("Model loaded.")
print("Partitions found:", len(partition_files))


# --------------------------------------------------
# 2. Rebuild training identifier mappings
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
# 3. Croston, SBA and TSB functions
# --------------------------------------------------

def intermittent_forecasts(
    training_sales,
    validation_sales,
    alpha=0.10,
    beta=0.10
):

    training_sales = np.asarray(
        training_sales, dtype=np.float64
    )

    validation_sales = np.asarray(
        validation_sales, dtype=np.float64
    )

    positive_sales = training_sales[training_sales > 0]

    if len(positive_sales) == 0:

        zeros = np.zeros(len(validation_sales))

        return {
            "croston": zeros.copy(),
            "sba": zeros.copy(),
            "tsb": zeros.copy(),
        }

    # Initial Croston/SBA estimates.
    demand_size = positive_sales.mean()
    demand_interval = len(training_sales) / len(positive_sales)

    days_since_last_sale = 0

    # Initial TSB estimates.
    demand_probability = len(positive_sales) / len(training_sales)
    tsb_demand_size = positive_sales.mean()

    croston_predictions = []
    sba_predictions = []
    tsb_predictions = []

    for actual in validation_sales:

        # Forecast before observing today's actual demand.
        croston_rate = demand_size / demand_interval

        croston_predictions.append(croston_rate)

        # SBA bias correction.
        sba_rate = (1 - alpha / 2) * croston_rate

        sba_predictions.append(sba_rate)

        # TSB forecasts probability multiplied by demand size.
        tsb_rate = demand_probability * tsb_demand_size

        tsb_predictions.append(tsb_rate)

        # Update models after today's actual demand is observed.
        days_since_last_sale += 1

        # Croston and SBA update only when demand is positive.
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

        # TSB updates demand probability every day.
        demand_indicator = 1.0 if actual > 0 else 0.0

        demand_probability = (
            beta * demand_indicator
            + (1 - beta) * demand_probability
        )

        # TSB updates demand size only when demand is positive.
        if actual > 0:

            tsb_demand_size = (
                alpha * actual
                + (1 - alpha) * tsb_demand_size
            )

    return {
        "croston": np.asarray(croston_predictions),
        "sba": np.asarray(sba_predictions),
        "tsb": np.asarray(tsb_predictions),
    }


# --------------------------------------------------
# 4. Metric accumulation
# --------------------------------------------------

stats = {
    segment: {
        model_name: {
            "records": 0,
            "actual_sales": 0.0,
            "forecast_sales": 0.0,
            "absolute_error": 0.0,
            "squared_error": 0.0,
        }
        for model_name in MODELS
    }
    for segment in SEGMENTS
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
# 5. Process all product-store series
# --------------------------------------------------

print("\n3. Evaluating HOBBIES and CA_4...")

for index, file_path in enumerate(partition_files, start=1):

    df = pd.read_parquet(file_path)

    day_number = (
        df["d"].str.extract(r"(\d+)")[0].astype(int)
    )

    selected = df.loc[
        (df["cat_id"] == "HOBBIES")
        | (df["store_id"] == "CA_4")
    ].copy()

    if selected.empty:
        continue

    selected["day_number"] = day_number.loc[selected.index]

    training = selected.loc[
        selected["day_number"] <= TRAIN_END
    ]

    validation = selected.loc[
        selected["day_number"] > TRAIN_END
    ].copy()

    if validation.empty:
        continue

    # Prepare the same features used by Random Forest.
    for column in CATEGORICAL_COLUMNS:

        validation[column] = validation[column].map(
            category_maps[column]
        )

        if validation[column].isna().any():
            raise ValueError(
                f"Unknown category value in {column}"
            )

    validation["price_missing"] = (
        validation["sell_price"].isna().astype("int8")
    )

    validation["sell_price"] = (
        validation["sell_price"].fillna(-1)
    )

    X = validation[FEATURE_COLUMNS].astype("float32")

    validation["rf_prediction"] = np.maximum(
        model.predict(X), 0
    )

    # Store forecasts from the three intermittent methods.
    validation["croston_prediction"] = np.nan
    validation["sba_prediction"] = np.nan
    validation["tsb_prediction"] = np.nan

    for series_id, validation_group in validation.groupby("id"):

        training_group = training.loc[
            training["id"] == series_id
        ].sort_values("day_number")

        validation_indices = (
            validation_group.sort_values("day_number").index
        )

        training_sales = (
            training_group["units_sold"].to_numpy()
        )

        validation_sales = (
            validation.loc[
                validation_indices, "units_sold"
            ].to_numpy()
        )

        predictions = intermittent_forecasts(
            training_sales,
            validation_sales,
            ALPHA,
            BETA
        )

        for method in ["croston", "sba", "tsb"]:

            validation.loc[
                validation_indices,
                f"{method}_prediction"
            ] = predictions[method]

    validation["moving_average_prediction"] = np.maximum(
        validation["rolling_mean_28"].to_numpy(
            dtype=np.float64
        ),
        0
    )

    # Evaluate each segment on the same records.
    for segment in SEGMENTS:

        if segment == "HOBBIES":

            mask = (
                validation["cat_id"]
                == category_maps["cat_id"]["HOBBIES"]
            )

        else:

            mask = (
                validation["store_id"]
                == category_maps["store_id"]["CA_4"]
            )

        group = validation.loc[mask]

        if group.empty:
            continue

        actual = group["units_sold"].to_numpy(
            dtype=np.float64
        )

        predictions_by_model = {
            "28_day_moving_average":
                group["moving_average_prediction"].to_numpy(),

            "random_forest":
                group["rf_prediction"].to_numpy(),

            "croston":
                group["croston_prediction"].to_numpy(),

            "sba":
                group["sba_prediction"].to_numpy(),

            "tsb":
                group["tsb_prediction"].to_numpy(),
        }

        for model_name, predictions in predictions_by_model.items():

            update_stats(
                segment,
                model_name,
                actual,
                predictions
            )

    if index % 20 == 0:
        print(
            f"Processed {index}/{len(partition_files)} partitions"
        )


# --------------------------------------------------
# 6. Calculate metrics
# --------------------------------------------------

def calculate_metrics(values):

    records = values["records"]
    actual_sales = values["actual_sales"]

    return {
        "records": records,
        "mae": values["absolute_error"] / records,
        "rmse": np.sqrt(
            values["squared_error"] / records
        ),
        "wape": (
            values["absolute_error"] / actual_sales * 100
            if actual_sales > 0 else np.nan
        ),
        "actual_sales": actual_sales,
        "forecast_sales": values["forecast_sales"],
    }


rows = []

for segment in SEGMENTS:

    for model_name in MODELS:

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


# --------------------------------------------------
# 7. Display final comparison
# --------------------------------------------------

print("\n========== INTERMITTENT MODEL COMPARISON ==========")

print(
    report.round(3).to_string(index=False)
)

print("\n========== BEST MODEL BY SEGMENT ==========")

for segment in SEGMENTS:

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

print("\nSBA and TSB experiments completed.")
