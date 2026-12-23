from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"

MODEL_PATH = (
    ROOT / "models" / "xgboost"
    / "xgboost_model.joblib"
)

REPORT_DIR = ROOT / "reports" / "generated"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = 1885
MAX_HORIZON = 28

HORIZONS = [7, 14, 28]

CATEGORICAL_COLUMNS = [
    "item_id",
    "store_id",
    "cat_id",
    "dept_id",
    "state_id",
]

OLD_FEATURES = [
    "item_id", "store_id", "cat_id", "dept_id", "state_id",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
    "sell_price", "price_missing",
    "wday", "month", "year",
    "snap_CA", "snap_TX", "snap_WI",
]

FEATURES = OLD_FEATURES + [
    "price_change",
    "price_pct_change",
    "is_event",
    "is_national_event",
    "is_religious_event",
    "is_sporting_event",
    "is_cultural_event",
    "is_snap",
]

SEGMENTS = [
    "ALL",
    "FOODS",
    "HOUSEHOLD",
    "HOBBIES",
    "CA_4",
]


print("\n========== MARKETMIND AI ==========")
print(" FIXED-ORIGIN XGBOOST FORECASTING")
print(" OPTIMIZED BATCH FORECASTING")
print("===================================\n")


# --------------------------------------------------
# 2. LOAD MODEL AND DATA PARTITIONS
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"XGBoost model not found: {MODEL_PATH}"
    )

partition_files = sorted(
    FEATURE_DIR.glob("part_*.parquet")
)

if not partition_files:
    raise FileNotFoundError(
        "Feature partitions were not found."
    )

model = joblib.load(MODEL_PATH)

# Verify that the saved model expects the same features.
model_features = model.get_booster().feature_names

if model_features is not None:
    if model_features != FEATURES:
        raise ValueError(
            "XGBoost model feature names or order do not match."
        )

print("XGBoost model loaded successfully.")
print("Partitions found:", len(partition_files))
print("Model features:", len(FEATURES))


# --------------------------------------------------
# 3. RECREATE IDENTIFIER MAPPINGS
# --------------------------------------------------

print("\n1. Preparing identifier mappings...")

category_values = {
    column: set()
    for column in CATEGORICAL_COLUMNS
}

for index, file_path in enumerate(
    partition_files, start=1
):

    part = pd.read_parquet(
        file_path,
        columns=CATEGORICAL_COLUMNS
    )

    for column in CATEGORICAL_COLUMNS:

        category_values[column].update(
            part[column].dropna().unique()
        )

    if index % 30 == 0:
        print(
            f"Scanned {index}/{len(partition_files)} partitions"
        )


category_maps = {
    column: {
        value: code
        for code, value in enumerate(sorted(values))
    }
    for column, values in category_values.items()
}

print("Identifier mappings recreated successfully.")


# --------------------------------------------------
# 4. METRIC ACCUMULATORS
# --------------------------------------------------

def empty_stats():

    return {
        "records": 0,
        "actual_sales": 0.0,
        "forecast_sales": 0.0,
        "absolute_error": 0.0,
        "squared_error": 0.0,
    }


stats = {
    horizon: {
        segment: empty_stats()
        for segment in SEGMENTS
    }
    for horizon in HORIZONS
}


def update_stats(segment, horizon, actual, predictions):

    actual = np.asarray(
        actual,
        dtype=np.float64
    )

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    errors = actual - predictions

    values = stats[horizon][segment]

    values["records"] += len(actual)
    values["actual_sales"] += actual.sum()
    values["forecast_sales"] += predictions.sum()

    values["absolute_error"] += (
        np.abs(errors).sum()
    )

    values["squared_error"] += (
        np.square(errors).sum()
    )


# --------------------------------------------------
# 5. CREATE EVENT FEATURES
# --------------------------------------------------

def get_event_features(row):

    event_1 = row["event_type_1"]
    event_2 = row["event_type_2"]

    return {

        "is_event": int(
            pd.notna(row["event_name_1"])
            or pd.notna(row["event_name_2"])
        ),

        "is_national_event": int(
            event_1 == "National"
            or event_2 == "National"
        ),

        "is_religious_event": int(
            event_1 == "Religious"
            or event_2 == "Religious"
        ),

        "is_sporting_event": int(
            event_1 == "Sporting"
            or event_2 == "Sporting"
        ),

        "is_cultural_event": int(
            event_1 == "Cultural"
            or event_2 == "Cultural"
        ),
    }


# --------------------------------------------------
# 6. RECURSIVE BATCH FORECASTING
# --------------------------------------------------

def forecast_partition(df):

    df = df.sort_values(
        ["id", "day_number"]
    ).reset_index(drop=True)

    # Historical sales available up to d_1885.
    history_df = df.loc[
        df["day_number"] <= TRAIN_END,
        ["id", "units_sold"]
    ]

    histories = {
        series_id: group["units_sold"].astype(float).tolist()
        for series_id, group in history_df.groupby(
            "id",
            sort=False
        )
    }

    series_ids = list(histories.keys())

    if len(series_ids) != df["id"].nunique():
        raise ValueError(
            "Some product-store series have no historical data."
        )

    for series_id, history in histories.items():

        if len(history) < 28:
            raise ValueError(
                f"Insufficient history for {series_id}"
            )

    # Future rows are kept separately.
    future = df.loc[
        df["day_number"] > TRAIN_END
    ].copy()

    future = future.sort_values(
        ["day_number", "id"]
    ).reset_index(drop=True)

    future_counts = future.groupby("id").size()

    if not (future_counts == MAX_HORIZON).all():
        raise ValueError(
            "Not every series contains 28 future days."
        )

    # Store the last known selling price for every series.
    previous_prices = {}

    last_training_rows = df.loc[
        df["day_number"] == TRAIN_END
    ]

    for _, row in last_training_rows.iterrows():

        previous_prices[row["id"]] = row["sell_price"]

    predictions_by_day = []

    # Predict days 1 through 28.
    for day in range(1, MAX_HORIZON + 1):

        target_day = TRAIN_END + day

        day_data = future.loc[
            future["day_number"] == target_day
        ].copy()

        # Keep the same series order as the history dictionary.
        day_data = day_data.set_index("id").loc[
            series_ids
        ].reset_index()

        feature_rows = []

        # Build one input row for every product-store series.
        for _, row in day_data.iterrows():

            series_id = row["id"]

            history = histories[series_id]

            current_price = row["sell_price"]

            previous_price = previous_prices[series_id]

            # Price changes use known prices only.
            if (
                pd.notna(current_price)
                and pd.notna(previous_price)
                and previous_price != 0
            ):

                price_change = (
                    current_price - previous_price
                )

                price_pct_change = (
                    current_price / previous_price - 1
                )

            else:

                price_change = 0.0
                price_pct_change = 0.0

            # Encode identifiers exactly as during training.
            features = {
                column: category_maps[column][row[column]]
                for column in CATEGORICAL_COLUMNS
            }

            # Historical sales features.
            features.update({

                "lag_1": history[-1],
                "lag_7": history[-7],
                "lag_14": history[-14],
                "lag_28": history[-28],

                "rolling_mean_7": np.mean(history[-7:]),
                "rolling_mean_28": np.mean(history[-28:]),

                "sell_price": (
                    float(current_price)
                    if pd.notna(current_price)
                    else -1.0
                ),

                "price_missing": int(
                    pd.isna(current_price)
                ),

                "wday": row["wday"],
                "month": row["month"],
                "year": row["year"],

                "snap_CA": row["snap_CA"],
                "snap_TX": row["snap_TX"],
                "snap_WI": row["snap_WI"],

                "price_change": price_change,
                "price_pct_change": price_pct_change,

                **get_event_features(row),

            })

            # SNAP indicator for the product's state.
            state = row["state_id"]

            if state == "CA":
                features["is_snap"] = row["snap_CA"]

            elif state == "TX":
                features["is_snap"] = row["snap_TX"]

            elif state == "WI":
                features["is_snap"] = row["snap_WI"]

            else:
                features["is_snap"] = 0

            feature_rows.append(features)

        # Create a batch containing all product-store rows.
        X_day = pd.DataFrame(
            feature_rows,
            columns=FEATURES
        ).astype("float32")

        # Predict all series together.
        day_predictions = np.maximum(
            model.predict(X_day),
            0
        )

        # Add predictions to historical lists.
        for index, series_id in enumerate(series_ids):

            prediction = float(
                day_predictions[index]
            )

            histories[series_id].append(prediction)

            predictions_by_day.append(prediction)

            # Update the known price for the next day.
            previous_prices[series_id] = (
                day_data.iloc[index]["sell_price"]
            )

    # Attach predictions to their corresponding future rows.
    future["prediction"] = predictions_by_day

    return future


# --------------------------------------------------
# 7. PROCESS ALL PARTITIONS
# --------------------------------------------------

print("\n2. Generating fixed-origin XGBoost forecasts...")

processed_series = 0

for partition_index, file_path in enumerate(
    partition_files, start=1
):

    df = pd.read_parquet(file_path)

    df["day_number"] = (
        df["d"]
        .str.extract(r"(\d+)")[0]
        .astype(int)
    )

    future = forecast_partition(df)

    # Evaluate 7, 14 and 28-day forecast periods.
    for horizon in HORIZONS:

        selected = future.loc[
            future["day_number"] <= TRAIN_END + horizon
        ]

        actual = selected[
            "units_sold"
        ].to_numpy(dtype=np.float64)

        predictions = selected[
            "prediction"
        ].to_numpy(dtype=np.float64)

        update_stats(
            "ALL",
            horizon,
            actual,
            predictions
        )

        # Category-level performance.
        for category in [
            "FOODS",
            "HOUSEHOLD",
            "HOBBIES"
        ]:

            mask = (
                selected["cat_id"] == category
            ).to_numpy()

            update_stats(
                category,
                horizon,
                actual[mask],
                predictions[mask]
            )

        # CA_4 store performance.
        ca4_mask = (
            selected["store_id"] == "CA_4"
        ).to_numpy()

        update_stats(
            "CA_4",
            horizon,
            actual[ca4_mask],
            predictions[ca4_mask]
        )

    processed_series += future["id"].nunique()

    print(
        f"Processed partition "
        f"{partition_index}/{len(partition_files)} "
        f"| Series: {processed_series:,}"
    )


# --------------------------------------------------
# 8. CALCULATE FINAL METRICS
# --------------------------------------------------

print("\n3. Calculating forecasting metrics...")


def calculate_metrics(values):

    records = values["records"]

    if records == 0:

        return {
            "records": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "wape": np.nan,
            "actual_sales": 0.0,
            "forecast_sales": 0.0,
        }

    mae = (
        values["absolute_error"] / records
    )

    rmse = np.sqrt(
        values["squared_error"] / records
    )

    actual_sales = values["actual_sales"]

    wape = (
        values["absolute_error"] / actual_sales * 100
        if actual_sales > 0
        else np.nan
    )

    return {
        "records": records,
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "actual_sales": actual_sales,
        "forecast_sales": values["forecast_sales"],
    }


rows = []

for horizon in HORIZONS:

    for segment in SEGMENTS:

        metrics = calculate_metrics(
            stats[horizon][segment]
        )

        rows.append({
            "horizon_days": horizon,
            "segment": segment,
            **metrics,
        })


report = pd.DataFrame(rows)


# --------------------------------------------------
# 9. SAVE REPORTS
# --------------------------------------------------

metrics_path = (
    REPORT_DIR / "fixed_origin_xgboost_metrics.csv"
)

segments_path = (
    REPORT_DIR / "fixed_origin_xgboost_segments.csv"
)

report.to_csv(
    metrics_path,
    index=False
)

report.loc[
    report["segment"] != "ALL"
].to_csv(
    segments_path,
    index=False
)


# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== FIXED-ORIGIN XGBOOST ==========")

print(
    report.round(4).to_string(index=False)
)

print("\n========== OVERALL RESULTS ==========")

overall = report.loc[
    report["segment"] == "ALL"
]

for _, row in overall.iterrows():

    print(
        f"{int(row['horizon_days'])}-day forecast | "
        f"MAE: {row['mae']:.4f} | "
        f"RMSE: {row['rmse']:.4f} | "
        f"WAPE: {row['wape']:.2f}%"
    )

print("\nTotal product-store series:", processed_series)

print("\nSaved metrics:", metrics_path)

print("Saved segment report:", segments_path)

print("\nFixed-origin XGBoost completed.")
print("=========================================\n")