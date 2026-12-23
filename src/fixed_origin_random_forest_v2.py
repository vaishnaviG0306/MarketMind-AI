from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"

MODEL_PATH = (
    ROOT / "models" / "random_forest_v2"
    / "random_forest_v2.joblib"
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

FEATURES = [
    "item_id", "store_id", "cat_id", "dept_id", "state_id",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
    "sell_price", "price_missing",
    "wday", "month", "year",
    "snap_CA", "snap_TX", "snap_WI",
    "price_change", "price_pct_change",
    "is_event", "is_national_event",
    "is_religious_event", "is_sporting_event",
    "is_cultural_event", "is_snap",
]

SEGMENTS = ["ALL", "FOODS", "HOUSEHOLD", "HOBBIES", "CA_4"]


print("\n========== MARKETMIND AI ==========")
print(" FIXED-ORIGIN RANDOM FOREST V2")
print(" OPTIMIZED BATCH FORECASTING")
print("===================================\n")


# --------------------------------------------------
# 2. LOAD MODEL AND PARTITIONS
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

partition_files = sorted(
    FEATURE_DIR.glob("part_*.parquet")
)

if not partition_files:
    raise FileNotFoundError(
        "Feature partitions not found."
    )

model = joblib.load(MODEL_PATH)

if list(model.feature_names_in_) != FEATURES:
    raise ValueError(
        "Model feature order does not match."
    )

# Disable repeated tree-parallel messages.
# Batch prediction will handle many rows together.
model.set_params(verbose=0)

print("Model loaded successfully.")
print("Partitions:", len(partition_files))
print("Features:", len(FEATURES))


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

print("Identifier mappings ready.")


# --------------------------------------------------
# 4. METRIC STORAGE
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

    actual = np.asarray(actual, dtype=np.float64)

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    errors = actual - predictions

    values = stats[horizon][segment]

    values["records"] += len(actual)
    values["actual_sales"] += actual.sum()
    values["forecast_sales"] += predictions.sum()
    values["absolute_error"] += np.abs(errors).sum()
    values["squared_error"] += np.square(errors).sum()


# --------------------------------------------------
# 5. EVENT FEATURES
# --------------------------------------------------

def event_features(df):

    event_1 = df["event_type_1"]
    event_2 = df["event_type_2"]

    return pd.DataFrame({

        "is_event": (
            df["event_name_1"].notna()
            | df["event_name_2"].notna()
        ).astype("int8"),

        "is_national_event": (
            event_1.eq("National")
            | event_2.eq("National")
        ).astype("int8"),

        "is_religious_event": (
            event_1.eq("Religious")
            | event_2.eq("Religious")
        ).astype("int8"),

        "is_sporting_event": (
            event_1.eq("Sporting")
            | event_2.eq("Sporting")
        ).astype("int8"),

        "is_cultural_event": (
            event_1.eq("Cultural")
            | event_2.eq("Cultural")
        ).astype("int8"),

    }, index=df.index)


# --------------------------------------------------
# 6. RECURSIVE BATCH FORECASTING
# --------------------------------------------------

def forecast_partition(df):

    # Sort each product-store series by day.
    df = df.sort_values(
        ["id", "day_number"]
    ).reset_index(drop=True)

    # Keep only the historical sales for initialization.
    history_df = df.loc[
        df["day_number"] <= TRAIN_END,
        ["id", "units_sold"]
    ]

    histories = {
        series_id: group["units_sold"].astype(float).tolist()
        for series_id, group in history_df.groupby(
            "id", sort=False
        )
    }

    series_ids = list(histories.keys())

    if len(series_ids) != df["id"].nunique():
        raise ValueError(
            "Some product-store series have no history."
        )

    for series_id, history in histories.items():

        if len(history) < 28:
            raise ValueError(
                f"Insufficient history for {series_id}"
            )

    # Extract the next 28 days.
    future = df.loc[
        df["day_number"] > TRAIN_END
    ].copy()

    future = future.sort_values(
        ["day_number", "id"]
    ).reset_index(drop=True)

    counts = future.groupby("id").size()

    if not (counts == MAX_HORIZON).all():
        raise ValueError(
            "Not every series has exactly 28 future days."
        )

    # One row per series per future day.
    predictions_by_day = []

    previous_prices = {}

    # Price at the training boundary.
    last_training_rows = df.loc[
        df["day_number"] == TRAIN_END
    ]

    for _, row in last_training_rows.iterrows():

        previous_prices[row["id"]] = row["sell_price"]

    # Predict one day at a time, in batches.
    for day in range(1, MAX_HORIZON + 1):

        day_data = future.loc[
            future["day_number"] == TRAIN_END + day
        ].copy()

        day_data = day_data.set_index("id").loc[
            series_ids
        ].reset_index()

        feature_rows = []

        for _, row in day_data.iterrows():

            series_id = row["id"]

            history = histories[series_id]

            current_price = row["sell_price"]

            previous_price = previous_prices[series_id]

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

            features = {
                column: category_maps[column][row[column]]
                for column in CATEGORICAL_COLUMNS
            }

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

            })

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

        X_day = pd.DataFrame(
            feature_rows,
            columns=FEATURES
        ).astype("float32")

        # Predict all series together.
        day_predictions = np.maximum(
            model.predict(X_day),
            0
        )

        # Store predictions and update histories.
        for index, series_id in enumerate(series_ids):

            prediction = float(day_predictions[index])

            histories[series_id].append(prediction)

            predictions_by_day.append(prediction)

            previous_prices[series_id] = (
                day_data.iloc[index]["sell_price"]
            )

    future["prediction"] = predictions_by_day

    return future


# --------------------------------------------------
# 7. PROCESS ALL PARTITIONS
# --------------------------------------------------

print("\n2. Generating fixed-origin forecasts...")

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

    # Evaluate the three horizons.
    for horizon in HORIZONS:

        selected = future.loc[
            future["day_number"] <= TRAIN_END + horizon
        ]

        actual = selected["units_sold"].to_numpy(
            dtype=np.float64
        )

        predictions = selected["prediction"].to_numpy(
            dtype=np.float64
        )

        update_stats(
            "ALL",
            horizon,
            actual,
            predictions
        )

        for category in ["FOODS", "HOUSEHOLD", "HOBBIES"]:

            mask = (
                selected["cat_id"] == category
            ).to_numpy()

            update_stats(
                category,
                horizon,
                actual[mask],
                predictions[mask]
            )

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
    REPORT_DIR / "fixed_origin_random_forest_v2_metrics.csv"
)

segments_path = (
    REPORT_DIR / "fixed_origin_random_forest_v2_segments.csv"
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

print("\n========== FIXED-ORIGIN RANDOM FOREST V2 ==========")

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

print("Saved metrics:", metrics_path)

print("Saved segment report:", segments_path)

print("\nFixed-origin Random Forest V2 completed.")
print("===============================================\n")