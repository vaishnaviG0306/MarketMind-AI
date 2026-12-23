
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"
REPORT_DIR = ROOT / "reports" / "generated"

HORIZONS = [7, 14, 28]
HISTORY_DAYS = 28
TRAINING_END = 1885
VALIDATION_START = 1886
VALIDATION_END = 1913

overall_results = {
    horizon: {"actual": [], "predicted": []}
    for horizon in HORIZONS
}

segment_results = {
    horizon: {
        "CATEGORY": defaultdict(lambda: {"actual": [], "predicted": []}),
        "STORE": defaultdict(lambda: {"actual": [], "predicted": []})
    }
    for horizon in HORIZONS
}


def calculate_metrics(actual, predicted):
    """Calculate forecasting evaluation metrics."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    actual_total = np.sum(actual)
    forecast_total = np.sum(predicted)

    wape = (
        np.sum(np.abs(actual - predicted)) / actual_total * 100
        if actual_total > 0 else np.nan
    )

    return {
        "records": len(actual),
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "actual_sales": actual_total,
        "forecast_sales": forecast_total
    }


def add_results(target, actual, predicted):
    target["actual"].append(actual)
    target["predicted"].append(predicted)


def main():

    print("\n========== MARKETMIND AI ==========")
    print("FIXED-ORIGIN MOVING AVERAGE")
    print("===================================")

    if not FEATURE_DIR.exists():
        raise FileNotFoundError(
            f"Feature directory not found: {FEATURE_DIR}"
        )

    partitions = sorted(FEATURE_DIR.glob("*.parquet"))

    if not partitions:
        raise FileNotFoundError(
            f"No Parquet partitions found in {FEATURE_DIR}"
        )

    print(f"\nPartitions found: {len(partitions)}")
    print(f"Training ends: d_{TRAINING_END}")
    print(
        f"Validation: d_{VALIDATION_START} to d_{VALIDATION_END}"
    )
    print(f"Historical window: {HISTORY_DAYS} days")

    processed_series = 0
    skipped_series = 0

    for partition_number, file_path in enumerate(partitions, start=1):

        df = pd.read_parquet(file_path)

        required_columns = [
            "id",
            "cat_id",
            "store_id",
            "d",
            "units_sold"
        ]

        missing = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns in {file_path.name}: {missing}"
            )

        # Convert day labels such as d_1885 into integer 1885.
        df["d_num"] = (
            df["d"].str.replace("d_", "", regex=False).astype(int)
        )

        # Each product-store series is evaluated independently.
        for _, series in df.groupby("id", sort=False):

            series = series.sort_values("d_num")

            training = series[
                series["d_num"] <= TRAINING_END
            ]

            validation = series[
                (series["d_num"] >= VALIDATION_START)
                & (series["d_num"] <= VALIDATION_END)
            ]

            # We need 28 historical days and all 28 validation days.
            if len(training) < HISTORY_DAYS or len(validation) != 28:
                skipped_series += 1
                continue

            history = training["units_sold"].tail(
                HISTORY_DAYS
            ).to_numpy(dtype=float)

            # Forecast is calculated once from historical observations.
            # The same value is used for every future day.
            forecast_value = float(np.mean(history))

            category = str(series["cat_id"].iloc[0])
            store = str(series["store_id"].iloc[0])

            actual_28 = validation["units_sold"].to_numpy(
                dtype=float
            )

            for horizon in HORIZONS:

                actual = actual_28[:horizon]

                predicted = np.full(
                    horizon,
                    forecast_value,
                    dtype=float
                )

                add_results(
                    overall_results[horizon],
                    actual,
                    predicted
                )

                add_results(
                    segment_results[horizon]["CATEGORY"][category],
                    actual,
                    predicted
                )

                add_results(
                    segment_results[horizon]["STORE"][store],
                    actual,
                    predicted
                )

            processed_series += 1

        print(
            f"Processed {partition_number}/{len(partitions)}: "
            f"{file_path.name}"
        )

    print("\n========== DATA PROCESSING ==========")
    print(f"Product-store series processed: {processed_series}")
    print(f"Product-store series skipped: {skipped_series}")

    # Build overall horizon comparison.
    overall_rows = []

    for horizon in HORIZONS:

        actual = np.concatenate(
            overall_results[horizon]["actual"]
        )

        predicted = np.concatenate(
            overall_results[horizon]["predicted"]
        )

        metrics = calculate_metrics(actual, predicted)

        overall_rows.append({
            "model": "fixed_origin_28_day_moving_average",
            "horizon_days": horizon,
            **metrics
        })

    overall_df = pd.DataFrame(overall_rows)

    # Build category and store comparisons.
    segment_rows = []

    for horizon in HORIZONS:

        for segment_type in ["CATEGORY", "STORE"]:

            for segment_name, values in (
                segment_results[horizon][segment_type].items()
            ):

                actual = np.concatenate(values["actual"])
                predicted = np.concatenate(values["predicted"])

                metrics = calculate_metrics(actual, predicted)

                segment_rows.append({
                    "horizon_days": horizon,
                    "segment_type": segment_type,
                    "segment": segment_name,
                    **metrics
                })

    segment_df = pd.DataFrame(segment_rows)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    overall_path = (
        REPORT_DIR / "fixed_origin_moving_average_metrics.csv"
    )

    segment_path = (
        REPORT_DIR / "fixed_origin_moving_average_segments.csv"
    )

    overall_df.to_csv(overall_path, index=False)
    segment_df.to_csv(segment_path, index=False)

    print("\n========== OVERALL RESULTS ==========")
    print(
        overall_df.to_string(
            index=False,
            formatters={
                "mae": "{:.4f}".format,
                "rmse": "{:.4f}".format,
                "wape": "{:.2f}%".format
            }
        )
    )

    print("\n========== CATEGORY RESULTS ==========")

    category_df = segment_df[
        segment_df["segment_type"] == "CATEGORY"
    ]

    print(
        category_df[
            [
                "horizon_days",
                "segment",
                "records",
                "mae",
                "rmse",
                "wape"
            ]
        ].to_string(
            index=False,
            formatters={
                "mae": "{:.4f}".format,
                "rmse": "{:.4f}".format,
                "wape": "{:.2f}%".format
            }
        )
    )

    print("\n========== STORE RESULTS ==========")

    store_df = segment_df[
        segment_df["segment_type"] == "STORE"
    ]

    print(
        store_df[
            [
                "horizon_days",
                "segment",
                "records",
                "mae",
                "rmse",
                "wape"
            ]
        ].to_string(
            index=False,
            formatters={
                "mae": "{:.4f}".format,
                "rmse": "{:.4f}".format,
                "wape": "{:.2f}%".format
            }
        )
    )

    print("\n========== SAVED REPORTS ==========")
    print(f"Overall: {overall_path}")
    print(f"Segments: {segment_path}")

    print("\nFixed-origin experiment completed.")


if __name__ == "__main__":
    main()
