from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"
REPORT_DIR = ROOT / "reports" / "generated"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = 1885
VALIDATION_START = 1886
VALIDATION_END = 1913

HORIZONS = [7, 14, 28]
SEASON_LENGTH = 7

metric_rows = []
segment_rows = []


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    actual_total = np.sum(np.abs(actual))

    if actual_total == 0:
        wape = np.nan
    else:
        wape = np.sum(np.abs(errors)) / actual_total * 100

    return {
        "records": len(actual),
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "actual_units": np.sum(actual),
        "forecast_units": np.sum(predicted),
        "mean_bias": np.mean(predicted - actual),
    }


def main():
    print("\n========== MARKETMIND AI ==========")
    print(" FIXED-ORIGIN SEASONAL NAIVE")
    print("===================================")

    partitions = sorted(FEATURE_DIR.glob("*.parquet"))

    if not partitions:
        raise FileNotFoundError(
            f"No Parquet files found in {FEATURE_DIR}"
        )

    print(f"\nPartitions found: {len(partitions)}")
    print(f"Training ends at: d_{TRAIN_END}")
    print(
        f"Validation period: "
        f"d_{VALIDATION_START} to d_{VALIDATION_END}"
    )
    print(f"Forecast horizons: {HORIZONS}")

    for partition_number, file_path in enumerate(partitions, start=1):

        df = pd.read_parquet(file_path)

        required_columns = [
            "id",
            "d",
            "units_sold",
            "cat_id",
            "store_id",
        ]

        missing_columns = [
            col for col in required_columns if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {file_path.name}: {missing_columns}"
            )

        df["d_num"] = (
            df["d"]
            .str.replace("d_", "", regex=False)
            .astype(int)
        )

        df = df.sort_values(["id", "d_num"])

        for series_id, group in df.groupby("id", sort=False):

            train = group[group["d_num"] <= TRAIN_END]
            validation = group[
                (group["d_num"] >= VALIDATION_START)
                & (group["d_num"] <= VALIDATION_END)
            ]

            if len(train) < SEASON_LENGTH:
                continue

            if len(validation) < max(HORIZONS):
                continue

            # Last seven observed training days.
            last_week = train["units_sold"].tail(SEASON_LENGTH).to_numpy(
                dtype=float
            )

            # Repeat the same weekly pattern for 28 days.
            forecast_28 = np.tile(last_week, 4)

            category = group["cat_id"].iloc[0]
            store = group["store_id"].iloc[0]

            actual_28 = validation["units_sold"].to_numpy(dtype=float)

            for horizon in HORIZONS:

                actual = actual_28[:horizon]
                predicted = forecast_28[:horizon]

                metrics = calculate_metrics(actual, predicted)

                metric_rows.append({
                    "horizon": horizon,
                    **metrics,
                })

                segment_rows.append({
                    "horizon": horizon,
                    "category": category,
                    "store": store,
                    **metrics,
                })

        print(
            f"Processed {partition_number}/{len(partitions)}: "
            f"{file_path.name}"
        )

    metrics_df = pd.DataFrame(metric_rows)
    segments_df = pd.DataFrame(segment_rows)

    if metrics_df.empty:
        raise RuntimeError("No forecast results were generated.")

    # Overall metrics across all product-store series.


    # Recalculate pooled metrics using segment-level totals and
    # weighted absolute-error components.
    # Store per-series metrics above are useful for diagnostics,
    # but pooled WAPE is calculated from total absolute error.
    pooled_rows = []

    for horizon in HORIZONS:
        total_records = 0
        total_actual = 0.0
        total_forecast = 0.0
        total_absolute_error = 0.0
        total_squared_error = 0.0
        total_bias = 0.0

        for file_path in partitions:
            df = pd.read_parquet(file_path)

            df["d_num"] = (
                df["d"]
                .str.replace("d_", "", regex=False)
                .astype(int)
            )

            for _, group in df.groupby("id", sort=False):
                train = group[group["d_num"] <= TRAIN_END]
                validation = group[
                    (group["d_num"] >= VALIDATION_START)
                    & (group["d_num"] <= VALIDATION_END)
                ]

                if len(train) < SEASON_LENGTH or len(validation) < 28:
                    continue

                last_week = train["units_sold"].tail(7).to_numpy(
                    dtype=float
                )
                predicted = np.tile(last_week, 4)[:horizon]
                actual = validation["units_sold"].to_numpy(
                    dtype=float
                )[:horizon]

                errors = actual - predicted

                total_records += len(actual)
                total_actual += np.sum(actual)
                total_forecast += np.sum(predicted)
                total_absolute_error += np.sum(np.abs(errors))
                total_squared_error += np.sum(errors ** 2)
                total_bias += np.sum(predicted - actual)

        pooled_rows.append({
            "horizon": horizon,
            "records": total_records,
            "mae": total_absolute_error / total_records,
            "rmse": np.sqrt(total_squared_error / total_records),
            "wape": (
                total_absolute_error / total_actual * 100
                if total_actual else np.nan
            ),
            "actual_units": total_actual,
            "forecast_units": total_forecast,
            "mean_bias": total_bias / total_records,
        })

    overall_df = pd.DataFrame(pooled_rows)

    overall_path = (
        REPORT_DIR / "fixed_origin_seasonal_naive_metrics.csv"
    )

    segment_path = (
        REPORT_DIR / "fixed_origin_seasonal_naive_segments.csv"
    )

    overall_df.to_csv(overall_path, index=False)
    segments_df.to_csv(segment_path, index=False)

    print("\n========== OVERALL RESULTS ==========")
    print(overall_df.round(4).to_string(index=False))

    print("\n========== CATEGORY RESULTS ==========")

    category_summary = (
        segments_df.groupby(["horizon", "category"])
        .apply(
            lambda group: pd.Series({
                "records": group["records"].sum(),
                "actual_units": group["actual_units"].sum(),
                "forecast_units": group["forecast_units"].sum(),
                "wape": (
                    (
                        group["wape"] / 100
                        * group["actual_units"]
                    ).sum()
                    / group["actual_units"].sum()
                    * 100
                    if group["actual_units"].sum() else np.nan
                ),
            })
        )
        .reset_index()
    )

    print(category_summary.round(4).to_string(index=False))

    print("\n========== STORE RESULTS ==========")

    store_summary = (
        segments_df.groupby(["horizon", "store"])
        .apply(
            lambda group: pd.Series({
                "records": group["records"].sum(),
                "actual_units": group["actual_units"].sum(),
                "forecast_units": group["forecast_units"].sum(),
                "wape": (
                    (
                        group["wape"] / 100
                        * group["actual_units"]
                    ).sum()
                    / group["actual_units"].sum()
                    * 100
                    if group["actual_units"].sum() else np.nan
                ),
            })
        )
        .reset_index()
    )

    print(store_summary.round(4).to_string(index=False))

    print("\n========== SAVED REPORTS ==========")
    print(overall_path)
    print(segment_path)

    print("\nFixed-origin seasonal naive experiment completed.")


if __name__ == "__main__":
    main()
