
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "reports" / "generated"

MODELS = {
    "Moving Average": "fixed_origin_moving_average",
    "Seasonal Naive": "fixed_origin_seasonal_naive",
    "Random Forest V2": "fixed_origin_random_forest_v2",
    "XGBoost": "fixed_origin_xgboost",
}

CATEGORIES = ["FOODS", "HOUSEHOLD", "HOBBIES"]


def standardize_overall(model_name, prefix):

    df = pd.read_csv(
        REPORT_DIR / f"{prefix}_metrics.csv"
    )

    # Seasonal Naive uses different column names.
    if model_name == "Seasonal Naive":
        df = df.rename(
            columns={
                "horizon": "horizon_days",
                "actual_units": "actual_sales",
                "forecast_units": "forecast_sales",
            }
        )

    # Other reports may contain several segments.
    if "segment" in df.columns:
        df = df[df["segment"] == "ALL"].copy()

    # Moving Average and Seasonal Naive do not have ALL labels.
    df["segment_type"] = "OVERALL"
    df["segment"] = "ALL"
    df["model"] = model_name

    return df[
        [
            "horizon_days",
            "segment_type",
            "segment",
            "records",
            "mae",
            "rmse",
            "wape",
            "actual_sales",
            "forecast_sales",
            "model",
        ]
    ]


def aggregate_seasonal_segments():

    path = REPORT_DIR / "fixed_origin_seasonal_naive_segments.csv"
    df = pd.read_csv(path)

    df = df.rename(columns={"horizon": "horizon_days"})

    # Reconstruct absolute error from WAPE and actual sales.
    # When actual sales are zero, absolute error equals
    # the absolute forecast, assuming nonnegative sales.
    df["absolute_error"] = np.where(
        df["actual_units"] > 0,
        df["wape"] * df["actual_units"] / 100,
        df["forecast_units"].abs(),
    )

    # Missing WAPE with positive actual sales is unexpected.
    invalid = (
        df["wape"].isna()
        & (df["actual_units"] > 0)
    )

    if invalid.any():
        raise ValueError(
            "Seasonal Naive has missing WAPE with positive actual sales."
        )

    # Calculate category and store aggregates separately.
    outputs = []

    for segment_type, column in [
        ("CATEGORY", "category"),
        ("STORE", "store"),
    ]:

        grouped = df.groupby(
            ["horizon_days", column],
            dropna=False,
        )

        result = grouped.agg(
            records=("records", "sum"),
            absolute_error=("absolute_error", "sum"),
            actual_sales=("actual_units", "sum"),
            forecast_sales=("forecast_units", "sum"),
            mae_sum=("mae", lambda x: 0),
        ).reset_index()

        # Weighted MAE and RMSE from the individual series.
        weighted_mae = grouped.apply(
            lambda g: (g["mae"] * g["records"]).sum()
            / g["records"].sum(),
            include_groups=False,
        ).reset_index(name="mae")

        weighted_rmse = grouped.apply(
            lambda g: np.sqrt(
                (g["rmse"] ** 2 * g["records"]).sum()
                / g["records"].sum()
            ),
            include_groups=False,
        ).reset_index(name="rmse")

        result = result.merge(
            weighted_mae,
            on=["horizon_days", column],
        )

        result = result.merge(
            weighted_rmse,
            on=["horizon_days", column],
        )

        result["wape"] = (
            result["absolute_error"]
            / result["actual_sales"]
            * 100
        )

        result["segment_type"] = segment_type
        result["segment"] = result[column]
        result["model"] = "Seasonal Naive"

        outputs.append(result)

    return pd.concat(outputs, ignore_index=True)


def load_segments(model_name, prefix):

    if model_name == "Seasonal Naive":
        return aggregate_seasonal_segments()

    df = pd.read_csv(
        REPORT_DIR / f"{prefix}_segments.csv"
    )

    # Moving Average already contains category and store labels.
    if model_name == "Moving Average":
        pass

    # RF and XGBoost do not store segment_type.
    else:
        df["segment_type"] = np.where(
            df["segment"].isin(CATEGORIES),
            "CATEGORY",
            "STORE",
        )

    df["model"] = model_name

    return df[
        [
            "horizon_days",
            "segment_type",
            "segment",
            "records",
            "mae",
            "rmse",
            "wape",
            "actual_sales",
            "forecast_sales",
            "model",
        ]
    ]


def main():

    print("\n========================================")
    print(" MARKETMIND AI")
    print(" STANDARDIZED FIXED-ORIGIN COMPARISON")
    print("========================================")

    overall_frames = []
    segment_frames = []

    for model_name, prefix in MODELS.items():

        overall_frames.append(
            standardize_overall(model_name, prefix)
        )

        segment_frames.append(
            load_segments(model_name, prefix)
        )

        print(f"Standardized: {model_name}")

    overall = pd.concat(
        overall_frames,
        ignore_index=True,
    )

    segments = pd.concat(
        segment_frames,
        ignore_index=True,
    )

    # Rank overall models by horizon.
    overall["wape_rank"] = (
        overall.groupby("horizon_days")["wape"]
        .rank(method="min")
        .astype("Int64")
    )

    # Rank only comparable model/segment combinations.
    segments["wape_rank"] = (
        segments.groupby(
            ["horizon_days", "segment_type", "segment"]
        )["wape"]
        .rank(method="min")
        .astype("Int64")
    )

    print("\n========== OVERALL LEADERBOARD ==========\n")

    print(
        overall.sort_values(
            ["horizon_days", "wape"]
        )[
            [
                "horizon_days",
                "model",
                "mae",
                "rmse",
                "wape",
                "wape_rank",
            ]
        ].to_string(index=False)
    )

    print("\n========== OVERALL WINNERS ==========\n")

    winners = (
        overall.sort_values("wape")
        .groupby("horizon_days")
        .first()
        .reset_index()
    )

    print(
        winners[
            ["horizon_days", "model", "wape"]
        ].to_string(index=False)
    )

    print("\n========== SEGMENT WINNERS ==========\n")

    segment_winners = (
        segments.sort_values("wape")
        .groupby(
            ["horizon_days", "segment_type", "segment"]
        )
        .first()
        .reset_index()
    )

    print(
        segment_winners[
            [
                "horizon_days",
                "segment_type",
                "segment",
                "model",
                "wape",
            ]
        ].to_string(index=False)
    )

    print("\n========== MODEL COVERAGE ==========\n")

    coverage = (
        segments.groupby(
            ["model", "segment_type"]
        )["segment"]
        .nunique()
        .reset_index(name="segments_available")
    )

    print(coverage.to_string(index=False))

    # Save standardized reports.
    overall_path = (
        REPORT_DIR / "fixed_origin_model_comparison.csv"
    )

    segment_path = (
        REPORT_DIR / "fixed_origin_segment_comparison.csv"
    )

    overall.to_csv(overall_path, index=False)
    segments.to_csv(segment_path, index=False)

    print("\n========== SAVED REPORTS ==========")
    print(f"\nOverall: {overall_path}")
    print(f"Segments: {segment_path}")

    print("\nStandardized comparison completed.")


if __name__ == "__main__":
    main()
