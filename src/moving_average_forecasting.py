
from pathlib import Path
import numpy as np
import pandas as pd


# ==========================================
# MARKETMIND AI
# 7-DAY MOVING AVERAGE FORECASTING
# ==========================================

print("\n========== MARKETMIND AI ==========")
print(" 7-DAY MOVING AVERAGE FORECASTING")
print("===================================\n")


PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURES_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sales_features_v1"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "generated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_DIR / "moving_average_forecast_metrics.csv"
)


# Validation period
VALIDATION_START = 1886
VALIDATION_END = 1913


# Overall metric accumulators
total_records = 0
absolute_error_sum = 0.0
squared_error_sum = 0.0
actual_sales_sum = 0.0
forecast_sales_sum = 0.0
error_sum = 0.0


# Find all feature partitions
partition_files = sorted(
    FEATURES_DIR.glob("*.parquet")
)

if not partition_files:
    raise FileNotFoundError(
        f"No Parquet files found in: {FEATURES_DIR}"
    )


print(f"Feature partitions found: {len(partition_files)}")
print(
    f"Validation period: d_{VALIDATION_START} "
    f"to d_{VALIDATION_END}"
)

print("Forecasting method: Previous 7-day average")
print("\nStarting evaluation...\n")


# Process one partition at a time
for index, file_path in enumerate(
    partition_files,
    start=1
):

    df = pd.read_parquet(
        file_path,
        columns=[
            "d",
            "units_sold",
            "rolling_mean_7",
        ]
    )

    # Extract numeric day from d_1886, d_1887, etc.
    day_number = (
        df["d"]
        .str.extract(r"d_(\d+)", expand=False)
        .astype(int)
    )

    # Select validation records
    validation_mask = day_number.between(
        VALIDATION_START,
        VALIDATION_END
    )

    validation = df.loc[validation_mask]

    # Exclude records where the previous seven-day
    # average is unavailable
    validation = validation.dropna(
        subset=["rolling_mean_7"]
    )

    # Actual sales
    actual = validation["units_sold"].to_numpy(
        dtype=np.float64
    )

    # Forecast = average sales of previous seven days
    forecast = validation["rolling_mean_7"].to_numpy(
        dtype=np.float64
    )

    # Calculate errors
    errors = actual - forecast

    # Accumulate metrics
    total_records += len(actual)

    absolute_error_sum += np.abs(errors).sum()

    squared_error_sum += np.square(errors).sum()

    actual_sales_sum += actual.sum()

    forecast_sales_sum += forecast.sum()

    error_sum += errors.sum()

    if (
        index == 1
        or index == len(partition_files)
        or index % 20 == 0
    ):
        print(
            f"Processed {index}/{len(partition_files)}: "
            f"{file_path.name}"
        )


# ==========================================
# CALCULATE FINAL METRICS
# ==========================================

if total_records == 0:
    raise ValueError(
        "No validation records were evaluated."
    )

mae = absolute_error_sum / total_records

rmse = np.sqrt(
    squared_error_sum / total_records
)

wape = (
    absolute_error_sum / actual_sales_sum * 100
    if actual_sales_sum != 0
    else np.nan
)

mean_bias = error_sum / total_records


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== MOVING AVERAGE RESULTS ==========")

print("Forecasting method: Previous 7-day average")

print(f"Validation records: {total_records:,}")

print("\nFORECASTING ACCURACY")

print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"WAPE: {wape:.2f}%")

print("\nADDITIONAL INFORMATION")

print(f"Actual total sales:   {actual_sales_sum:,.2f}")
print(f"Forecast total sales: {forecast_sales_sum:,.2f}")
print(f"Mean bias:            {mean_bias:.4f}")


# ==========================================
# SAVE RESULTS
# ==========================================

results = pd.DataFrame([
    {
        "model": "7-Day Moving Average",
        "validation_start": f"d_{VALIDATION_START}",
        "validation_end": f"d_{VALIDATION_END}",
        "records_evaluated": total_records,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_percent": wape,
        "actual_total_sales": actual_sales_sum,
        "forecast_total_sales": forecast_sales_sum,
        "mean_bias": mean_bias,
    }
])

results.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nRESULT FILE")
print(OUTPUT_FILE)

print("\n============================================")
print("MOVING AVERAGE FORECASTING COMPLETED")
print("============================================")
