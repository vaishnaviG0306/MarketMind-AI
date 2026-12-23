from pathlib import Path
import numpy as np
import pandas as pd


# ==========================================
# MARKETMIND AI
# SEASONAL NAIVE BASELINE FORECASTING
# ==========================================

print("\n========== MARKETMIND AI ==========")
print(" SEASONAL NAIVE BASELINE FORECASTING")
print("===================================\n")


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURES_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sales_features_v1"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "generated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "baseline_forecast_metrics.csv"


# Validation period
VALIDATION_START = 1886
VALIDATION_END = 1913


# Columns required for forecasting
REQUIRED_COLUMNS = [
    "d",
    "cat_id",
    "units_sold",
    "lag_7",
]


# Overall metric accumulators
total_records = 0
absolute_error_sum = 0.0
squared_error_sum = 0.0
actual_sales_sum = 0.0
forecast_sales_sum = 0.0
error_sum = 0.0


# Find all feature partitions
partition_files = sorted(FEATURES_DIR.glob("*.parquet"))

if not partition_files:
    raise FileNotFoundError(
        f"No Parquet files found in: {FEATURES_DIR}"
    )


print(f"Feature partitions found: {len(partition_files)}")
print(
    f"Validation period: d_{VALIDATION_START} "
    f"to d_{VALIDATION_END}"
)

print("\nStarting baseline evaluation...\n")


# Process one partition at a time to control RAM usage
for index, file_path in enumerate(partition_files, start=1):

    df = pd.read_parquet(
        file_path,
        columns=REQUIRED_COLUMNS
    )

    # Extract numeric day from d_1886, d_1887, etc.
    day_number = (
        df["d"]
        .str.extract(r"d_(\d+)", expand=False)
        .astype(int)
    )

    # Select only validation records
    validation_mask = day_number.between(
        VALIDATION_START,
        VALIDATION_END
    )

    validation = df.loc[validation_mask]

    # Remove records where the previous week's sales
    # are unavailable
    validation = validation.dropna(subset=["lag_7"])

    # Actual sales
    actual = validation["units_sold"].to_numpy(
        dtype=np.float64
    )

    # Prediction = sales from seven days earlier
    forecast = validation["lag_7"].to_numpy(
        dtype=np.float64
    )

    # Calculate prediction errors
    errors = actual - forecast

    # Update overall metrics
    total_records += len(actual)

    absolute_error_sum += np.abs(errors).sum()
    squared_error_sum += np.square(errors).sum()

    actual_sales_sum += actual.sum()
    forecast_sales_sum += forecast.sum()

    error_sum += errors.sum()

    if index == 1 or index == len(partition_files) or index % 20 == 0:
        print(
            f"Processed {index}/{len(partition_files)}: "
            f"{file_path.name}"
        )


# ==========================================
# CALCULATE FINAL METRICS
# ==========================================

if total_records == 0:
    raise ValueError("No validation records were evaluated.")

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

print("\n========== BASELINE RESULTS ==========")

print(f"Forecasting method: Previous week's sales")
print(f"Validation records: {total_records:,}")

print("\nFORECASTING ACCURACY")

print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"WAPE: {wape:.2f}%")

print("\nADDITIONAL INFORMATION")

print(f"Actual total sales:   {actual_sales_sum:,.0f}")
print(f"Forecast total sales: {forecast_sales_sum:,.0f}")
print(f"Mean bias:            {mean_bias:.4f}")


# ==========================================
# SAVE RESULTS
# ==========================================

results = pd.DataFrame([
    {
        "model": "Seasonal Naive (lag_7)",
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

results.to_csv(OUTPUT_FILE, index=False)

print("\nRESULT FILE")
print(OUTPUT_FILE)

print("\n======================================")
print("BASELINE FORECASTING COMPLETED")
print("======================================")