from pathlib import Path
import numpy as np
import pandas as pd


# ==========================================
# MARKETMIND AI
# BASELINE SEGMENT PERFORMANCE ANALYSIS
# ==========================================

print("\n========== MARKETMIND AI ==========")
print(" BASELINE SEGMENT PERFORMANCE ANALYSIS")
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


VALIDATION_START = 1886
VALIDATION_END = 1913


# Accumulate error statistics separately for categories and stores.
category_stats = {}
store_stats = {}


def update_group_stats(stats, group_name, actual, forecast):
    """Accumulate forecasting errors for one group."""

    errors = actual - forecast

    if group_name not in stats:
        stats[group_name] = {
            "records": 0,
            "absolute_error": 0.0,
            "squared_error": 0.0,
            "actual_sales": 0.0,
            "forecast_sales": 0.0,
        }

    stats[group_name]["records"] += len(actual)

    stats[group_name]["absolute_error"] += (
        np.abs(errors).sum()
    )

    stats[group_name]["squared_error"] += (
        np.square(errors).sum()
    )

    stats[group_name]["actual_sales"] += actual.sum()

    stats[group_name]["forecast_sales"] += forecast.sum()


def create_report(stats, group_column):
    """Calculate final metrics for each category or store."""

    rows = []

    for group_name, values in sorted(stats.items()):

        records = values["records"]
        absolute_error = values["absolute_error"]
        squared_error = values["squared_error"]
        actual_sales = values["actual_sales"]
        forecast_sales = values["forecast_sales"]

        mae = absolute_error / records

        rmse = np.sqrt(
            squared_error / records
        )

        wape = (
            absolute_error / actual_sales * 100
            if actual_sales > 0
            else np.nan
        )

        rows.append({
            group_column: group_name,
            "records": records,
            "MAE": mae,
            "RMSE": rmse,
            "WAPE_percent": wape,
            "actual_sales": actual_sales,
            "forecast_sales": forecast_sales,
        })

    return pd.DataFrame(rows)


# ==========================================
# PROCESS FEATURE PARTITIONS
# ==========================================

partition_files = sorted(
    FEATURES_DIR.glob("*.parquet")
)

if not partition_files:
    raise FileNotFoundError(
        f"No feature partitions found in {FEATURES_DIR}"
    )


print(f"Partitions found: {len(partition_files)}")
print("Forecast method: Previous week's sales (lag_7)")
print(
    f"Validation period: d_{VALIDATION_START} "
    f"to d_{VALIDATION_END}"
)

print("\nAnalyzing category and store performance...\n")


for index, file_path in enumerate(partition_files, start=1):

    df = pd.read_parquet(
        file_path,
        columns=[
            "d",
            "cat_id",
            "store_id",
            "units_sold",
            "lag_7",
        ]
    )

    day_number = (
        df["d"]
        .str.extract(r"d_(\d+)", expand=False)
        .astype(int)
    )

    validation_mask = day_number.between(
        VALIDATION_START,
        VALIDATION_END
    )

    validation = df.loc[validation_mask].dropna(
        subset=["lag_7"]
    )

    actual = validation["units_sold"].to_numpy(
        dtype=np.float64
    )

    forecast = validation["lag_7"].to_numpy(
        dtype=np.float64
    )

    # Analyze each product category.
    for category, group in validation.groupby("cat_id"):

        group_actual = group["units_sold"].to_numpy(
            dtype=np.float64
        )

        group_forecast = group["lag_7"].to_numpy(
            dtype=np.float64
        )

        update_group_stats(
            category_stats,
            category,
            group_actual,
            group_forecast
        )

    # Analyze each store.
    for store, group in validation.groupby("store_id"):

        group_actual = group["units_sold"].to_numpy(
            dtype=np.float64
        )

        group_forecast = group["lag_7"].to_numpy(
            dtype=np.float64
        )

        update_group_stats(
            store_stats,
            store,
            group_actual,
            group_forecast
        )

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
# CATEGORY-WISE REPORT
# ==========================================

category_report = create_report(
    category_stats,
    "category"
)

category_report = category_report.sort_values(
    "WAPE_percent"
)

category_file = (
    OUTPUT_DIR / "baseline_category_performance.csv"
)

category_report.to_csv(
    category_file,
    index=False
)


# ==========================================
# STORE-WISE REPORT
# ==========================================

store_report = create_report(
    store_stats,
    "store"
)

store_report = store_report.sort_values(
    "WAPE_percent"
)

store_file = (
    OUTPUT_DIR / "baseline_store_performance.csv"
)

store_report.to_csv(
    store_file,
    index=False
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== CATEGORY PERFORMANCE ==========")

print(
    category_report.to_string(
        index=False,
        formatters={
            "MAE": "{:.4f}".format,
            "RMSE": "{:.4f}".format,
            "WAPE_percent": "{:.2f}%".format,
        }
    )
)


print("\n========== STORE PERFORMANCE ==========")

print(
    store_report.to_string(
        index=False,
        formatters={
            "MAE": "{:.4f}".format,
            "RMSE": "{:.4f}".format,
            "WAPE_percent": "{:.2f}%".format,
        }
    )
)


# ==========================================
# IDENTIFY BEST AND HARDEST GROUPS
# ==========================================

best_category = category_report.iloc[0]
hardest_category = category_report.iloc[-1]

best_store = store_report.iloc[0]
hardest_store = store_report.iloc[-1]


print("\n========== KEY FINDINGS ==========")

print(
    f"Best forecasting category: "
    f"{best_category['category']} "
    f"({best_category['WAPE_percent']:.2f}% WAPE)"
)

print(
    f"Hardest forecasting category: "
    f"{hardest_category['category']} "
    f"({hardest_category['WAPE_percent']:.2f}% WAPE)"
)

print(
    f"Best forecasting store: "
    f"{best_store['store']} "
    f"({best_store['WAPE_percent']:.2f}% WAPE)"
)

print(
    f"Hardest forecasting store: "
    f"{hardest_store['store']} "
    f"({hardest_store['WAPE_percent']:.2f}% WAPE)"
)


print("\n========== SAVED REPORTS ==========")
print(category_file)
print(store_file)

print("\n===================================")
print("SEGMENT ANALYSIS COMPLETED")
print("===================================")