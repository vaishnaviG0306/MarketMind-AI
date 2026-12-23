
from pathlib import Path

import numpy as np
import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" HOBBIES AND CA_4 DEMAND DIAGNOSTICS")
print("===================================\n")

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed" / "sales_features_v1"
OUTPUT_DIR = ROOT / "reports" / "generated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = 1885

SUMMARY_FILE = OUTPUT_DIR / "demand_pattern_summary.csv"
DETAIL_FILE = OUTPUT_DIR / "hobbies_ca4_product_diagnostics.csv"

partition_files = sorted(DATA_DIR.glob("part_*.parquet"))

if not partition_files:
    raise FileNotFoundError("No feature partitions found.")

all_series = []

print("1. ANALYZING HISTORICAL SALES")
print("Training period: d_1 to d_1885")
print("Partitions found:", len(partition_files))

for index, file_path in enumerate(partition_files, start=1):

    df = pd.read_parquet(
        file_path,
        columns=[
            "id",
            "cat_id",
            "store_id",
            "d",
            "units_sold",
        ]
    )

    # Use only the training period.
    day_number = df["d"].str.extract(r"(\d+)")[0].astype(int)
    df = df.loc[day_number <= TRAIN_END].copy()

    # Count total days, zero-sales days and total sales per series.
    grouped = df.groupby("id", sort=False)

    basic = grouped.agg(
        category=("cat_id", "first"),
        store=("store_id", "first"),
        total_days=("units_sold", "size"),
        zero_days=("units_sold", lambda x: (x == 0).sum()),
        total_units=("units_sold", "sum"),
    )

    # Calculate statistics only for days with positive sales.
    positive = df.loc[df["units_sold"] > 0]

    positive_stats = positive.groupby("id")["units_sold"].agg(
        nonzero_days="count",
        positive_mean="mean",
        positive_std=lambda x: x.std(ddof=0),
    )

    result = basic.join(positive_stats)

    result["nonzero_days"] = (
        result["nonzero_days"].fillna(0).astype(int)
    )

    result["positive_mean"] = result["positive_mean"].fillna(0)
    result["positive_std"] = result["positive_std"].fillna(0)

    # Average time between days with sales.
    result["adi"] = (
        result["total_days"] /
        result["nonzero_days"].replace(0, np.nan)
    )

    # Variation in the quantity sold on days with positive sales.
    result["cv_squared"] = np.where(
        result["positive_mean"] > 0,
        (result["positive_std"] / result["positive_mean"]) ** 2,
        np.nan
    )

    result["zero_day_percent"] = (
        result["zero_days"] / result["total_days"] * 100
    )

    result["average_daily_sales"] = (
        result["total_units"] / result["total_days"]
    )

    all_series.append(result.reset_index())

    if index % 20 == 0:
        print(f"Processed {index}/{len(partition_files)} partitions")

# Combine the small per-series summaries.
series_data = pd.concat(all_series, ignore_index=True)

print("\n2. CLASSIFYING PRODUCT DEMAND PATTERNS")

# Standard ADI and CV-squared classification thresholds.
conditions = [
    (series_data["adi"] < 1.32) &
    (series_data["cv_squared"] < 0.49),

    (series_data["adi"] < 1.32) &
    (series_data["cv_squared"] >= 0.49),

    (series_data["adi"] >= 1.32) &
    (series_data["cv_squared"] < 0.49),

    (series_data["adi"] >= 1.32) &
    (series_data["cv_squared"] >= 0.49),
]

labels = [
    "Smooth",
    "Erratic",
    "Intermittent",
    "Lumpy",
]

series_data["demand_pattern"] = np.select(
    conditions,
    labels,
    default="Unclassified"
)


def summarize_segment(data, segment_name):

    pattern_counts = (
        data["demand_pattern"]
        .value_counts(normalize=True) * 100
    )

    return {
        "segment": segment_name,
        "product_store_series": len(data),
        "zero_sales_days_percent": (
            data["zero_days"].sum() /
            data["total_days"].sum() * 100
        ),
        "average_daily_sales": (
            data["total_units"].sum() /
            data["total_days"].sum()
        ),
        "median_adi": data["adi"].median(),
        "median_cv_squared": data["cv_squared"].median(),
        "smooth_percent": pattern_counts.get("Smooth", 0),
        "erratic_percent": pattern_counts.get("Erratic", 0),
        "intermittent_percent": pattern_counts.get("Intermittent", 0),
        "lumpy_percent": pattern_counts.get("Lumpy", 0),
    }


# Compare HOBBIES with all other categories.
hobbies = series_data[
    series_data["category"] == "HOBBIES"
]

other_categories = series_data[
    series_data["category"] != "HOBBIES"
]

# Compare CA_4 with all other stores.
ca4 = series_data[
    series_data["store"] == "CA_4"
]

other_stores = series_data[
    series_data["store"] != "CA_4"
]

summary_rows = [
    summarize_segment(hobbies, "HOBBIES"),
    summarize_segment(other_categories, "OTHER_CATEGORIES"),
    summarize_segment(ca4, "CA_4"),
    summarize_segment(other_stores, "OTHER_STORES"),
]

summary = pd.DataFrame(summary_rows)

print("\n========== DEMAND PATTERN COMPARISON ==========")
print(summary.round(3).to_string(index=False))

# Save product-level details for the two areas of interest.
details = series_data[
    (series_data["category"] == "HOBBIES") |
    (series_data["store"] == "CA_4")
].copy()

details.to_csv(DETAIL_FILE, index=False)
summary.to_csv(SUMMARY_FILE, index=False)

# Display the most intermittent and variable products.
print("\n========== TOP 10 HOBBIES PRODUCTS BY ADI ==========")

print(
    hobbies.sort_values("adi", ascending=False)[
        ["id", "store", "total_units", "zero_day_percent",
         "adi", "cv_squared", "demand_pattern"]
    ].head(10).round(3).to_string(index=False)
)

print("\n========== TOP 10 CA_4 PRODUCTS BY ADI ==========")

print(
    ca4.sort_values("adi", ascending=False)[
        ["id", "category", "total_units", "zero_day_percent",
         "adi", "cv_squared", "demand_pattern"]
    ].head(10).round(3).to_string(index=False)
)

print("\n========== SAVED REPORTS ==========")
print("Summary:", SUMMARY_FILE)
print("Product details:", DETAIL_FILE)

print("\nDemand pattern diagnostics completed.")
