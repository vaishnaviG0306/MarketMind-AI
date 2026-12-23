from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SALES_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "product_store_daily_parts_v1"
)

PRICE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sell_prices.parquet"
)

KEYS = ["store_id", "item_id", "wm_yr_wk"]

print("\n========== MARKETMIND AI ==========")
print(" FULL DATASET PRICE COVERAGE")
print("===================================\n")

# Load price keys once
prices = pd.read_parquet(
    PRICE_FILE,
    columns=KEYS
)

price_index = pd.MultiIndex.from_frame(prices[KEYS])

print(f"Price records: {len(prices):,}")
print(f"Unique price keys: {price_index.is_unique}")

sales_files = sorted(SALES_DIR.glob("*.parquet"))

total_records = 0
total_matched = 0
total_missing = 0
total_missing_zero_sales = 0
total_missing_positive_sales = 0

# Process one sales partition at a time
for number, file in enumerate(sales_files, start=1):

    sales = pd.read_parquet(file)

    sales_keys = pd.MultiIndex.from_frame(sales[KEYS])

    matched_mask = sales_keys.isin(price_index)
    missing_mask = ~matched_mask

    missing = sales.loc[missing_mask]

    matched_count = int(matched_mask.sum())
    missing_count = int(missing_mask.sum())

    missing_zero = int(
        (missing["units_sold"] == 0).sum()
    )

    missing_positive = int(
        (missing["units_sold"] > 0).sum()
    )

    total_records += len(sales)
    total_matched += matched_count
    total_missing += missing_count
    total_missing_zero_sales += missing_zero
    total_missing_positive_sales += missing_positive

    print(
        f"Partition {number}/{len(sales_files)}: "
        f"{file.name} | "
        f"Missing: {missing_count:,} | "
        f"Missing with positive sales: {missing_positive:,}"
    )

    del sales, sales_keys, missing

print("\n========== FINAL RESULTS ==========")

print(f"Total partitions: {len(sales_files)}")
print(f"Total sales records: {total_records:,}")
print(f"Matched price records: {total_matched:,}")
print(f"Missing price records: {total_missing:,}")

print(
    f"Price matching percentage: "
    f"{total_matched / total_records * 100:.2f}%"
)

print(
    f"Missing prices with zero sales: "
    f"{total_missing_zero_sales:,}"
)

print(
    f"Missing prices with positive sales: "
    f"{total_missing_positive_sales:,}"
)

print("\n========== VALIDATION COMPLETED ==========")