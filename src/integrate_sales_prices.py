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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sales_with_prices_v1"
)

KEYS = ["store_id", "item_id", "wm_yr_wk"]

print("\n========== MARKETMIND AI ==========")
print(" SALES AND PRICE INTEGRATION")
print("===================================\n")

# Load prices once instead of repeatedly reading the large file
prices = pd.read_parquet(PRICE_FILE)

if prices.duplicated(KEYS).any():
    raise ValueError("Duplicate price keys found.")

print(f"Loaded price records: {len(prices):,}")

sales_files = sorted(SALES_DIR.glob("*.parquet"))

total_sales = 0
total_output = 0
total_missing_prices = 0
total_missing_positive_sales = 0

for number, file in enumerate(sales_files, start=1):

    sales = pd.read_parquet(file)

    merged = sales.merge(
        prices,
        on=KEYS,
        how="left",
        validate="many_to_one"
    )

    if len(merged) != len(sales):
        raise ValueError(f"Row count changed in {file.name}")

    missing = merged["sell_price"].isna()

    missing_positive = (
        missing & (merged["units_sold"] > 0)
    ).sum()

    if missing_positive > 0:
        raise ValueError(
            f"Missing prices with positive sales in {file.name}"
        )

    output_file = OUTPUT_DIR / file.name

    merged.to_parquet(
        output_file,
        index=False,
        compression="snappy"
    )

    total_sales += len(sales)
    total_output += len(merged)
    total_missing_prices += int(missing.sum())
    total_missing_positive_sales += int(missing_positive)

    print(
        f"Partition {number}/{len(sales_files)} completed | "
        f"Rows: {len(merged):,} | "
        f"Missing prices: {missing.sum():,}"
    )

    del sales, merged

print("\n========== INTEGRATION COMPLETED ==========")
print(f"Partitions processed: {len(sales_files)}")
print(f"Original sales records: {total_sales:,}")
print(f"Integrated records: {total_output:,}")
print(f"Missing prices: {total_missing_prices:,}")
print(
    f"Missing prices with positive sales: "
    f"{total_missing_positive_sales:,}"
)
print(f"Output folder: {OUTPUT_DIR}")