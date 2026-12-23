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

print("\n========== MARKETMIND AI ==========")
print(" SALES AND PRICE JOIN TEST")
print("===================================\n")

# Read one sales partition
sales_files = sorted(SALES_DIR.glob("*.parquet"))

if not sales_files:
    raise FileNotFoundError("No sales Parquet partitions found.")

sales = pd.read_parquet(sales_files[0])

print("1. SALES PARTITION")
print(f"File: {sales_files[0].name}")
print(f"Rows: {len(sales):,}")

# Read prepared price data
prices = pd.read_parquet(PRICE_FILE)

print("\n2. PRICE DATA")
print(f"Rows: {len(prices):,}")

# Merge sales with prices
merged = sales.merge(
    prices,
    on=["store_id", "item_id", "wm_yr_wk"],
    how="left",
    validate="many_to_one"
)

print("\n3. JOIN RESULTS")
print(f"Sales rows before join: {len(sales):,}")
print(f"Rows after join: {len(merged):,}")

# Check price matches
matched = merged["sell_price"].notna().sum()
unmatched = merged["sell_price"].isna().sum()

print(f"Rows with matched prices: {matched:,}")
print(f"Rows without matched prices: {unmatched:,}")

print("\n4. MATCHING PERCENTAGE")
print(f"{matched / len(merged) * 100:.2f}%")

print("\n5. SAMPLE JOINED RECORDS")
print(
    merged[
        ["date", "item_id", "store_id", "units_sold", "sell_price"]
    ].head(10).to_string(index=False)
)

print("\n========== JOIN TEST COMPLETED ==========")