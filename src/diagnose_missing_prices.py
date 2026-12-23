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
print(" MISSING PRICE DIAGNOSTICS")
print("===================================\n")

# Load the same sales partition
sales_files = sorted(SALES_DIR.glob("*.parquet"))
sales = pd.read_parquet(sales_files[0])

# Load prices and join
prices = pd.read_parquet(PRICE_FILE)

merged = sales.merge(
    prices,
    on=["store_id", "item_id", "wm_yr_wk"],
    how="left",
    validate="many_to_one"
)

# Separate matched and unmatched records
missing = merged[merged["sell_price"].isna()].copy()

print("1. OVERALL MISSING PRICE SUMMARY")
print(f"Total missing-price records: {len(missing):,}")
print(
    f"Missing prices with zero sales: "
    f"{(missing['units_sold'] == 0).sum():,}"
)
print(
    f"Missing prices with positive sales: "
    f"{(missing['units_sold'] > 0).sum():,}"
)

print("\n2. MISSING PRICES BY DATE")
print(
    missing.groupby("date").agg(
        missing_records=("item_id", "size"),
        units_sold=("units_sold", "sum")
    ).head(15).to_string()
)

print("\n3. MISSING PRICE DATE RANGE")
print(f"First missing date: {missing['date'].min()}")
print(f"Last missing date: {missing['date'].max()}")

print("\n4. PRODUCTS WITH MOST MISSING PRICES")
print(
    missing.groupby("item_id").agg(
        missing_records=("date", "size"),
        units_sold=("units_sold", "sum")
    )
    .sort_values("missing_records", ascending=False)
    .head(10)
    .to_string()
)

print("\n5. EXAMPLES WITH POSITIVE SALES BUT NO PRICE")
positive_missing = missing[missing["units_sold"] > 0]

if not positive_missing.empty:
    print(
        positive_missing[
            ["date", "item_id", "store_id", "wm_yr_wk", "units_sold"]
        ].head(10).to_string(index=False)
    )
else:
    print("No positive-sales records have missing prices.")

print("\n========== DIAGNOSTICS COMPLETED ==========")