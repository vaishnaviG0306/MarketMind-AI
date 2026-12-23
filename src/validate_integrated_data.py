from pathlib import Path
import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" INTEGRATED DATA VALIDATION")
print("===================================\n")

# Folder containing integrated sales and price data
DATA_DIR = Path("data/processed/sales_with_prices_v1")

# Find all integrated Parquet files
files = sorted(DATA_DIR.glob("part_*.parquet"))

# Required columns
required_columns = {
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "date",
    "units_sold",
    "wm_yr_wk",
    "sell_price"
}

# Expected values from previous validation
EXPECTED_RECORDS = 58_327_370
EXPECTED_SALES = 65_695_409
EXPECTED_FILES = 122

# Initialize counters
total_records = 0
total_sales = 0
total_missing_prices = 0
missing_price_positive_sales = 0
duplicate_records = 0
invalid_columns = 0

print(f"Integrated files found: {len(files)}\n")

# Check each partition separately to save RAM
for index, file in enumerate(files, start=1):

    df = pd.read_parquet(file)

    # Count records
    total_records += len(df)

    # Calculate total units sold
    total_sales += int(df["units_sold"].sum())

    # Check required columns
    if not required_columns.issubset(df.columns):
        invalid_columns += 1

    # Count missing prices
    total_missing_prices += int(df["sell_price"].isna().sum())

    # Check missing prices where sales are positive
    missing_price_positive_sales += int(
        (
            df["sell_price"].isna()
            & (df["units_sold"] > 0)
        ).sum()
    )

    # Check duplicate product-date records
    duplicate_records += int(
        df.duplicated(subset=["id", "date"]).sum()
    )

    print(
        f"Checked {index}/{len(files)}: "
        f"{file.name}"
    )

    del df


# Display final results
print("\n========== FINAL RESULTS ==========")

print(f"Files found: {len(files)}")
print(f"Total records: {total_records:,}")
print(f"Total units sold: {total_sales:,}")
print(f"Missing prices: {total_missing_prices:,}")
print(
    "Missing prices with positive sales: "
    f"{missing_price_positive_sales:,}"
)
print(f"Duplicate product-date records: {duplicate_records:,}")
print(f"Files with missing required columns: {invalid_columns}")


# Validation checks
print("\n========== VALIDATION CHECKS ==========")

checks = {
    "All 122 files found": len(files) == EXPECTED_FILES,
    "Record count matches": total_records == EXPECTED_RECORDS,
    "Sales total matches original": total_sales == EXPECTED_SALES,
    "No missing price with positive sales":
        missing_price_positive_sales == 0,
    "No duplicate product-date records":
        duplicate_records == 0,
    "Required columns present": invalid_columns == 0,
}

for name, passed in checks.items():
    status = "PASS" if passed else "FAIL"
    print(f"{status}: {name}")


# Final status
print("\n===================================")

if all(checks.values()):
    print("ALL CHECKS PASSED")
else:
    print("SOME CHECKS FAILED")

print("===================================")