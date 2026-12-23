from pathlib import Path
import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" INTEGRATED DATA INSPECTION")
print("===================================\n")

# Load only the first partition to save memory
DATA_DIR = Path("data/processed/sales_with_prices_v1")
FILE_PATH = DATA_DIR / "part_0001.parquet"

df = pd.read_parquet(FILE_PATH)

print("1. FILE INFORMATION")
print(f"File: {FILE_PATH}")
print(f"Total records: {len(df):,}")

print("\n2. COLUMN NAMES")
print(df.columns.tolist())

print("\n3. DATA TYPES")
print(df.dtypes)

print("\n4. FIRST FIVE RECORDS")
print(df.head())

print("\n5. LAST FIVE RECORDS")
print(df.tail())

print("\n6. DATE INFORMATION")
print(f"Start date: {df['date'].min()}")
print(f"End date: {df['date'].max()}")
print(f"Date data type: {df['date'].dtype}")
print(f"Dates sorted: {df['date'].is_monotonic_increasing}")

print("\n7. PRODUCT AND STORE INFORMATION")
print(f"Unique products: {df['item_id'].nunique():,}")
print(f"Unique stores: {df['store_id'].nunique():,}")
print(f"Unique product-store combinations: {df['id'].nunique():,}")

print("\n8. SALES INFORMATION")
print(f"Total units sold: {df['units_sold'].sum():,}")
print(f"Average daily units: {df['units_sold'].mean():.2f}")
print(f"Maximum daily units: {df['units_sold'].max():,}")
print(f"Minimum daily units: {df['units_sold'].min():,}")

print("\n9. PRICE INFORMATION")
print(f"Available prices: {df['sell_price'].notna().sum():,}")
print(f"Missing prices: {df['sell_price'].isna().sum():,}")
print(f"Average selling price: {df['sell_price'].mean():.2f}")

print("\n10. MISSING VALUES")
print(df.isnull().sum())

print("\n11. PRODUCT-DATE DUPLICATES")
print(
    "Duplicate records:",
    df.duplicated(subset=["id", "date"]).sum()
)

print("\n===================================")
print("INTEGRATED DATA INSPECTION COMPLETED")
print("===================================")