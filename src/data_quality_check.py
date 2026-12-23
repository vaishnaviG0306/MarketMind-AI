from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "m5"

print("\n========== MARKETMIND AI ==========")
print("         DATA QUALITY AUDIT")
print("===================================\n")

# Load datasets
sales = pd.read_csv(DATA_DIR / "sales_train_validation.csv")
calendar = pd.read_csv(DATA_DIR / "calendar.csv")
prices = pd.read_csv(DATA_DIR / "sell_prices.csv")

# 1. Sales data quality
print("\n1. SALES DATA")
print("Total rows:", len(sales))
print("Missing values:", sales.isnull().sum().sum())
print("Duplicate product-store records:", sales.duplicated(subset=["id"]).sum())
print("Unique products:", sales["item_id"].nunique())
print("Unique stores:", sales["store_id"].nunique())
print("Unique states:", sales["state_id"].nunique())

# Identify daily sales columns
daily_columns = [col for col in sales.columns if col.startswith("d_")]
print("Number of daily sales columns:", len(daily_columns))

# 2. Calendar data quality
print("\n2. CALENDAR DATA")
print("Total rows:", len(calendar))
print("Missing values:", calendar.isnull().sum().sum())
print("Duplicate dates:", calendar["date"].duplicated().sum())
print("Date range:", calendar["date"].min(), "to", calendar["date"].max())
print("\nMissing values by calendar column:")
print(calendar.isnull().sum()[calendar.isnull().sum() > 0])

# 3. Selling price data quality
print("\n3. SELLING PRICE DATA")
print("Total rows:", len(prices))
print("Missing values:", prices.isnull().sum().sum())
print("Duplicate store-product-week records:",
      prices.duplicated(subset=["store_id", "item_id", "wm_yr_wk"]).sum())
print("Zero or negative prices:", (prices["sell_price"] <= 0).sum())
print("Minimum price:", prices["sell_price"].min())
print("Maximum price:", prices["sell_price"].max())

print("\n========== AUDIT COMPLETED ==========")
