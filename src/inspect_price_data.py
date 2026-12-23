from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PRICE_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "m5"
    / "sell_prices.csv"
)

print("\n========== MARKETMIND AI ==========")
print(" SELLING PRICE DATA INSPECTION")
print("===================================\n")

# Inspect column names
columns = pd.read_csv(
    PRICE_FILE,
    nrows=0
).columns.tolist()

print("1. COLUMN NAMES")
print(columns)

# Read a small sample
sample = pd.read_csv(
    PRICE_FILE,
    nrows=5
)

print("\n2. SAMPLE RECORDS")
print(sample.to_string(index=False))

print("\n3. DATA TYPES")
print(sample.dtypes)

# Inspect price range using the complete dataset
price_stats = pd.read_csv(
    PRICE_FILE,
    usecols=["sell_price"]
)["sell_price"].describe()

print("\n4. SELLING PRICE STATISTICS")
print(price_stats)

print("\n========== INSPECTION COMPLETED ==========")