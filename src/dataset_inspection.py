from pathlib import Path
import pandas as pd

# Find the project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Location of our downloaded dataset
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "m5"

# Read the three important CSV files
sales = pd.read_csv(DATA_DIR / "sales_train_validation.csv")
calendar = pd.read_csv(DATA_DIR / "calendar.csv")
prices = pd.read_csv(DATA_DIR / "sell_prices.csv")

# Display basic dataset information
print("\n========== MARKETMIND AI ==========")
print("       DATASET INSPECTION")
print("===================================\n")

print("SALES DATA")
print("Rows and columns:", sales.shape)
print("\nFirst five records:")
print(sales.head())

print("\nCALENDAR DATA")
print("Rows and columns:", calendar.shape)
print("\nFirst five records:")
print(calendar.head())

print("\nSELLING PRICE DATA")
print("Rows and columns:", prices.shape)
print("\nFirst five records:")
print(prices.head())
