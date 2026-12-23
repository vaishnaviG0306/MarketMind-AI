from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "m5"

print("\n========== MARKETMIND AI ==========")
print("       SALES EXPLORATORY ANALYSIS")
print("===================================\n")

# Load sales data
sales = pd.read_csv(DATA_DIR / "sales_train_validation.csv")

# Identify daily sales columns
daily_columns = [col for col in sales.columns if col.startswith("d_")]

# Calculate total units sold for each product-store combination
sales["total_units_sold"] = sales[daily_columns].sum(axis=1)

# Calculate average daily sales
sales["average_daily_sales"] = sales["total_units_sold"] / len(daily_columns)

# 1. Product category analysis
print("\n1. PRODUCT CATEGORY DISTRIBUTION")
print(sales["cat_id"].value_counts())

print("\nTotal units sold by category:")
print(
    sales.groupby("cat_id")["total_units_sold"]
    .sum()
    .sort_values(ascending=False)
)

# 2. Department analysis
print("\n2. DEPARTMENT DISTRIBUTION")
print(sales["dept_id"].value_counts())

# 3. Store analysis
print("\n3. STORE-WISE TOTAL SALES")
print(
    sales.groupby("store_id")["total_units_sold"]
    .sum()
    .sort_values(ascending=False)
)

# 4. State analysis
print("\n4. STATE-WISE TOTAL SALES")
print(
    sales.groupby("state_id")["total_units_sold"]
    .sum()
    .sort_values(ascending=False)
)

# 5. Zero-sales analysis
zero_sales = (sales["total_units_sold"] == 0).sum()

print("\n5. ZERO-SALES ANALYSIS")
print("Product-store combinations:", len(sales))
print("Combinations with zero sales:", zero_sales)
print(
    "Zero-sales percentage:",
    round(zero_sales / len(sales) * 100, 2),
    "%"
)

# 6. Overall sales statistics
print("\n6. OVERALL SALES STATISTICS")
print("Total units sold:", sales["total_units_sold"].sum())
print("Average units per product-store per day:",
      round(sales["average_daily_sales"].mean(), 2))
print("Highest units sold by a product-store:",
      sales["total_units_sold"].max())

print("\n========== EDA COMPLETED ==========")
