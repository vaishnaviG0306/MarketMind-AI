from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "m5"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
sales = pd.read_csv(DATA_DIR / "sales_train_validation.csv")
calendar = pd.read_csv(DATA_DIR / "calendar.csv")

daily_columns = sorted(
    [col for col in sales.columns if col.startswith("d_")],
    key=lambda col: int(col.split("_")[1])
)

# Calculate total sales by category
category_sales = (
    sales.groupby("cat_id")[daily_columns]
    .sum()
    .sum(axis=1)
    .sort_values(ascending=False)
)

# Calculate total sales by store
store_sales = (
    sales.groupby("store_id")[daily_columns]
    .sum()
    .sum(axis=1)
    .sort_values(ascending=False)
)

# Calculate total sales for each day
daily_sales = sales[daily_columns].sum(axis=0).values

dates = pd.to_datetime(
    calendar["date"].iloc[:len(daily_columns)]
)

daily_trend = pd.Series(daily_sales, index=dates)

# Chart 1: Category sales
plt.figure(figsize=(9, 5))
category_sales.plot(kind="bar")
plt.title("Total Sales by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Units Sold")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "category_sales.png", dpi=150)
plt.close()

# Chart 2: Store sales
plt.figure(figsize=(10, 5))
store_sales.plot(kind="bar")
plt.title("Total Sales by Store")
plt.xlabel("Store")
plt.ylabel("Units Sold")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "store_sales.png", dpi=150)
plt.close()

# Chart 3: Daily sales trend
plt.figure(figsize=(12, 5))
daily_trend.plot(alpha=0.35, label="Daily sales")
daily_trend.rolling(28).mean().plot(
    linewidth=2, label="28-day moving average"
)
plt.title("Historical Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "daily_sales_trend.png", dpi=150)
plt.close()

print("\n========== VISUALIZATION COMPLETED ==========")
print("Charts saved in:", OUTPUT_DIR)
print("\nGenerated files:")
for file in OUTPUT_DIR.glob("*.png"):
    print(file.name)
