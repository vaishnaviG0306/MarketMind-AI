from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "m5"

sales_file = DATA_DIR / "sales_train_validation.csv"
calendar_file = DATA_DIR / "calendar.csv"

# Read only column names first
columns = pd.read_csv(sales_file, nrows=0).columns.tolist()

# Identify daily sales columns
daily_columns = [
    column for column in columns
    if column.startswith("d_")
]

print("\n========== SALES COLUMN INSPECTION ==========")

print("\n1. PRODUCT AND STORE IDENTIFIERS")
print(columns[:6])

print("\n2. FIRST 10 DAILY SALES COLUMNS")
print(daily_columns[:10])

print("\n3. LAST 10 DAILY SALES COLUMNS")
print(daily_columns[-10:])

print("\n4. NUMBER OF DAILY SALES COLUMNS")
print(len(daily_columns))

# Read only five rows for a sample
sales_sample = pd.read_csv(sales_file, nrows=5)

print("\n5. SAMPLE SALES DATA")
print(sales_sample.iloc[:, :12].to_string(index=False))

# Inspect the calendar mapping
calendar = pd.read_csv(calendar_file)

print("\n6. CALENDAR MAPPING FOR FIRST 5 DAYS")
print(calendar[["d", "date", "weekday", "month", "year"]].head())

print("\n7. CALENDAR MAPPING FOR LAST 5 SALES DAYS")
last_sales_day = daily_columns[-1]

print(
    calendar.loc[
        calendar["d"] == last_sales_day,
        ["d", "date", "weekday", "month", "year"]
    ]
)

print("\n========== INSPECTION COMPLETED ==========")
