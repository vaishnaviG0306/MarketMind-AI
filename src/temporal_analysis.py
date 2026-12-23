from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "m5"

print("\n========== MARKETMIND AI ==========")
print("       TEMPORAL DEMAND ANALYSIS")
print("===================================\n")

# Load datasets
sales = pd.read_csv(DATA_DIR / "sales_train_validation.csv")
calendar = pd.read_csv(DATA_DIR / "calendar.csv")

# Extract daily sales columns in chronological order
daily_columns = sorted(
    [col for col in sales.columns if col.startswith("d_")],
    key=lambda col: int(col.split("_")[1])
)

# Calculate total units sold across all products and stores
daily_totals = sales[daily_columns].sum(axis=0).values

# Match sales days with calendar dates
dates = calendar.iloc[:len(daily_columns)].copy()

daily_data = pd.DataFrame({
    "date": pd.to_datetime(dates["date"].values),
    "units_sold": daily_totals
})

# Extract time-related features
daily_data["weekday"] = daily_data["date"].dt.day_name()
daily_data["month"] = daily_data["date"].dt.month_name()

# 1. Weekday analysis
weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_analysis = (
    daily_data.groupby("weekday")["units_sold"]
    .mean()
    .reindex(weekday_order)
)

print("\n1. AVERAGE SALES BY WEEKDAY")
print(weekday_analysis.round(2))

# 2. Monthly analysis
month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

monthly_analysis = (
    daily_data.groupby("month")["units_sold"]
    .mean()
    .reindex(month_order)
)

print("\n2. AVERAGE SALES BY MONTH")
print(monthly_analysis.round(2))

# 3. Highest and lowest demand days
print("\n3. DEMAND PATTERNS")

print(
    "Highest-demand weekday:",
    weekday_analysis.idxmax(),
    "- Average units:",
    round(weekday_analysis.max(), 2)
)

print(
    "Lowest-demand weekday:",
    weekday_analysis.idxmin(),
    "- Average units:",
    round(weekday_analysis.min(), 2)
)

print(
    "Highest-demand month:",
    monthly_analysis.idxmax(),
    "- Average units:",
    round(monthly_analysis.max(), 2)
)

print(
    "Lowest-demand month:",
    monthly_analysis.idxmin(),
    "- Average units:",
    round(monthly_analysis.min(), 2)
)

# 4. Save analytical output
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

daily_data.to_csv(
    OUTPUT_DIR / "daily_sales_with_dates.csv",
    index=False
)

print("\nSaved daily sales analysis dataset.")
print("Location:", OUTPUT_DIR / "daily_sales_with_dates.csv")

print("\n========== ANALYSIS COMPLETED ==========")
