from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "m5"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

print("\n========== MARKETMIND AI ==========")
print("      HOLIDAY AND EVENT ANALYSIS")
print("===================================\n")

# Load previously prepared daily sales and calendar data
daily = pd.read_csv(
    OUTPUT_DIR / "daily_sales_with_dates.csv",
    parse_dates=["date"]
)

calendar = pd.read_csv(
    DATA_DIR / "calendar.csv",
    parse_dates=["date"]
)

# Select event information
event_columns = [
    "date", "event_name_1", "event_type_1",
    "event_name_2", "event_type_2"
]

calendar_events = calendar[event_columns].copy()

# Connect daily sales with calendar events
data = daily.merge(calendar_events, on="date", how="left")

# Identify whether a date has an event
data["has_event"] = (
    data["event_name_1"].notna() |
    data["event_name_2"].notna()
)

# 1. Compare event days and ordinary days
print("\n1. EVENT DAYS VS ORDINARY DAYS")

comparison = data.groupby("has_event")["units_sold"].agg(
    ["count", "mean", "median"]
)

comparison.index = ["Ordinary days", "Event days"]

print(comparison.round(2))

# 2. Calculate sales by event name
event_records = []

for _, row in data.iterrows():
    for column in ["event_name_1", "event_name_2"]:
        event_name = row[column]

        if pd.notna(event_name):
            event_records.append({
                "event_name": event_name,
                "units_sold": row["units_sold"]
            })

event_data = pd.DataFrame(event_records)

print("\n2. TOP EVENTS BY AVERAGE DAILY SALES")

if not event_data.empty:
    event_summary = (
        event_data.groupby("event_name")["units_sold"]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )

    print(event_summary.head(15).round(2))

    event_summary.to_csv(
        OUTPUT_DIR / "event_sales_summary.csv"
    )

# 3. Overall event statistics
event_average = data.loc[
    data["has_event"], "units_sold"
].mean()

ordinary_average = data.loc[
    ~data["has_event"], "units_sold"
].mean()

difference = event_average - ordinary_average
percentage = (difference / ordinary_average) * 100

print("\n3. EVENT IMPACT SUMMARY")
print("Average sales on event days:", round(event_average, 2))
print("Average sales on ordinary days:", round(ordinary_average, 2))
print("Difference in average sales:", round(difference, 2))
print("Percentage difference:", round(percentage, 2), "%")

# Save merged analysis data
data.to_csv(
    OUTPUT_DIR / "daily_sales_event_analysis.csv",
    index=False
)

print("\nSaved:")
print("daily_sales_event_analysis.csv")
print("event_sales_summary.csv")

print("\n========== EVENT ANALYSIS COMPLETED ==========")
