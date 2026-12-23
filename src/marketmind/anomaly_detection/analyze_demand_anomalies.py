from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    ROOT / "data" / "processed" / "anomaly_detection"
    / "demand_anomaly_analysis.csv"
)

REPORT_DIR = ROOT / "reports" / "generated" / "anomaly_detection"
FIGURE_DIR = ROOT / "reports" / "figures" / "anomaly_detection"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 65)
print("MARKETMIND AI - DEMAND ANOMALY ANALYSIS")
print("=" * 65)

print("\n1. Loading anomaly analysis data...")

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

print(f"Records loaded: {len(df):,}")

anomalies = df[
    df["anomaly_type"].isin(["DEMAND_SPIKE", "DEMAND_DROP"])
].copy()

print(f"Detected anomalies: {len(anomalies):,}")

print("\n2. Analyzing anomalies by department...")

department_summary = (
    anomalies.groupby(["cat_id", "anomaly_type"])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

for column in ["DEMAND_SPIKE", "DEMAND_DROP"]:
    if column not in department_summary.columns:
        department_summary[column] = 0

department_summary["total_anomalies"] = (
    department_summary["DEMAND_SPIKE"]
    + department_summary["DEMAND_DROP"]
)

department_summary = department_summary.sort_values(
    "total_anomalies",
    ascending=False
)

department_summary.to_csv(
    REPORT_DIR / "anomalies_by_department.csv",
    index=False
)

print("\n3. Analyzing anomalies by store...")

store_summary = (
    anomalies.groupby(["store_id", "anomaly_type"])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

for column in ["DEMAND_SPIKE", "DEMAND_DROP"]:
    if column not in store_summary.columns:
        store_summary[column] = 0

store_summary["total_anomalies"] = (
    store_summary["DEMAND_SPIKE"]
    + store_summary["DEMAND_DROP"]
)

store_summary = store_summary.sort_values(
    "total_anomalies",
    ascending=False
)

store_summary.to_csv(
    REPORT_DIR / "anomalies_by_store.csv",
    index=False
)

print("\n4. Identifying products with most anomalies...")

product_summary = (
    anomalies.groupby(["item_id", "cat_id"])
    .agg(
        total_anomalies=("anomaly_type", "size"),
        spike_count=(
            "anomaly_type",
            lambda x: (x == "DEMAND_SPIKE").sum()
        ),
        drop_count=(
            "anomaly_type",
            lambda x: (x == "DEMAND_DROP").sum()
        ),
        avg_anomaly_score=("anomaly_score", "mean"),
        max_anomaly_score=("anomaly_score", "max"),
        min_anomaly_score=("anomaly_score", "min"),
    )
    .reset_index()
    .sort_values("total_anomalies", ascending=False)
)

product_summary.head(100).to_csv(
    REPORT_DIR / "top_100_anomalous_products.csv",
    index=False
)

print("\n5. Identifying largest demand deviations...")

largest_spikes = anomalies[
    anomalies["anomaly_type"] == "DEMAND_SPIKE"
].nlargest(100, "anomaly_score")

largest_drops = anomalies[
    anomalies["anomaly_type"] == "DEMAND_DROP"
].nsmallest(100, "anomaly_score")

largest_spikes.to_csv(
    REPORT_DIR / "largest_demand_spikes.csv",
    index=False
)

largest_drops.to_csv(
    REPORT_DIR / "largest_demand_drops.csv",
    index=False
)

print("\n6. Analyzing anomaly trends over time...")

trend_summary = (
    anomalies.assign(date=anomalies["date"].dt.date)
    .groupby(["date", "anomaly_type"])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

for column in ["DEMAND_SPIKE", "DEMAND_DROP"]:
    if column not in trend_summary.columns:
        trend_summary[column] = 0

trend_summary.to_csv(
    REPORT_DIR / "daily_anomaly_trends.csv",
    index=False
)

print("\n7. Creating anomaly visualizations...")

plt.figure(figsize=(9, 6))

department_summary.set_index("cat_id")[
    ["DEMAND_SPIKE", "DEMAND_DROP"]
].plot(kind="bar")

plt.title("Demand Anomalies by Department")
plt.xlabel("Department")
plt.ylabel("Detected Anomalies")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "anomalies_by_department.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(10, 6))

store_summary.set_index("store_id")[
    ["DEMAND_SPIKE", "DEMAND_DROP"]
].plot(kind="bar")

plt.title("Demand Anomalies by Store")
plt.xlabel("Store")
plt.ylabel("Detected Anomalies")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "anomalies_by_store.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(10, 6))

plt.bar(
    product_summary.head(15)["item_id"],
    product_summary.head(15)["total_anomalies"]
)

plt.title("Top 15 Products by Detected Anomalies")
plt.xlabel("Product")
plt.ylabel("Anomaly Count")
plt.xticks(rotation=75, ha="right")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "top_anomalous_products.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(11, 6))

plt.plot(
    trend_summary["date"],
    trend_summary["DEMAND_SPIKE"],
    label="Demand Spikes"
)

plt.plot(
    trend_summary["date"],
    trend_summary["DEMAND_DROP"],
    label="Demand Drops"
)

plt.title("Daily Demand Anomaly Trends")
plt.xlabel("Date")
plt.ylabel("Anomaly Count")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "daily_anomaly_trends.png",
    dpi=300
)
plt.close()

print("\n8. Generating anomaly analysis report...")

total_spikes = int(
    (anomalies["anomaly_type"] == "DEMAND_SPIKE").sum()
)

total_drops = int(
    (anomalies["anomaly_type"] == "DEMAND_DROP").sum()
)

report = f"""# MarketMind AI — Demand Anomaly Analysis

## 1. Overview

- Total sales records analyzed: {len(df):,}
- Detected demand anomalies: {len(anomalies):,}
- Demand spikes: {total_spikes:,}
- Demand drops: {total_drops:,}
- Products with detected anomalies: {anomalies['item_id'].nunique():,}
- Stores with detected anomalies: {anomalies['store_id'].nunique():,}

## 2. Department-Level Analysis

{department_summary.to_markdown(index=False)}

## 3. Store-Level Analysis

{store_summary.to_markdown(index=False)}

## 4. Products with Most Anomalies

{product_summary.head(20).to_markdown(index=False)}

## 5. Detection Methodology

- Historical window: d_1800 to d_1885.
- Rolling baseline: 28 previous observations.
- Minimum historical observations: 14.
- Anomaly score: (Observed Demand - Historical Mean) / Historical Standard Deviation.
- Spike threshold: Z-score >= 3.
- Drop threshold: Z-score <= -3.
- The current observation is excluded from its own historical baseline.

## 6. Limitations

- Detected anomalies are statistical deviations, not confirmed business incidents.
- Zero historical standard deviation is currently classified as insufficient baseline.
- Demand drops are much less frequent than spikes in this experiment and require further investigation.
- Events, promotions, holidays and other business context may explain some anomalies.
- Anomaly thresholds require additional evaluation before operational use.

## 7. Generated Visualizations

- anomalies_by_department.png
- anomalies_by_store.png
- top_anomalous_products.png
- daily_anomaly_trends.png
"""

report_path = REPORT_DIR / "demand_anomaly_analysis_report.md"

report_path.write_text(report, encoding="utf-8")

print("\n9. Analysis summary")

print(f"Department groups: {len(department_summary)}")
print(f"Store groups: {len(store_summary)}")
print(f"Products with anomalies: {len(product_summary)}")
print(f"Demand spikes: {total_spikes:,}")
print(f"Demand drops: {total_drops:,}")

print("\nREPORT FILE:")
print(report_path)

print("\nGENERATED CHARTS:")

for path in sorted(FIGURE_DIR.glob("*.png")):
    print(path)

print("\nDEMAND ANOMALY ANALYSIS COMPLETED.")