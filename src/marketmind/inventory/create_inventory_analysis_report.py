from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    ROOT / "data" / "processed" / "inventory"
    / "inventory_optimization_results.parquet"
)

REPORT_DIR = ROOT / "reports" / "generated" / "inventory"
FIGURE_DIR = ROOT / "reports" / "figures" / "inventory"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 65)
print("MARKETMIND AI - INVENTORY ANALYSIS REPORT")
print("=" * 65)

print("\n1. Loading inventory optimization results...")

df = pd.read_parquet(INPUT_FILE)

print(f"Records loaded: {len(df):,}")

print("\n2. Creating department-level summary...")

department_summary = (
    df.groupby("cat_id")
    .agg(
        product_store_records=("item_id", "count"),
        avg_daily_demand=("avg_daily_demand", "mean"),
        avg_current_stock=("current_stock", "mean"),
        avg_safety_stock=("safety_stock", "mean"),
        avg_reorder_point=("reorder_point", "mean"),
        high_stockout_records=(
            "stockout_risk",
            lambda x: (x == "HIGH").sum()
        ),
        medium_stockout_records=(
            "stockout_risk",
            lambda x: (x == "MEDIUM").sum()
        ),
        reorder_records=(
            "reorder_quantity",
            lambda x: (x > 0).sum()
        ),
        total_reorder_units=("reorder_quantity", "sum"),
    )
    .reset_index()
)

department_summary.to_csv(
    REPORT_DIR / "inventory_department_summary.csv",
    index=False
)

print("\n3. Creating store-level summary...")

store_summary = (
    df.groupby("store_id")
    .agg(
        product_store_records=("item_id", "count"),
        avg_daily_demand=("avg_daily_demand", "mean"),
        avg_current_stock=("current_stock", "mean"),
        high_stockout_records=(
            "stockout_risk",
            lambda x: (x == "HIGH").sum()
        ),
        medium_stockout_records=(
            "stockout_risk",
            lambda x: (x == "MEDIUM").sum()
        ),
        reorder_records=(
            "reorder_quantity",
            lambda x: (x > 0).sum()
        ),
        total_reorder_units=("reorder_quantity", "sum"),
    )
    .reset_index()
)

store_summary.to_csv(
    REPORT_DIR / "inventory_store_summary.csv",
    index=False
)

print("\n4. Creating inventory risk distribution chart...")

risk_counts = df["stockout_risk"].value_counts()

plt.figure(figsize=(9, 6))
risk_counts.plot(kind="bar")
plt.title("Inventory Stockout Risk Distribution")
plt.xlabel("Stockout Risk")
plt.ylabel("Product-Store Records")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "inventory_stockout_risk.png",
    dpi=300
)
plt.close()

print("\n5. Creating department replenishment chart...")

department_plot = department_summary.sort_values(
    "total_reorder_units",
    ascending=False
)

plt.figure(figsize=(10, 6))
plt.bar(
    department_plot["cat_id"],
    department_plot["total_reorder_units"]
)
plt.title("Recommended Reorder Units by Department")
plt.xlabel("Department")
plt.ylabel("Recommended Reorder Units")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "inventory_reorder_by_department.png",
    dpi=300
)
plt.close()

print("\n6. Creating store-level stockout risk chart...")

plt.figure(figsize=(11, 6))

plt.bar(
    store_summary["store_id"],
    store_summary["high_stockout_records"],
    label="High Risk"
)

plt.bar(
    store_summary["store_id"],
    store_summary["medium_stockout_records"],
    bottom=store_summary["high_stockout_records"],
    label="Medium Risk"
)

plt.title("High and Medium Stockout Risk by Store")
plt.xlabel("Store")
plt.ylabel("Product-Store Records")
plt.legend()
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "inventory_stockout_risk_by_store.png",
    dpi=300
)
plt.close()

print("\n7. Creating reorder quantity distribution chart...")

reorder_data = df.loc[
    df["reorder_quantity"] > 0,
    "reorder_quantity"
]

plt.figure(figsize=(9, 6))
plt.hist(reorder_data, bins=40)
plt.title("Recommended Reorder Quantity Distribution")
plt.xlabel("Reorder Quantity (Units)")
plt.ylabel("Number of Product-Store Records")
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "inventory_reorder_quantity_distribution.png",
    dpi=300
)
plt.close()

print("\n8. Generating final Markdown report...")

high_risk = int((df["stockout_risk"] == "HIGH").sum())
medium_risk = int((df["stockout_risk"] == "MEDIUM").sum())
low_risk = int((df["stockout_risk"] == "LOW").sum())
no_demand = int((df["stockout_risk"] == "NO_DEMAND").sum())

reorder_records = int((df["reorder_quantity"] > 0).sum())
total_reorder_units = int(df["reorder_quantity"].sum())

finite_coverage = df.loc[
    df["days_of_inventory"].replace(
        [float("inf")], float("nan")
    ).notna(),
    "days_of_inventory"
]

report = f"""# MarketMind AI — Inventory Optimization Report

## 1. Overview

This analysis combines historical M5 product demand with
synthetic inventory and supplier information.

- Product-store records: {len(df):,}
- Unique products: {df['item_id'].nunique():,}
- Stores: {df['store_id'].nunique():,}
- Departments: {df['cat_id'].nunique():,}

## 2. Inventory Risk

| Risk Level | Product-Store Records |
|---|---:|
| High | {high_risk:,} |
| Medium | {medium_risk:,} |
| Low | {low_risk:,} |
| No demand | {no_demand:,} |

## 3. Replenishment Summary

- Records requiring reorder: {reorder_records:,}
- Total recommended reorder units: {total_reorder_units:,}
- Average safety stock: {df['safety_stock'].mean():.2f} units
- Average reorder point: {df['reorder_point'].mean():.2f} units
- Average finite inventory coverage: {finite_coverage.mean():.2f} days

## 4. Department Analysis

{department_summary.to_markdown(index=False)}

## 5. Store Analysis

{store_summary.to_markdown(index=False)}

## 6. Methodology

- Historical demand is calculated from M5 sales records.
- Average daily demand and demand standard deviation are
  calculated over d_1858 to d_1885.
- Supplier lead times, current stock and minimum order
  quantities are synthetic.
- Safety stock uses a service-level factor of 1.65.
- Reorder point combines lead-time demand and safety stock.
- Target stock includes lead-time demand, a seven-day
  review period and safety stock.
- Reorder quantities are rounded up to supplier minimum
  order quantity multiples.

## 7. Data Limitations

M5 does not provide actual on-hand inventory, supplier
lead times, procurement costs, holding costs or purchase
order records.

Therefore, inventory and supplier inputs in this analysis
are synthetic. The results are experimental planning
recommendations, not verified real-world replenishment
decisions.

Only one historical demand window is used. Further
validation across multiple forecast origins and real
inventory data is needed before operational deployment.

## 8. Generated Visualizations

- inventory_stockout_risk.png
- inventory_reorder_by_department.png
- inventory_stockout_risk_by_store.png
- inventory_reorder_quantity_distribution.png
"""

report_path = REPORT_DIR / "inventory_optimization_report.md"
report_path.write_text(report, encoding="utf-8")

print("\n9. Report generation summary")

print(f"Department summaries: {len(department_summary)}")
print(f"Store summaries: {len(store_summary)}")
print(f"High stockout risk: {high_risk:,}")
print(f"Medium stockout risk: {medium_risk:,}")
print(f"Recommended reorder units: {total_reorder_units:,}")

print("\nREPORT FILE:")
print(report_path)

print("\nGENERATED CHARTS:")
for path in sorted(FIGURE_DIR.glob("*.png")):
    print(path)

print("\nINVENTORY ANALYSIS REPORT COMPLETED.")