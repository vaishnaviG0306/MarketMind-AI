from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    ROOT / "data" / "processed" / "inventory"
    / "inventory_planning_dataset.parquet"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "inventory"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SERVICE_LEVEL_FACTOR = 1.65
REVIEW_PERIOD_DAYS = 7

print("\n" + "=" * 65)
print("MARKETMIND AI - INVENTORY OPTIMIZATION")
print("=" * 65)

print("\n1. Loading inventory planning dataset...")

inventory = pd.read_parquet(INPUT_FILE)

print(f"Loaded records: {len(inventory):,}")

print("\n2. Calculating safety stock...")

inventory["safety_stock"] = (
    SERVICE_LEVEL_FACTOR
    * inventory["daily_demand_std"]
    * np.sqrt(inventory["lead_time_days"])
).apply(np.ceil).astype(int)

print("\n3. Calculating reorder point...")

inventory["lead_time_demand"] = (
    inventory["avg_daily_demand"]
    * inventory["lead_time_days"]
)

inventory["reorder_point"] = np.ceil(
    inventory["lead_time_demand"]
    + inventory["safety_stock"]
).astype(int)

print("\n4. Calculating inventory coverage...")

inventory["days_of_inventory"] = np.where(
    inventory["avg_daily_demand"] > 0,
    inventory["current_stock"]
    / inventory["avg_daily_demand"],
    np.inf
)

print("\n5. Identifying stockout risk...")

inventory["stockout_risk"] = np.select(
    [
        (inventory["avg_daily_demand"] > 0)
        & (
            inventory["current_stock"]
            <= inventory["lead_time_demand"]
        ),

        (inventory["avg_daily_demand"] > 0)
        & (
            inventory["current_stock"]
            <= inventory["reorder_point"]
        )
    ],
    [
        "HIGH",
        "MEDIUM"
    ],
    default="LOW"
)

inventory.loc[
    inventory["avg_daily_demand"] == 0,
    "stockout_risk"
] = "NO_DEMAND"

print("\n6. Identifying overstock risk...")

inventory["target_stock_level"] = np.ceil(
    inventory["avg_daily_demand"]
    * (
        inventory["lead_time_days"]
        + REVIEW_PERIOD_DAYS
    )
    + inventory["safety_stock"]
).astype(int)

inventory["overstock_risk"] = np.select(
    [
        inventory["avg_daily_demand"] > 0,
        inventory["avg_daily_demand"] == 0
    ],
    [
        np.where(
            inventory["current_stock"]
            > inventory["target_stock_level"] * 1.5,
            "HIGH",
            np.where(
                inventory["current_stock"]
                > inventory["target_stock_level"],
                "MEDIUM",
                "LOW"
            )
        ),
        np.where(
            inventory["current_stock"] > 0,
            "REVIEW_NO_DEMAND",
            "NO_DEMAND"
        )
    ],
    default="LOW"
)

print("\n7. Calculating reorder quantity...")

inventory["reorder_quantity"] = np.maximum(
    inventory["target_stock_level"]
    - inventory["current_stock"],
    0
)

# Round reorder quantity up to the supplier minimum-order multiple.
inventory["reorder_quantity"] = np.where(
    inventory["reorder_quantity"] > 0,
    (
        np.ceil(
            inventory["reorder_quantity"]
            / inventory["minimum_order_quantity"]
        )
        * inventory["minimum_order_quantity"]
    ),
    0
).astype(int)

inventory["reorder_recommendation"] = np.where(
    inventory["reorder_quantity"] > 0,
    "REORDER",
    "NO_REORDER"
)

print("\n8. Saving inventory optimization results...")

output_csv = OUTPUT_DIR / "inventory_optimization_results.csv"
output_parquet = OUTPUT_DIR / "inventory_optimization_results.parquet"

inventory.to_csv(output_csv, index=False)
inventory.to_parquet(output_parquet, index=False)

print("\n9. Inventory optimization summary")

print(f"Total product-store records: {len(inventory):,}")

print(
    "\nStockout risk distribution:"
)
print(inventory["stockout_risk"].value_counts().to_string())

print(
    "\nOverstock risk distribution:"
)
print(inventory["overstock_risk"].value_counts().to_string())

print(
    "\nReorder recommendation distribution:"
)
print(
    inventory["reorder_recommendation"]
    .value_counts()
    .to_string()
)

print(
    f"\nProducts requiring reorder: "
    f"{(inventory['reorder_quantity'] > 0).sum():,}"
)

print(
    f"Total recommended reorder units: "
    f"{inventory['reorder_quantity'].sum():,}"
)

print(
    f"\nAverage safety stock: "
    f"{inventory['safety_stock'].mean():.2f}"
)

print(
    f"Average reorder point: "
    f"{inventory['reorder_point'].mean():.2f}"
)

print("\nOUTPUT FILES:")
print(output_csv)
print(output_parquet)

print("\nINVENTORY OPTIMIZATION COMPLETED.")