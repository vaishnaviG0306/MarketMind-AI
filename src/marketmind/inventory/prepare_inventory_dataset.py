from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SOURCE_DIR = ROOT / "data" / "processed" / "sales_with_prices_v1"
OUTPUT_DIR = ROOT / "data" / "processed" / "inventory"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FORECAST_ORIGIN = "d_1885"
HISTORY_START = "d_1858"
RANDOM_SEED = 42

print("\n" + "=" * 65)
print("MARKETMIND AI - INVENTORY DATASET PREPARATION")
print("=" * 65)

connection = duckdb.connect()

parquet_pattern = (SOURCE_DIR / "*.parquet").as_posix()

print("\n1. Loading historical demand data...")

query = f"""
SELECT
    item_id,
    store_id,
    state_id,
    dept_id,
    cat_id,
    AVG(units_sold) AS avg_daily_demand,
    STDDEV_SAMP(units_sold) AS daily_demand_std,
    SUM(units_sold) AS total_units_sold,
    COUNT(*) AS observed_days,
    MAX(date) AS last_observed_date,
    AVG(sell_price) AS avg_selling_price
FROM read_parquet('{parquet_pattern}')
WHERE d BETWEEN '{HISTORY_START}' AND '{FORECAST_ORIGIN}'
GROUP BY
    item_id,
    store_id,
    state_id,
    dept_id,
    cat_id
ORDER BY item_id, store_id
"""

demand = connection.execute(query).fetchdf()

print(f"Product-store records: {len(demand):,}")
print(f"Historical window: {HISTORY_START} to {FORECAST_ORIGIN}")

connection.close()

print("\n2. Preparing synthetic inventory and supplier data...")

rng = np.random.default_rng(RANDOM_SEED)

record_count = len(demand)

demand["daily_demand_std"] = (
    demand["daily_demand_std"].fillna(0).clip(lower=0)
)

demand["avg_daily_demand"] = (
    demand["avg_daily_demand"].fillna(0).clip(lower=0)
)

# Synthetic supplier assignment
demand["supplier_id"] = [
    f"SUPPLIER_{number:03d}"
    for number in rng.integers(1, 31, size=record_count)
]

# Synthetic supplier lead time: 2 to 14 days
demand["lead_time_days"] = rng.integers(
    2, 15, size=record_count
)

# Synthetic current stock based on estimated demand
days_of_stock = rng.uniform(2, 25, size=record_count)

demand["current_stock"] = np.where(
    demand["avg_daily_demand"] > 0,
    np.ceil(demand["avg_daily_demand"] * days_of_stock),
    rng.integers(0, 4, size=record_count)
).astype(int)

# Synthetic minimum order quantity
demand["minimum_order_quantity"] = rng.choice(
    [1, 5, 10, 20],
    size=record_count,
    p=[0.40, 0.30, 0.20, 0.10]
)

# Historical demand variability
demand["demand_cv"] = np.where(
    demand["avg_daily_demand"] > 0,
    demand["daily_demand_std"] / demand["avg_daily_demand"],
    0
)

# Explicit data provenance
demand["inventory_data_type"] = "SYNTHETIC"
demand["supplier_data_type"] = "SYNTHETIC"
demand["demand_data_type"] = "M5_HISTORICAL"

print("\n3. Selecting final inventory columns...")

final_columns = [
    "item_id",
    "store_id",
    "state_id",
    "dept_id",
    "cat_id",
    "avg_daily_demand",
    "daily_demand_std",
    "total_units_sold",
    "observed_days",
    "last_observed_date",
    "avg_selling_price",
    "current_stock",
    "lead_time_days",
    "supplier_id",
    "minimum_order_quantity",
    "demand_cv",
    "demand_data_type",
    "inventory_data_type",
    "supplier_data_type"
]

inventory = demand[final_columns].copy()

print("\n4. Saving inventory dataset...")

csv_path = OUTPUT_DIR / "inventory_planning_dataset.csv"
parquet_path = OUTPUT_DIR / "inventory_planning_dataset.parquet"

inventory.to_csv(csv_path, index=False)

save_connection = duckdb.connect()
save_connection.register("inventory_df", inventory)

save_connection.execute(f"""
    COPY inventory_df
    TO '{parquet_path.as_posix()}'
    (FORMAT PARQUET)
""")

save_connection.close()

print("\n5. Dataset summary")

print(f"Total product-store records: {len(inventory):,}")
print(f"Unique products: {inventory['item_id'].nunique():,}")
print(f"Unique stores: {inventory['store_id'].nunique():,}")

print(
    f"Average daily demand: "
    f"{inventory['avg_daily_demand'].mean():.4f}"
)

print(
    f"Average synthetic current stock: "
    f"{inventory['current_stock'].mean():.2f}"
)

print(
    f"Average synthetic lead time: "
    f"{inventory['lead_time_days'].mean():.2f} days"
)

print(
    f"Records with zero historical average demand: "
    f"{(inventory['avg_daily_demand'] == 0).sum():,}"
)

print("\nOUTPUT FILES:")
print(csv_path)
print(parquet_path)

print("\nINVENTORY DATASET PREPARATION COMPLETED.")