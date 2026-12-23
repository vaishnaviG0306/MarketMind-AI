from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    ROOT / "data" / "processed" / "inventory"
    / "inventory_optimization_results.parquet"
)

print("\n" + "=" * 65)
print("MARKETMIND AI - INVENTORY VALIDATION")
print("=" * 65)

df = pd.read_parquet(INPUT_FILE)

checks = []


def record_check(name, passed, details):
    checks.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": details
    })


print("\n1. Checking dataset structure...")

record_check(
    "Dataset is not empty",
    len(df) > 0,
    f"{len(df):,} records"
)

record_check(
    "No duplicate product-store combinations",
    not df.duplicated(["item_id", "store_id"]).any(),
    f"{df.duplicated(['item_id', 'store_id']).sum():,} duplicates"
)

print("\n2. Checking missing and invalid values...")

required_columns = [
    "item_id",
    "store_id",
    "avg_daily_demand",
    "daily_demand_std",
    "current_stock",
    "lead_time_days",
    "safety_stock",
    "reorder_point",
    "reorder_quantity"
]

missing_count = int(df[required_columns].isna().sum().sum())

record_check(
    "No missing required values",
    missing_count == 0,
    f"{missing_count:,} missing values"
)

negative_values = (
    (df["avg_daily_demand"] < 0).sum()
    + (df["daily_demand_std"] < 0).sum()
    + (df["current_stock"] < 0).sum()
    + (df["lead_time_days"] < 0).sum()
    + (df["safety_stock"] < 0).sum()
    + (df["reorder_quantity"] < 0).sum()
)

record_check(
    "No negative inventory or demand values",
    negative_values == 0,
    f"{negative_values:,} invalid values"
)

print("\n3. Validating safety stock and reorder point...")

expected_safety_stock = np.ceil(
    1.65
    * df["daily_demand_std"]
    * np.sqrt(df["lead_time_days"])
).astype(int)

safety_stock_errors = int(
    (df["safety_stock"] != expected_safety_stock).sum()
)

record_check(
    "Safety stock formula",
    safety_stock_errors == 0,
    f"{safety_stock_errors:,} mismatches"
)

expected_reorder_point = np.ceil(
    df["avg_daily_demand"] * df["lead_time_days"]
    + df["safety_stock"]
).astype(int)

reorder_point_errors = int(
    (df["reorder_point"] != expected_reorder_point).sum()
)

record_check(
    "Reorder point formula",
    reorder_point_errors == 0,
    f"{reorder_point_errors:,} mismatches"
)

print("\n4. Validating stockout risk classification...")

expected_risk = np.select(
    [
        (df["avg_daily_demand"] > 0)
        & (
            df["current_stock"]
            <= df["lead_time_demand"]
        ),
        (df["avg_daily_demand"] > 0)
        & (
            df["current_stock"]
            <= df["reorder_point"]
        )
    ],
    ["HIGH", "MEDIUM"],
    default="LOW"
)

expected_risk = pd.Series(expected_risk, index=df.index)

expected_risk.loc[
    df["avg_daily_demand"] == 0
] = "NO_DEMAND"

risk_errors = int(
    (df["stockout_risk"] != expected_risk).sum()
)

record_check(
    "Stockout risk classification",
    risk_errors == 0,
    f"{risk_errors:,} mismatches"
)

print("\n5. Validating reorder quantities...")

expected_target = np.ceil(
    df["avg_daily_demand"]
    * (df["lead_time_days"] + 7)
    + df["safety_stock"]
).astype(int)

target_errors = int(
    (df["target_stock_level"] != expected_target).sum()
)

record_check(
    "Target stock calculation",
    target_errors == 0,
    f"{target_errors:,} mismatches"
)

minimum_order = df["minimum_order_quantity"]

expected_gap = np.maximum(
    expected_target - df["current_stock"],
    0
)

expected_quantity = np.where(
    expected_gap > 0,
    np.ceil(expected_gap / minimum_order) * minimum_order,
    0
).astype(int)

quantity_errors = int(
    (df["reorder_quantity"] != expected_quantity).sum()
)

record_check(
    "Reorder quantity calculation",
    quantity_errors == 0,
    f"{quantity_errors:,} mismatches"
)

record_check(
    "Reorder quantities respect minimum order multiples",
    (
        (df["reorder_quantity"] == 0)
        | (
            df["reorder_quantity"] % minimum_order == 0
        )
    ).all(),
    "All reorder quantities checked"
)

print("\n6. Checking data provenance...")

record_check(
    "Historical demand source correctly labelled",
    (df["demand_data_type"] == "M5_HISTORICAL").all(),
    "M5 historical demand"
)

record_check(
    "Inventory inputs correctly labelled synthetic",
    (df["inventory_data_type"] == "SYNTHETIC").all(),
    "Synthetic current stock"
)

record_check(
    "Supplier inputs correctly labelled synthetic",
    (df["supplier_data_type"] == "SYNTHETIC").all(),
    "Synthetic supplier information"
)

print("\n7. Validation results")

results = pd.DataFrame(checks)

print(results.to_string(index=False))

passed = int((results["status"] == "PASS").sum())
failed = int((results["status"] == "FAIL").sum())

print("\n" + "=" * 65)
print(f"TOTAL CHECKS: {len(results)}")
print(f"PASSED: {passed}")
print(f"FAILED: {failed}")
print("=" * 65)

report_dir = ROOT / "reports" / "generated" / "inventory"
report_dir.mkdir(parents=True, exist_ok=True)

results.to_csv(
    report_dir / "inventory_validation_results.csv",
    index=False
)

if failed:
    print("\nVALIDATION FAILED. Review the failed checks.")
    raise SystemExit(1)

print("\nALL INVENTORY VALIDATION CHECKS PASSED.")