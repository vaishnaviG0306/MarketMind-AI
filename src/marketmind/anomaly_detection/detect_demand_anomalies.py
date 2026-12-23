from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SOURCE_DIR = ROOT / "data" / "processed" / "sales_with_prices_v1"
OUTPUT_DIR = ROOT / "data" / "processed" / "anomaly_detection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_DAY = "d_1800"
END_DAY = "d_1885"
ROLLING_WINDOW = 28
Z_SCORE_THRESHOLD = 3.0
MIN_BASELINE_STD = 1e-6

print("\n" + "=" * 65)
print("MARKETMIND AI - DEMAND ANOMALY DETECTION")
print("=" * 65)

connection = duckdb.connect()

parquet_pattern = (SOURCE_DIR / "*.parquet").as_posix()

print("\n1. Loading historical sales data...")

query = f"""
SELECT
    item_id,
    store_id,
    dept_id,
    cat_id,
    state_id,
    d,
    date,
    units_sold
FROM read_parquet('{parquet_pattern}')
WHERE TRY_CAST(REPLACE(d, 'd_', '') AS INTEGER)
      BETWEEN 1800 AND 1885
ORDER BY item_id, store_id, date
"""

df = connection.execute(query).fetchdf()
connection.close()

print(f"Loaded records: {len(df):,}")

print("\n2. Calculating historical demand baseline...")

df["baseline_mean"] = (
    df.groupby(["item_id", "store_id"])["units_sold"]
    .transform(
        lambda x: x.shift(1).rolling(
            ROLLING_WINDOW,
            min_periods=14
        ).mean()
    )
)

df["baseline_std"] = (
    df.groupby(["item_id", "store_id"])["units_sold"]
    .transform(
        lambda x: x.shift(1).rolling(
            ROLLING_WINDOW,
            min_periods=14
        ).std()
    )
)

print("\n3. Calculating demand anomaly scores...")

df["baseline_std"] = df["baseline_std"].fillna(0)

df["demand_difference"] = (
    df["units_sold"] - df["baseline_mean"]
)

df["anomaly_score"] = np.where(
    df["baseline_std"] > MIN_BASELINE_STD,
    df["demand_difference"] / df["baseline_std"],
    np.nan
)

print("\n4. Classifying unusual demand patterns...")

conditions = [
    (df["anomaly_score"] >= Z_SCORE_THRESHOLD),
    (df["anomaly_score"] <= -Z_SCORE_THRESHOLD)
]

choices = [
    "DEMAND_SPIKE",
    "DEMAND_DROP"
]

df["anomaly_type"] = np.select(
    conditions,
    choices,
    default="NORMAL"
)

# Rows without enough historical baseline cannot be classified.
df.loc[
    df["baseline_mean"].isna()
    | df["baseline_std"].le(MIN_BASELINE_STD),
    "anomaly_type"
] = "INSUFFICIENT_BASELINE"

anomalies = df[
    df["anomaly_type"].isin(
        ["DEMAND_SPIKE", "DEMAND_DROP"]
    )
].copy()

print("\n5. Preparing anomaly results...")

anomaly_columns = [
    "item_id",
    "store_id",
    "dept_id",
    "cat_id",
    "state_id",
    "d",
    "date",
    "units_sold",
    "baseline_mean",
    "baseline_std",
    "demand_difference",
    "anomaly_score",
    "anomaly_type"
]

anomalies = anomalies[anomaly_columns]

all_results_path = OUTPUT_DIR / "demand_anomaly_analysis.csv"
anomaly_only_path = OUTPUT_DIR / "detected_demand_anomalies.csv"
parquet_path = OUTPUT_DIR / "detected_demand_anomalies.parquet"

df.to_csv(all_results_path, index=False)
anomalies.to_csv(anomaly_only_path, index=False)
anomalies.to_parquet(parquet_path, index=False)

print("\n6. Anomaly detection summary")

print(f"Total records analyzed: {len(df):,}")

print("\nClassification distribution:")
print(df["anomaly_type"].value_counts().to_string())

print(f"\nTotal detected anomalies: {len(anomalies):,}")

print(
    f"Demand spikes: "
    f"{(anomalies['anomaly_type'] == 'DEMAND_SPIKE').sum():,}"
)

print(
    f"Demand drops: "
    f"{(anomalies['anomaly_type'] == 'DEMAND_DROP').sum():,}"
)

print("\nOUTPUT FILES:")
print(all_results_path)
print(anomaly_only_path)
print(parquet_path)

print("\nDEMAND ANOMALY DETECTION COMPLETED.")