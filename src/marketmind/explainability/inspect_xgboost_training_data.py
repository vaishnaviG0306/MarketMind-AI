from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

connection = duckdb.connect()

print("\n" + "=" * 70)
print("MARKETMIND AI - XGBOOST TRAINING DATA INSPECTION")
print("=" * 70)

print("\n1. Searching for training datasets...")

for path in DATA_DIR.rglob("*.parquet"):
    try:
        schema = connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{path.as_posix()}')"
        ).fetchdf()

        columns = schema["column_name"].tolist()

        expected = {
            "price_missing",
            "price_change",
            "price_pct_change",
        }

        if expected.issubset(set(columns)):
            print("\nPotential XGBoost training dataset:")
            print(path.relative_to(ROOT))
            print("Columns:", len(columns))
            print(schema.to_string(index=False))

            sample = connection.execute(
                f"SELECT * FROM read_parquet('{path.as_posix()}') LIMIT 5"
            ).fetchdf()

            print("\nSample records:")
            print(sample.to_string(index=False))

    except Exception as error:
        print(f"Could not inspect {path.name}: {error}")

print("\n2. Inspecting model-related files...")

for path in MODEL_DIR.rglob("*"):
    if path.is_file():
        print(path.relative_to(ROOT))

connection.close()

print("\n" + "=" * 70)
print("TRAINING DATA INSPECTION COMPLETED")
print("=" * 70)