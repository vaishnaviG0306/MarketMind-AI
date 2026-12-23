from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

DATASETS = {
    "SALES WITH PRICES": DATA_DIR / "sales_with_prices_v1",
    "SALES FEATURES": DATA_DIR / "sales_features_v1",
}

connection = duckdb.connect()

for dataset_name, dataset_path in DATASETS.items():
    print("\n" + "=" * 65)
    print(dataset_name)
    print("=" * 65)

    parquet_files = list(dataset_path.glob("*.parquet"))

    if not parquet_files:
        print("No Parquet files found.")
        continue

    parquet_pattern = (dataset_path / "*.parquet").as_posix()

    schema = connection.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{parquet_pattern}')"
    ).fetchdf()

    print("\nCOLUMNS:")
    print(schema.to_string(index=False))

    print("\nSAMPLE RECORDS:")
    sample = connection.execute(
        f"SELECT * FROM read_parquet('{parquet_pattern}') LIMIT 5"
    ).fetchdf()

    print(sample.to_string(index=False))

    print(f"\nPARQUET FILE COUNT: {len(parquet_files)}")

connection.close()

print("\nInventory source data inspection completed.")