from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PRICE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sell_prices.parquet"
)

print("\n========== MARKETMIND AI ==========")
print(" SELLING PRICE DATA VALIDATION")
print("===================================\n")

parquet_file = pq.ParquetFile(PRICE_FILE)

print("1. TOTAL RECORDS")
print(f"Rows: {parquet_file.metadata.num_rows:,}")

print("\n2. TOTAL ROW GROUPS")
print(parquet_file.metadata.num_row_groups)

print("\n3. COLUMN NAMES")
print(parquet_file.schema.names)

print("\n4. DATA TYPES")
print(parquet_file.schema)

print("\n5. SAMPLE RECORDS")
sample = pd.read_parquet(PRICE_FILE).head(5)
print(sample.to_string(index=False))

print("\n6. FILE SIZE")
print(f"{PRICE_FILE.stat().st_size / (1024 ** 2):.2f} MB")

print("\n========== VALIDATION COMPLETED ==========")