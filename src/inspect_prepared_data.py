from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PARTS_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "product_store_daily_parts_v1"
)

sample_file = PARTS_DIR / "part_0001.parquet"

df = pd.read_parquet(sample_file)

print("\n========== PREPARED DATA INSPECTION ==========")

print("\n1. COLUMN NAMES")
print(df.columns.tolist())

print("\n2. DATA TYPES")
print(df.dtypes)

print("\n3. SAMPLE RECORDS")
print(df.head(5).to_string(index=False))

print("\n4. CALENDAR AND EVENT COLUMNS")

calendar_columns = [
    column for column in df.columns
    if column not in [
        "id", "item_id", "dept_id",
        "cat_id", "store_id", "state_id",
        "d", "units_sold"
    ]
]

print(calendar_columns)

print("\n5. MEMORY USED BY THIS BATCH")
print(
    round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2),
    "MB"
)

print("\n========== INSPECTION COMPLETED ==========")