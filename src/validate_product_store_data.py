from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "m5"
PARTS_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "product_store_daily_parts_v1"
)

SALES_FILE = DATA_DIR / "sales_train_validation.csv"

print("\n========== MARKETMIND AI ==========")
print(" PRODUCT-STORE DATA VALIDATION")
print("===================================\n")

parquet_files = sorted(PARTS_DIR.glob("*.parquet"))

if not parquet_files:
    raise FileNotFoundError("No Parquet files found.")

total_rows = 0
total_units = 0
total_missing = 0
total_negative = 0
total_duplicates = 0

all_product_store_ids = set()

minimum_date = None
maximum_date = None

print("Checking Parquet batches...\n")

for file_number, file_path in enumerate(parquet_files, start=1):

    df = pd.read_parquet(
        file_path,
        columns=[
            "id",
            "item_id",
            "store_id",
            "date",
            "d",
            "units_sold"
        ]
    )

    rows = len(df)
    total_rows += rows

    # Check missing values in important columns
    required_columns = [
        "id",
        "item_id",
        "store_id",
        "date",
        "d",
        "units_sold"
    ]

    total_missing += int(
        df[required_columns].isna().sum().sum()
    )

    # Check duplicate product-date records
    total_duplicates += int(
        df.duplicated(subset=["id", "d"]).sum()
    )

    # Check negative sales
    total_negative += int(
        (df["units_sold"] < 0).sum()
    )

    # Calculate total sales
    total_units += int(df["units_sold"].sum())

    # Check product-store combinations across batches
    current_ids = set(df["id"].unique())

    overlap = all_product_store_ids.intersection(current_ids)

    if overlap:
        raise ValueError(
            f"Product-store IDs repeated across batches: {file_path.name}"
        )

    all_product_store_ids.update(current_ids)

    # Track date range
    batch_min = df["date"].min()
    batch_max = df["date"].max()

    if minimum_date is None or batch_min < minimum_date:
        minimum_date = batch_min

    if maximum_date is None or batch_max > maximum_date:
        maximum_date = batch_max

    print(
        f"Checked {file_number}/{len(parquet_files)}: "
        f"{file_path.name} | {rows:,} rows"
    )

    del df

print("\n1. TRANSFORMED DATA SUMMARY")
print("Parquet files:", len(parquet_files))
print("Total records:", f"{total_rows:,}")
print("Unique product-store combinations:", len(all_product_store_ids))
print("Total units sold:", f"{total_units:,}")
print("First date:", minimum_date)
print("Last date:", maximum_date)

print("\n2. DATA QUALITY RESULTS")
print("Missing values in required columns:", total_missing)
print("Duplicate product-date records:", total_duplicates)
print("Negative sales records:", total_negative)

print("\n3. ORIGINAL CSV SALES TOTAL")

original_total_units = 0

for chunk in pd.read_csv(
    SALES_FILE,
    chunksize=250
):
    daily_columns = [
        column for column in chunk.columns
        if column.startswith("d_")
    ]

    original_total_units += int(
        chunk[daily_columns].sum().sum()
    )

    del chunk

print("Original CSV total units:", f"{original_total_units:,}")
print("Parquet total units:", f"{total_units:,}")

difference = original_total_units - total_units

print("Difference:", f"{difference:,}")

print("\n4. FINAL VALIDATION")

checks = {
    "Record count": total_rows == 30490 * 1913,
    "Product-store combinations": len(all_product_store_ids) == 30490,
    "Missing required values": total_missing == 0,
    "Duplicate product-date records": total_duplicates == 0,
    "Negative sales": total_negative == 0,
    "Date range": (
        str(minimum_date)[:10] == "2011-01-29"
        and str(maximum_date)[:10] == "2016-04-24"
    ),
    "Sales total matches original": difference == 0
}

for check_name, passed in checks.items():
    print(f"{check_name}: {'PASS' if passed else 'FAIL'}")

if not all(checks.values()):
    raise ValueError(
        "Validation failed. Review the results before continuing."
    )

print("\n========== ALL VALIDATION CHECKS PASSED ==========")
