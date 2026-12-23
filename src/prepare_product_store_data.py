from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "m5"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "product_store_daily_parts_v1"

SALES_FILE = DATA_DIR / "sales_train_validation.csv"
CALENDAR_FILE = DATA_DIR / "calendar.csv"

BATCH_SIZE = 250

print("\n========== MARKETMIND AI ==========")
print(" PRODUCT-STORE DAILY DATA PREPARATION")
print("===================================\n")

# Prevent accidental overwriting of previous output
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.glob("*.parquet")):
    raise FileExistsError(
        f"Output already contains Parquet files: {OUTPUT_DIR}\n"
        "Please use a new output folder before running again."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load the small calendar dataset
print("Loading calendar data...")

calendar = pd.read_csv(
    CALENDAR_FILE,
    parse_dates=["date"]
)

# Read the sales column names
sales_columns = pd.read_csv(
    SALES_FILE,
    nrows=0
).columns.tolist()

# Product and store identifiers
identifier_columns = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id"
]

# Verify the daily columns
daily_columns = [
    column for column in sales_columns
    if column.startswith("d_")
]

if len(daily_columns) != 1913:
    raise ValueError(
        f"Expected 1913 daily columns, found {len(daily_columns)}"
    )

print("Daily sales columns:", len(daily_columns))
print("Batch size:", BATCH_SIZE)
print("Output folder:", OUTPUT_DIR)

# Process sales in small batches
total_rows = 0
total_batches = 0

sales_reader = pd.read_csv(
    SALES_FILE,
    chunksize=BATCH_SIZE
)

for batch_number, sales_batch in enumerate(sales_reader, start=1):

    # Convert wide sales data into long format
    daily_data = sales_batch.melt(
        id_vars=identifier_columns,
        value_vars=daily_columns,
        var_name="d",
        value_name="units_sold"
    )

    # Store sales as 32-bit integers
    daily_data["units_sold"] = daily_data["units_sold"].astype("int32")

    # Attach actual dates and calendar information
    daily_data = daily_data.merge(
        calendar,
        on="d",
        how="left",
        validate="many_to_one"
    )

    # Check that every sales day has a calendar date
    if daily_data["date"].isna().any():
        raise ValueError(
            f"Calendar mapping failed in batch {batch_number}"
        )

    # Save this batch as a compressed Parquet file
    output_file = OUTPUT_DIR / f"part_{batch_number:04d}.parquet"

    daily_data.to_parquet(
        output_file,
        index=False,
        engine="pyarrow",
        compression="snappy"
    )

    batch_rows = len(daily_data)
    total_rows += batch_rows
    total_batches += 1

    print(
        f"Batch {batch_number:03d} completed | "
        f"Rows: {batch_rows:,} | "
        f"Total rows: {total_rows:,}"
    )

    # Release batch memory
    del sales_batch, daily_data

print("\n========== PREPARATION COMPLETED ==========")
print("Total batches:", total_batches)
print("Total records:", f"{total_rows:,}")
print("Expected records:", f"{30490 * 1913:,}")
print("Output folder:", OUTPUT_DIR)

if total_rows != 30490 * 1913:
    raise ValueError("Final record count does not match expected count.")

print("\nAll product-store daily records were prepared successfully.")
