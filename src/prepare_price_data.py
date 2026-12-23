from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PRICE_FILE = PROJECT_ROOT / "data" / "raw" / "m5" / "sell_prices.csv"

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "sell_prices.parquet"
)

CHUNK_SIZE = 500_000

print("\n========== MARKETMIND AI ==========")
print(" SELLING PRICE DATA PREPARATION")
print("===================================\n")

writer = None
total_rows = 0

try:
    for chunk_number, chunk in enumerate(
        pd.read_csv(
            PRICE_FILE,
            chunksize=CHUNK_SIZE,
            dtype={
                "store_id": "string",
                "item_id": "string",
                "wm_yr_wk": "int32",
                "sell_price": "float32",
            },
        ),
        start=1,
    ):

        table = pa.Table.from_pandas(
            chunk,
            preserve_index=False
        )

        if writer is None:
            writer = pq.ParquetWriter(
                OUTPUT_FILE,
                table.schema,
                compression="snappy",
            )

        writer.write_table(table)

        total_rows += len(chunk)

        print(
            f"Processed batch {chunk_number}: "
            f"{total_rows:,} records"
        )

finally:
    if writer is not None:
        writer.close()

print("\n========== PREPARATION COMPLETED ==========")
print(f"Total records: {total_rows:,}")
print(f"Output file: {OUTPUT_FILE}")
print(f"File size: {OUTPUT_FILE.stat().st_size / (1024 ** 2):.2f} MB")