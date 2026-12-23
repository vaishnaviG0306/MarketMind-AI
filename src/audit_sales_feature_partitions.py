
from pathlib import Path
from collections import defaultdict

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data/processed/sales_with_prices_v1"
OUTPUT_DIR = ROOT / "data/processed/sales_features_v1"

input_files = sorted(INPUT_DIR.glob("part_*.parquet"))
output_files = sorted(OUTPUT_DIR.glob("part_*.parquet"))

print("\n========== MARKETMIND AI ==========")
print(" SALES FEATURE PARTITION AUDIT")
print("===================================\n")

print(f"Input partitions:  {len(input_files)}")
print(f"Output partitions: {len(output_files)}")

if not input_files:
    raise FileNotFoundError(INPUT_DIR)

if len(input_files) != len(output_files):
    raise ValueError("Input/output partition counts do not match.")

input_names = {p.name for p in input_files}
output_names = {p.name for p in output_files}

if input_names != output_names:
    raise ValueError("Input/output partition filenames do not match.")

id_to_files = defaultdict(list)
total_rows = 0
total_duplicates = 0
total_gap_groups = 0

for index, file in enumerate(input_files, start=1):
    print(f"Inspecting {index}/{len(input_files)}: {file.name}")

    df = pd.read_parquet(file, columns=["id", "date"])

    df["date"] = pd.to_datetime(df["date"])

    rows = len(df)
    total_rows += rows

    duplicate_count = int(df.duplicated(["id", "date"]).sum())
    total_duplicates += duplicate_count

    for series_id in df["id"].drop_duplicates():
        id_to_files[series_id].append(file.name)

    gaps = 0

    for _, group in df.groupby("id", sort=False):
        dates = group["date"].sort_values()
        differences = dates.diff().dropna()

        gaps += int((differences != pd.Timedelta(days=1)).sum())

    total_gap_groups += gaps

    print(
        f"  Rows: {rows:,} | "
        f"IDs: {df['id'].nunique():,} | "
        f"Duplicates: {duplicate_count:,} | "
        f"Date gaps: {gaps:,} | "
        f"Range: {df['date'].min().date()} to "
        f"{df['date'].max().date()}"
    )

cross_partition_ids = {
    series_id: files
    for series_id, files in id_to_files.items()
    if len(files) > 1
}

print("\n========== AUDIT SUMMARY ==========")
print(f"Total input rows: {total_rows:,}")
print(f"Unique product-store IDs: {len(id_to_files):,}")
print(f"IDs appearing in multiple partitions: {len(cross_partition_ids):,}")
print(f"Duplicate ID/date records: {total_duplicates:,}")
print(f"Non-daily date transitions: {total_gap_groups:,}")

if cross_partition_ids:
    print("\nExamples of IDs appearing across partitions:")
    for series_id, files in list(cross_partition_ids.items())[:10]:
        print(f"  {series_id}: {files}")

print("\n===================================")
