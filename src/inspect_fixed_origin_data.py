from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"


def main():
    print("\n========== MARKETMIND AI ==========")
    print(" FIXED-ORIGIN DATA INSPECTION")
    print("===================================\n")

    files = sorted(FEATURE_DIR.glob("*.parquet"))

    if not files:
        print("ERROR: No Parquet partitions found.")
        return

    file_path = files[0]
    df = pd.read_parquet(file_path)

    print("1. FILE INFORMATION")
    print(f"File: {file_path.name}")
    print(f"Records: {len(df):,}")

    print("\n2. COLUMNS AND DATA TYPES")
    for column, dtype in df.dtypes.items():
        print(f"{column:25} {dtype}")

    print("\n3. DATE RANGE")
    print(f"First day: {df['d'].min()}")
    print(f"Last day:  {df['d'].max()}")

    print("\n4. PRODUCT AND STORE INFORMATION")
    print(f"Unique products: {df['item_id'].nunique():,}")
    print(f"Unique stores:   {df['store_id'].nunique():,}")
    print(f"Unique series:   {df['id'].nunique():,}")

    print("\n5. TRAINING AND VALIDATION ROWS")
    print(f"Training rows (through d_1885): {(df['d'].str[2:].astype(int) <= 1885).sum():,}")
    print(f"Validation rows (d_1886 onward): {(df['d'].str[2:].astype(int) >= 1886).sum():,}")

    print("\n6. SAMPLE HISTORICAL ROW")
    print(df[df["d"] == "d_1885"].head(1).to_string(index=False))

    print("\n7. SAMPLE VALIDATION ROW")
    print(df[df["d"] == "d_1886"].head(1).to_string(index=False))

    print("\n8. FEATURE DATA INSPECTION COMPLETE")
    print("===================================\n")


if __name__ == "__main__":
    main()