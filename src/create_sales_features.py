from pathlib import Path
import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" HISTORICAL SALES FEATURE ENGINEERING")
print("===================================\n")

INPUT_DIR = Path("data/processed/sales_with_prices_v1")
OUTPUT_DIR = Path("data/processed/sales_features_v1")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(INPUT_DIR.glob("part_*.parquet"))

if len(files) != 122:
    raise ValueError(f"Expected 122 input files, found {len(files)}")

total_records = 0
total_products = 0

for index, file in enumerate(files, start=1):

    print(f"\nProcessing partition {index}/122: {file.name}")

    # Load one partition at a time
    df = pd.read_parquet(file)

    original_rows = len(df)

    # Sort each product's sales history chronologically
    df = df.sort_values(
        ["id", "date"]
    ).reset_index(drop=True)

    # Calculate historical sales lags
    for lag in [1, 7, 14, 28]:

        df[f"lag_{lag}"] = (
            df.groupby("id", sort=False)["units_sold"]
            .shift(lag)
        )

    # Calculate rolling averages using previous days only
    for window in [7, 28]:

        df[f"rolling_mean_{window}"] = (
            df.groupby("id", sort=False)["units_sold"]
            .transform(
                lambda sales: sales.shift(1).rolling(
                    window=window,
                    min_periods=window
                ).mean()
            )
        )

    # Verify that no records were added or removed
    if len(df) != original_rows:
        raise ValueError(
            f"Row count changed in {file.name}"
        )

    # Save the engineered partition
    output_file = OUTPUT_DIR / file.name

    df.to_parquet(
        output_file,
        index=False
    )

    total_records += len(df)
    total_products += df["id"].nunique()

    print(f"Records: {len(df):,}")
    print(f"Product-store combinations: {df['id'].nunique()}")
    print(f"Saved: {output_file}")

    del df

print("\n========== FEATURE ENGINEERING COMPLETED ==========")
print(f"Partitions processed: {len(files)}")
print(f"Total records processed: {total_records:,}")
print(f"Product-store combinations across partitions: {total_products:,}")
print(f"Output folder: {OUTPUT_DIR.resolve()}")

print("\nFeatures created:")
print("lag_1, lag_7, lag_14, lag_28")
print("rolling_mean_7, rolling_mean_28")

print("\n===================================================")