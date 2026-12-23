from pathlib import Path
import pandas as pd

print("\n========== MARKETMIND AI ==========")
print(" CHRONOLOGICAL FORECASTING SPLIT")
print("===================================\n")

INPUT_DIR = Path("data/processed/sales_features_v1")

TRAIN_END = 1885
VALIDATION_START = 1886
VALIDATION_END = 1913

files = sorted(INPUT_DIR.glob("part_*.parquet"))

if len(files) != 122:
    raise ValueError(f"Expected 122 partitions, found {len(files)}")

total_train = 0
total_validation = 0
total_series = 0

all_checks_passed = True

for index, file_path in enumerate(files, start=1):

    df = pd.read_parquet(
        file_path,
        columns=["id", "d", "date"]
    )

    # Convert d_1, d_2, etc. into numeric day numbers.
    df["day_number"] = (
        df["d"].str.extract(r"d_(\d+)")[0].astype(int)
    )

    train = df[df["day_number"] <= TRAIN_END]

    validation = df[
        (df["day_number"] >= VALIDATION_START)
        & (df["day_number"] <= VALIDATION_END)
    ]

    train_counts = train.groupby("id").size()
    validation_counts = validation.groupby("id").size()

    expected_train = 1885
    expected_validation = 28

    train_ok = (
        len(train_counts) > 0
        and (train_counts == expected_train).all()
    )

    validation_ok = (
        len(validation_counts) > 0
        and (validation_counts == expected_validation).all()
    )

    passed = train_ok and validation_ok

    total_train += len(train)
    total_validation += len(validation)
    total_series += df["id"].nunique()

    if not passed:
        all_checks_passed = False
        print(f"WARNING: Check failed in {file_path.name}")

    if index in [1, 2, 122]:
        print(
            f"Partition {index}/122: {file_path.name}"
        )
        print(f"  Product-store combinations: {df['id'].nunique():,}")
        print(f"  Training records: {len(train):,}")
        print(f"  Validation records: {len(validation):,}")
        print(f"  Status: {'PASS' if passed else 'FAIL'}\n")

    del df, train, validation

print("\n========== FINAL SPLIT SUMMARY ==========")

print(f"Partitions checked: {len(files)}")
print(f"Product-store combinations: {total_series:,}")

print(f"\nTraining period: d_1 to d_{TRAIN_END}")
print(f"Training records: {total_train:,}")

print(
    f"\nValidation period: d_{VALIDATION_START} "
    f"to d_{VALIDATION_END}"
)
print(f"Validation records: {total_validation:,}")

print(f"\nTotal records: {total_train + total_validation:,}")

print("\n=========================================")

if (
    all_checks_passed
    and total_train == 57_473_650
    and total_validation == 853_720
):
    print("CHRONOLOGICAL SPLIT VALIDATION PASSED")
else:
    print("CHRONOLOGICAL SPLIT VALIDATION NEEDS REVIEW")

print("=========================================")