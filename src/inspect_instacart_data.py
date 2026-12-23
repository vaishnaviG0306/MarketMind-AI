import csv
from pathlib import Path

DATA_DIR = Path("data/raw/instacart")

FILES = [
    "orders.csv",
    "order_products__prior.csv",
    "order_products__train.csv",
    "products.csv",
    "aisles.csv",
    "departments.csv",
]

print("\n========== MARKETMIND AI ==========")
print(" INSTACART DATASET INSPECTION")
print("===================================\n")

for filename in FILES:
    file_path = DATA_DIR / filename

    print(f"\n{'=' * 65}")
    print(f"FILE: {filename}")
    print("=" * 65)

    if not file_path.exists():
        print("STATUS: MISSING")
        continue

    size_mb = file_path.stat().st_size / (1024 * 1024)
    print(f"File size: {size_mb:.2f} MB")

    try:
        with file_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)

            print(f"Columns: {reader.fieldnames}")

            print("\nFirst 3 records:")
            for index, row in enumerate(reader):
                if index == 3:
                    break
                print(f"Record {index + 1}: {row}")

    except Exception as error:
        print(f"INSPECTION ERROR: {error}")

print("\n===================================")
print("INITIAL INSPECTION COMPLETED")
print("===================================")
