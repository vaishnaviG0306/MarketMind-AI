from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "instacart"

connection = duckdb.connect()

files = {
    "orders": DATA_DIR / "orders.csv",
    "prior_products": DATA_DIR / "order_products__prior.csv",
    "train_products": DATA_DIR / "order_products__train.csv",
    "products": DATA_DIR / "products.csv",
    "aisles": DATA_DIR / "aisles.csv",
    "departments": DATA_DIR / "departments.csv",
}

print("\n========== MARKETMIND AI ==========")
print("INSTACART DATASET INSPECTION")
print("===================================\n")

for table_name, file_path in files.items():
    if not file_path.exists():
        print(f"FILE NOT FOUND: {file_path}")
        continue

    escaped_path = str(file_path).replace("\\", "/").replace("'", "''")

    connection.execute(
        f"""
        CREATE OR REPLACE VIEW {table_name} AS
        SELECT * FROM read_csv_auto('{escaped_path}')
        """
    )

    count = connection.execute(
        f"SELECT COUNT(*) FROM {table_name}"
    ).fetchone()[0]

    columns = connection.execute(
        f"DESCRIBE SELECT * FROM {table_name}"
    ).fetchall()

    print(f"\nTABLE: {table_name}")
    print(f"Rows: {count:,}")
    print("Columns:")

    for column in columns:
        print(f"  - {column[0]} ({column[1]})")

connection.close()

print("\n===================================")
print("INSTACART INSPECTION COMPLETED")
print("===================================")