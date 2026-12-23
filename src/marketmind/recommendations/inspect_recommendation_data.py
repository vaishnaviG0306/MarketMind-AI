from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[3]

DB_FILE = ROOT / "data" / "processed" / "instacart" / "instacart.duckdb"

con = duckdb.connect(str(DB_FILE), read_only=True)

print("\n========== MARKETMIND AI ==========")
print("RECOMMENDATION DATA INSPECTION")
print("===================================")

for table in ["customer_order_products", "orders", "historical_order_products"]:
    print(f"\nTABLE: {table}")
    print("-----------------------------------")

    try:
        schema = con.execute(
            f"DESCRIBE {table}"
        ).df()

        print(schema[["column_name", "column_type"]].to_string(index=False))

        count = con.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        print(f"\nTotal rows: {count:,}")

    except Exception as error:
        print(f"Inspection error: {error}")

con.close()

print("\n===================================")
print("DATA INSPECTION COMPLETED")
print("===================================")