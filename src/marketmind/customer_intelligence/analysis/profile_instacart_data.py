from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "instacart"

connection = duckdb.connect()

files = {
    "orders": "orders.csv",
    "prior_products": "order_products__prior.csv",
    "train_products": "order_products__train.csv",
    "products": "products.csv",
    "aisles": "aisles.csv",
    "departments": "departments.csv",
}

print("\n========== MARKETMIND AI ==========")
print("INSTACART DATA QUALITY PROFILE")
print("===================================\n")

for table_name, file_name in files.items():
    file_path = (DATA_DIR / file_name).as_posix().replace("'", "''")

    connection.execute(
        f"""
        CREATE OR REPLACE VIEW {table_name} AS
        SELECT * FROM read_csv_auto('{file_path}')
        """
    )

    print(f"\nTABLE: {table_name}")

    columns = connection.execute(
        f"DESCRIBE SELECT * FROM {table_name}"
    ).fetchall()

    total_rows = connection.execute(
        f"SELECT COUNT(*) FROM {table_name}"
    ).fetchone()[0]

    print(f"Total rows: {total_rows:,}")
    print("Missing values:")

    for column in columns:
        column_name = column[0]

        missing = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM {table_name}
            WHERE "{column_name}" IS NULL
            """
        ).fetchone()[0]

        print(f"  {column_name}: {missing:,}")

print("\n========== DUPLICATE CHECKS ==========")

duplicate_checks = {
    "orders.order_id": """
        SELECT COUNT(*) FROM (
            SELECT order_id
            FROM orders
            GROUP BY order_id
            HAVING COUNT(*) > 1
        )
    """,
    "products.product_id": """
        SELECT COUNT(*) FROM (
            SELECT product_id
            FROM products
            GROUP BY product_id
            HAVING COUNT(*) > 1
        )
    """,
    "aisles.aisle_id": """
        SELECT COUNT(*) FROM (
            SELECT aisle_id
            FROM aisles
            GROUP BY aisle_id
            HAVING COUNT(*) > 1
        )
    """,
    "departments.department_id": """
        SELECT COUNT(*) FROM (
            SELECT department_id
            FROM departments
            GROUP BY department_id
            HAVING COUNT(*) > 1
        )
    """,
    "prior_products.order_id + product_id": """
        SELECT COUNT(*) FROM (
            SELECT order_id, product_id
            FROM prior_products
            GROUP BY order_id, product_id
            HAVING COUNT(*) > 1
        )
    """,
}

for label, query in duplicate_checks.items():
    count = connection.execute(query).fetchone()[0]
    print(f"{label}: {count:,} duplicate groups")

print("\n========== ORDER VALUE CHECKS ==========")

print("\nOrder evaluation sets:")
print(
    connection.execute("""
        SELECT eval_set, COUNT(*)
        FROM orders
        GROUP BY eval_set
        ORDER BY eval_set
    """).fetchall()
)

print("\nOrder hours:")
print(
    connection.execute("""
        SELECT order_hour_of_day, COUNT(*)
        FROM orders
        GROUP BY order_hour_of_day
        ORDER BY TRY_CAST(order_hour_of_day AS INTEGER)
    """).fetchall()
)

print("\nDays of week:")
print(
    connection.execute("""
        SELECT order_dow, COUNT(*)
        FROM orders
        GROUP BY order_dow
        ORDER BY order_dow
    """).fetchall()
)

connection.close()

print("\n===================================")
print("DATA QUALITY PROFILE COMPLETED")
print("===================================")