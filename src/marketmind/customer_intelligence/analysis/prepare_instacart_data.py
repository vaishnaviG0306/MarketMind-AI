from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "instacart"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "instacart"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = OUTPUT_DIR / "instacart.duckdb"

connection = duckdb.connect(str(DATABASE_PATH))

def csv_path(filename):
    return str(DATA_DIR / filename).replace("\\", "/").replace("'", "''")

print("\n========== MARKETMIND AI ==========")
print("INSTACART DATA PREPARATION")
print("===================================\n")

print("Loading source datasets...")

connection.execute(f"""
CREATE OR REPLACE TABLE orders AS
SELECT *
FROM read_csv_auto('{csv_path("orders.csv")}')
""")

connection.execute(f"""
CREATE OR REPLACE TABLE prior_products AS
SELECT *
FROM read_csv_auto('{csv_path("order_products__prior.csv")}')
""")

connection.execute(f"""
CREATE OR REPLACE TABLE train_products AS
SELECT *
FROM read_csv_auto('{csv_path("order_products__train.csv")}')
""")

connection.execute(f"""
CREATE OR REPLACE TABLE products AS
SELECT *
FROM read_csv_auto('{csv_path("products.csv")}')
""")

connection.execute(f"""
CREATE OR REPLACE TABLE aisles AS
SELECT *
FROM read_csv_auto('{csv_path("aisles.csv")}')
""")

connection.execute(f"""
CREATE OR REPLACE TABLE departments AS
SELECT *
FROM read_csv_auto('{csv_path("departments.csv")}')
""")

print("All source tables loaded.")

print("\nCreating combined historical order-product table...")

connection.execute("""
CREATE OR REPLACE TABLE historical_order_products AS
SELECT
    order_id,
    product_id,
    add_to_cart_order,
    reordered,
    'prior' AS source
FROM prior_products

UNION ALL

SELECT
    order_id,
    product_id,
    add_to_cart_order,
    reordered,
    'train' AS source
FROM train_products
""")

print("Combining product and order information...")

connection.execute("""
CREATE OR REPLACE TABLE customer_order_products AS
SELECT
    o.order_id,
    o.user_id,
    o.order_number,
    o.order_dow,
    TRY_CAST(o.order_hour_of_day AS INTEGER) AS order_hour_of_day,
    o.days_since_prior_order,
    op.product_id,
    p.product_name,
    p.aisle_id,
    a.aisle,
    p.department_id,
    d.department,
    op.add_to_cart_order,
    op.reordered,
    op.source
FROM historical_order_products op
INNER JOIN orders o
    ON op.order_id = o.order_id
INNER JOIN products p
    ON op.product_id = p.product_id
LEFT JOIN aisles a
    ON p.aisle_id = a.aisle_id
LEFT JOIN departments d
    ON p.department_id = d.department_id
""")

print("Creating customer order-level summary...")

connection.execute("""
CREATE OR REPLACE TABLE customer_orders AS
SELECT
    o.order_id,
    o.user_id,
    o.order_number,
    o.order_dow,
    TRY_CAST(o.order_hour_of_day AS INTEGER) AS order_hour_of_day,
    o.days_since_prior_order,
    COUNT(op.product_id) AS basket_size,
    SUM(op.reordered) AS reordered_items,
    ROUND(AVG(op.reordered), 4) AS reorder_ratio
FROM orders o
INNER JOIN historical_order_products op
    ON o.order_id = op.order_id
GROUP BY
    o.order_id,
    o.user_id,
    o.order_number,
    o.order_dow,
    o.order_hour_of_day,
    o.days_since_prior_order
""")

print("Creating customer-level summary...")

connection.execute("""
CREATE OR REPLACE TABLE customer_summary AS
SELECT
    user_id,
    COUNT(*) AS total_orders,
    MAX(order_number) AS last_order_number,
    AVG(days_since_prior_order) AS avg_days_between_orders,
    SUM(basket_size) AS total_items_purchased,
    AVG(basket_size) AS avg_basket_size,
    AVG(reorder_ratio) AS avg_reorder_ratio
FROM customer_orders
GROUP BY user_id
""")

tables = [
    "historical_order_products",
    "customer_order_products",
    "customer_orders",
    "customer_summary",
]

print("\n========== PREPARED TABLES ==========")

for table in tables:
    count = connection.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    print(f"{table}: {count:,} rows")

print("\nDatabase saved at:")
print(DATABASE_PATH)

connection.close()

print("\n===================================")
print("INSTACART DATA PREPARATION COMPLETED")
print("===================================")