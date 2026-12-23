from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATABASE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "instacart" / "instacart.duckdb"
)

connection = duckdb.connect(str(DATABASE_PATH))

print("\n========== MARKETMIND AI ==========")
print("CUSTOMER FEATURE ENGINEERING")
print("===================================\n")

connection.execute("""
CREATE OR REPLACE TABLE customer_features AS
WITH customer_metrics AS (
    SELECT
        user_id,
        COUNT(*) AS total_orders,
        MAX(order_number) AS last_order_number,
        AVG(days_since_prior_order) AS avg_days_between_orders,
        SUM(basket_size) AS total_items_purchased,
        AVG(basket_size) AS avg_basket_size,
        AVG(reorder_ratio) AS avg_reorder_ratio,
        STDDEV_POP(basket_size) AS basket_size_stddev
    FROM customer_orders
    GROUP BY user_id
),
customer_activity AS (
    SELECT
        user_id,
        SUM(CASE WHEN order_dow = 0 THEN 1 ELSE 0 END) AS monday_orders,
        SUM(CASE WHEN order_dow = 1 THEN 1 ELSE 0 END) AS tuesday_orders,
        SUM(CASE WHEN order_dow = 2 THEN 1 ELSE 0 END) AS wednesday_orders,
        SUM(CASE WHEN order_dow = 3 THEN 1 ELSE 0 END) AS thursday_orders,
        SUM(CASE WHEN order_dow = 4 THEN 1 ELSE 0 END) AS friday_orders,
        SUM(CASE WHEN order_dow = 5 THEN 1 ELSE 0 END) AS saturday_orders,
        SUM(CASE WHEN order_dow = 6 THEN 1 ELSE 0 END) AS sunday_orders,
        AVG(order_hour_of_day) AS avg_order_hour
    FROM customer_orders
    GROUP BY user_id
)
SELECT
    m.user_id,
    m.total_orders,
    m.last_order_number,
    m.avg_days_between_orders,
    m.total_items_purchased,
    m.avg_basket_size,
    m.avg_reorder_ratio,
    m.basket_size_stddev,
    a.monday_orders,
    a.tuesday_orders,
    a.wednesday_orders,
    a.thursday_orders,
    a.friday_orders,
    a.saturday_orders,
    a.sunday_orders,
    a.avg_order_hour
FROM customer_metrics m
LEFT JOIN customer_activity a
    ON m.user_id = a.user_id
""")

total_customers = connection.execute("""
SELECT COUNT(*) FROM customer_features
""").fetchone()[0]

print(f"Total customers: {total_customers:,}")

print("\nCustomer feature columns:")

columns = connection.execute("""
DESCRIBE customer_features
""").fetchall()

for column in columns:
    print(f"- {column[0]} ({column[1]})")

print("\nSample customer records:")

sample = connection.execute("""
SELECT *
FROM customer_features
LIMIT 5
""").fetchdf()

print(sample.to_string(index=False))

connection.close()

print("\n===================================")
print("CUSTOMER FEATURE ENGINEERING COMPLETED")
print("===================================")