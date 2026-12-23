from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATABASE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "instacart" / "instacart.duckdb"
)

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "generated" / "customer_intelligence"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

connection = duckdb.connect(str(DATABASE_PATH))

print("\n========== MARKETMIND AI ==========")
print("PRODUCT PERFORMANCE ANALYSIS")
print("===================================\n")

# 1. Product popularity
connection.execute("""
CREATE OR REPLACE TABLE product_performance AS
SELECT
    product_id,
    product_name,
    aisle,
    department,
    COUNT(*) AS total_purchases,
    COUNT(DISTINCT order_id) AS total_orders,
    COUNT(DISTINCT user_id) AS unique_customers,
    SUM(reordered) AS reorder_count,
    ROUND(AVG(reordered), 4) AS reorder_rate
FROM customer_order_products
GROUP BY
    product_id,
    product_name,
    aisle,
    department
""")

print("Product performance table created.")

# 2. Top 20 popular products
top_products = connection.execute("""
SELECT *
FROM product_performance
ORDER BY total_purchases DESC
LIMIT 20
""").fetchdf()

top_products.to_csv(
    REPORT_DIR / "top_20_products.csv",
    index=False
)

print("\nTOP 20 PRODUCTS:")
print(top_products.to_string(index=False))

# 3. Department-level performance
department_performance = connection.execute("""
SELECT
    department,
    SUM(total_purchases) AS total_purchases,
    COUNT(*) AS unique_products,
    SUM(unique_customers) AS summed_product_customer_counts,
    ROUND(AVG(reorder_rate), 4) AS avg_product_reorder_rate
FROM product_performance
GROUP BY department
ORDER BY total_purchases DESC
""").fetchdf()

department_performance.to_csv(
    REPORT_DIR / "department_product_performance.csv",
    index=False
)

print("\nDEPARTMENT PERFORMANCE:")
print(department_performance.to_string(index=False))

# 4. Highest reorder-rate products, with a minimum purchase threshold
repeat_products = connection.execute("""
SELECT
    product_id,
    product_name,
    department,
    total_purchases,
    reorder_count,
    reorder_rate
FROM product_performance
WHERE total_purchases >= 100
ORDER BY reorder_rate DESC
LIMIT 20
""").fetchdf()

repeat_products.to_csv(
    REPORT_DIR / "top_reordered_products.csv",
    index=False
)

print("\nTOP REORDERED PRODUCTS:")
print(repeat_products.to_string(index=False))

# 5. Overall product analysis summary
summary = connection.execute("""
SELECT
    COUNT(*) AS unique_products,
    SUM(total_purchases) AS total_product_purchases,
    SUM(reorder_count) AS total_reorders,
    ROUND(
        SUM(reorder_count) * 1.0 / SUM(total_purchases),
        4
    ) AS overall_reorder_rate
FROM product_performance
""").fetchdf()

summary.to_csv(
    REPORT_DIR / "product_analysis_summary.csv",
    index=False
)

print("\nOVERALL PRODUCT SUMMARY:")
print(summary.to_string(index=False))

connection.close()

print("\n===================================")
print("PRODUCT PERFORMANCE ANALYSIS COMPLETED")
print("===================================")