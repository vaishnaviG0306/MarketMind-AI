from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[4]

DB_PATH = ROOT / "data" / "processed" / "instacart" / "instacart.duckdb"
OUTPUT_DIR = ROOT / "reports" / "generated" / "customer_intelligence"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(str(DB_PATH), read_only=True)

print("\n========== MARKETMIND AI ==========")
print("CUSTOMER PRODUCT AFFINITY ANALYSIS")
print("===================================")

queries = {
    "top_customer_products.csv": """
        SELECT
            product_id,
            product_name,
            department,
            COUNT(*) AS purchase_count,
            COUNT(DISTINCT user_id) AS unique_customers,
            ROUND(AVG(reordered), 4) AS reorder_rate
        FROM customer_order_products
        GROUP BY product_id, product_name, department
        ORDER BY purchase_count DESC
        LIMIT 100
    """,

    "department_top_products.csv": """
        SELECT *
        FROM (
            SELECT
                department,
                product_name,
                COUNT(*) AS purchase_count,
                ROW_NUMBER() OVER (
                    PARTITION BY department
                    ORDER BY COUNT(*) DESC
                ) AS product_rank
            FROM customer_order_products
            GROUP BY department, product_name
        )
        WHERE product_rank <= 10
        ORDER BY department, product_rank
    """,

    "customer_product_diversity.csv": """
        SELECT
            user_id,
            COUNT(DISTINCT product_id) AS unique_products_purchased,
            COUNT(*) AS total_product_purchases,
            ROUND(
                COUNT(*) * 1.0 / COUNT(DISTINCT product_id),
                2
            ) AS average_purchases_per_unique_product
        FROM customer_order_products
        GROUP BY user_id
        ORDER BY unique_products_purchased DESC
    """,

    "top_products_by_reorder.csv": """
        SELECT
            product_id,
            product_name,
            department,
            COUNT(*) AS purchase_count,
            ROUND(AVG(reordered), 4) AS reorder_rate
        FROM customer_order_products
        GROUP BY product_id, product_name, department
        HAVING COUNT(*) >= 100
        ORDER BY reorder_rate DESC
        LIMIT 100
    """
}

for filename, query in queries.items():
    df = con.execute(query).df()
    output_path = OUTPUT_DIR / filename
    df.to_csv(output_path, index=False)
    print(f"Created: {filename} ({len(df):,} rows)")

print("\nPRODUCT AFFINITY SUMMARY")

summary = con.execute("""
    SELECT
        COUNT(DISTINCT user_id) AS customers_analyzed,
        COUNT(DISTINCT product_id) AS unique_products,
        COUNT(*) AS total_product_purchases,
        COUNT(DISTINCT department) AS departments_analyzed
    FROM customer_order_products
""").df()

print(summary.to_string(index=False))

summary.to_csv(
    OUTPUT_DIR / "customer_product_affinity_summary.csv",
    index=False
)

con.close()

print("\n===================================")
print("CUSTOMER PRODUCT AFFINITY COMPLETED")
print("===================================")