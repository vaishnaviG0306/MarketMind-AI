from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[4]
DB_PATH = ROOT / "data" / "processed" / "instacart" / "instacart.duckdb"
OUTPUT_DIR = ROOT / "reports" / "generated" / "customer_intelligence"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(str(DB_PATH), read_only=True)

print("\n========== MARKETMIND AI ==========")
print("CUSTOMER PURCHASE BEHAVIOR ANALYSIS")
print("===================================")

queries = {
    "customer_order_frequency.csv": """
        SELECT total_orders, COUNT(*) AS customer_count
        FROM customer_summary
        GROUP BY total_orders
        ORDER BY total_orders
    """,

    "customer_basket_size_distribution.csv": """
        SELECT
            CAST(FLOOR(avg_basket_size) AS INTEGER) AS basket_size,
            COUNT(*) AS customer_count
        FROM customer_summary
        GROUP BY basket_size
        ORDER BY basket_size
    """,

    "customer_reorder_behavior.csv": """
        SELECT
            CASE
                WHEN avg_reorder_ratio < 0.25 THEN 'Low'
                WHEN avg_reorder_ratio < 0.50 THEN 'Moderate'
                WHEN avg_reorder_ratio < 0.75 THEN 'High'
                ELSE 'Very High'
            END AS reorder_category,
            COUNT(*) AS customer_count,
            ROUND(AVG(avg_reorder_ratio), 4) AS average_reorder_ratio
        FROM customer_summary
        GROUP BY reorder_category
        ORDER BY average_reorder_ratio
    """,

    "customer_order_day_patterns.csv": """
        SELECT
            order_dow,
            COUNT(*) AS total_orders
        FROM customer_orders
        GROUP BY order_dow
        ORDER BY order_dow
    """,

    "customer_order_hour_patterns.csv": """
        SELECT
            order_hour_of_day AS order_hour,
            COUNT(*) AS total_orders
        FROM customer_orders
        GROUP BY order_hour
        ORDER BY order_hour
    """
}

for filename, query in queries.items():
    df = con.execute(query).df()
    output_path = OUTPUT_DIR / filename
    df.to_csv(output_path, index=False)
    print(f"Created: {filename} ({len(df):,} rows)")

summary = con.execute("""
    SELECT
        COUNT(*) AS total_customers,
        ROUND(AVG(total_orders), 2) AS avg_orders_per_customer,
        ROUND(AVG(avg_basket_size), 2) AS avg_basket_size,
        ROUND(AVG(avg_reorder_ratio), 4) AS avg_reorder_ratio
    FROM customer_summary
""").df()

summary_path = OUTPUT_DIR / "customer_purchase_behavior_summary.csv"
summary.to_csv(summary_path, index=False)

print("\nCUSTOMER SUMMARY")
print(summary.to_string(index=False))

con.close()

print("\n===================================")
print("CUSTOMER BEHAVIOR ANALYSIS COMPLETED")
print("===================================")