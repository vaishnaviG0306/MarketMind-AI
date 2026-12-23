from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[4]

DB_PATH = ROOT / "data" / "processed" / "instacart" / "instacart.duckdb"
OUTPUT_DIR = ROOT / "reports" / "generated" / "customer_intelligence"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(str(DB_PATH), read_only=True)

print("\n========== MARKETMIND AI ==========")
print("MARKET BASKET ANALYSIS")
print("===================================")

orders = con.execute("""
    SELECT order_id
    FROM customer_order_products
    GROUP BY order_id
    HAVING COUNT(DISTINCT product_id) >= 2
    ORDER BY hash(order_id)
    LIMIT 100000
""").df()

if orders.empty:
    raise RuntimeError("No eligible orders found.")

con.register("selected_orders", orders)

sample_size = len(orders)

pairs = con.execute(f"""
    WITH order_products AS (
        SELECT DISTINCT
            cop.order_id,
            cop.product_id,
            cop.product_name
        FROM customer_order_products cop
        INNER JOIN selected_orders so
            ON cop.order_id = so.order_id
    ),

    product_counts AS (
        SELECT
            product_id,
            product_name,
            COUNT(DISTINCT order_id) AS product_order_count
        FROM order_products
        GROUP BY product_id, product_name
    ),

    pair_counts AS (
        SELECT
            a.product_id AS product_a_id,
            a.product_name AS product_a,
            b.product_id AS product_b_id,
            b.product_name AS product_b,
            COUNT(*) AS pair_order_count
        FROM order_products a
        INNER JOIN order_products b
            ON a.order_id = b.order_id
           AND a.product_id < b.product_id
        GROUP BY
            a.product_id,
            a.product_name,
            b.product_id,
            b.product_name
        HAVING COUNT(*) >= 20
    )

    SELECT
        p.product_a_id,
        p.product_a,
        p.product_b_id,
        p.product_b,
        p.pair_order_count,
        ca.product_order_count AS product_a_order_count,
        cb.product_order_count AS product_b_order_count,

        ROUND(
            p.pair_order_count * 1.0 / {sample_size},
            6
        ) AS support,

        ROUND(
            p.pair_order_count * 1.0 / ca.product_order_count,
            6
        ) AS confidence_a_to_b,

        ROUND(
            p.pair_order_count * 1.0 / cb.product_order_count,
            6
        ) AS confidence_b_to_a,

        ROUND(
            (
                p.pair_order_count * 1.0 / {sample_size}
            ) /
            (
                (ca.product_order_count * 1.0 / {sample_size}) *
                (cb.product_order_count * 1.0 / {sample_size})
            ),
            4
        ) AS lift

    FROM pair_counts p

    INNER JOIN product_counts ca
        ON p.product_a_id = ca.product_id

    INNER JOIN product_counts cb
        ON p.product_b_id = cb.product_id

    ORDER BY lift DESC, pair_order_count DESC
    LIMIT 1000
""").df()

output_path = OUTPUT_DIR / "market_basket_association_rules.csv"
pairs.to_csv(output_path, index=False)

print(f"Orders analyzed: {sample_size:,}")
print(f"Association rules generated: {len(pairs):,}")
print(f"Saved: {output_path}")

if not pairs.empty:
    print("\nTOP 10 PRODUCT ASSOCIATIONS")

    print(
        pairs[
            [
                "product_a",
                "product_b",
                "pair_order_count",
                "support",
                "confidence_a_to_b",
                "confidence_b_to_a",
                "lift",
            ]
        ].head(10).to_string(index=False)
    )

con.close()

print("\n===================================")
print("MARKET BASKET ANALYSIS COMPLETED")
print("===================================")