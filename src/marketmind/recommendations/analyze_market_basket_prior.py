from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[3]

DB_FILE = ROOT / "data" / "processed" / "instacart" / "instacart.duckdb"
OUTPUT_DIR = ROOT / "reports" / "generated" / "recommendations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "prior_market_basket_association_rules.csv"

SAMPLE_SIZE = 100_000
MIN_PAIR_COUNT = 20
MAX_RULES = 1000

con = duckdb.connect(str(DB_FILE), read_only=True)

print("\n========== MARKETMIND AI ==========")
print("PRIOR-ONLY MARKET BASKET ANALYSIS")
print("===================================")

# Select eligible prior orders using deterministic hash sampling.
con.execute(f"""
    CREATE TEMP TABLE sampled_prior_orders AS
    SELECT order_id
    FROM customer_order_products
    WHERE source = 'prior'
    GROUP BY order_id
    HAVING COUNT(DISTINCT product_id) >= 2
    ORDER BY hash(order_id)
    LIMIT {SAMPLE_SIZE}
""")

sample_count = con.execute("""
    SELECT COUNT(*) FROM sampled_prior_orders
""").fetchone()[0]

print(f"\nPrior orders sampled: {sample_count:,}")

if sample_count == 0:
    con.close()
    raise ValueError("No eligible prior orders found.")

# Create distinct product pairs from the same prior order.
con.execute("""
    CREATE TEMP TABLE prior_pairs AS
    SELECT
        a.product_id AS product_a_id,
        b.product_id AS product_b_id,
        COUNT(DISTINCT a.order_id) AS pair_order_count
    FROM customer_order_products a
    JOIN sampled_prior_orders s
        ON a.order_id = s.order_id
    JOIN customer_order_products b
        ON a.order_id = b.order_id
       AND a.product_id < b.product_id
    WHERE a.source = 'prior'
      AND b.source = 'prior'
    GROUP BY a.product_id, b.product_id
    HAVING COUNT(DISTINCT a.order_id) >= ?
""", [MIN_PAIR_COUNT])

# Count each product's occurrence in the sampled prior orders.
con.execute("""
    CREATE TEMP TABLE prior_product_counts AS
    SELECT
        cop.product_id,
        COUNT(DISTINCT cop.order_id) AS product_order_count
    FROM customer_order_products cop
    JOIN sampled_prior_orders s
        ON cop.order_id = s.order_id
    WHERE cop.source = 'prior'
    GROUP BY cop.product_id
""")

# Calculate support, directional confidence and lift.
rules = con.execute("""
    SELECT
        pa.product_name AS product_a,
        pb.product_name AS product_b,
        pairs.pair_order_count,
        pairs.pair_order_count * 1.0 / ? AS support,
        count_a.product_order_count * 1.0 / ? AS product_a_support,
        count_b.product_order_count * 1.0 / ? AS product_b_support,

        pairs.pair_order_count * 1.0
            / count_a.product_order_count AS confidence_a_to_b,

        pairs.pair_order_count * 1.0
            / count_b.product_order_count AS confidence_b_to_a,

        (pairs.pair_order_count * 1.0 / ?)
            /
        (
            (count_a.product_order_count * 1.0 / ?)
            *
            (count_b.product_order_count * 1.0 / ?)
        ) AS lift

    FROM prior_pairs pairs

    JOIN prior_product_counts count_a
        ON pairs.product_a_id = count_a.product_id

    JOIN prior_product_counts count_b
        ON pairs.product_b_id = count_b.product_id

    JOIN products pa
        ON pairs.product_a_id = pa.product_id

    JOIN products pb
        ON pairs.product_b_id = pb.product_id

    ORDER BY lift DESC, pairs.pair_order_count DESC
    LIMIT ?
""", [
    sample_count,
    sample_count,
    sample_count,
    sample_count,
    sample_count,
    sample_count,
    MAX_RULES,
]).df()

con.close()

if rules.empty:
    raise ValueError("No prior-only association rules generated.")

rules.to_csv(OUTPUT_FILE, index=False)

print(f"Association rules generated: {len(rules):,}")
print(f"Minimum pair occurrence: {MIN_PAIR_COUNT}")
print(f"Saved: {OUTPUT_FILE}")

print("\nTOP 10 PRIOR-ONLY ASSOCIATIONS")
print("-----------------------------------")
print(rules.head(10).to_string(index=False))

print("\n===================================")
print("PRIOR-ONLY MARKET BASKET ANALYSIS COMPLETED")
print("===================================")