from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

DB_FILE = ROOT / "data" / "processed" / "instacart" / "instacart.duckdb"

REC_FILE = (
    ROOT / "reports" / "generated" / "recommendations"
    / "prior_product_recommendations.csv"
)

OUTPUT_DIR = ROOT / "reports" / "generated" / "recommendations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "recommendation_baseline_comparison.csv"

TOP_K = 5

print("\n========== MARKETMIND AI ==========")
print("RECOMMENDATION BASELINE COMPARISON")
print("===================================")

recommendations = pd.read_csv(REC_FILE)

con = duckdb.connect(str(DB_FILE))

con.register("recommendation_input", recommendations)

# Prepare association-based recommendation candidates.
con.execute("""
    CREATE TEMP TABLE association_candidates AS
    SELECT
        p1.product_id AS input_product_id,
        p2.product_id AS recommended_product_id,
        r.confidence,
        r.lift,
        r.pair_order_count
    FROM recommendation_input r
    JOIN products p1
        ON r.input_product = p1.product_name
    JOIN products p2
        ON r.recommended_product = p2.product_name
""")

# Evaluate both approaches on the same prior-history and train-target customers.
results = []

for method in ["association", "popularity"]:

    if method == "association":

        candidate_sql = """
            SELECT
                h.user_id,
                r.recommended_product_id,
                MAX(r.confidence) AS score,
                MAX(r.lift) AS secondary_score,
                MAX(r.pair_order_count) AS tertiary_score

            FROM prior_products h

            JOIN association_candidates r
                ON h.product_id = r.input_product_id

            LEFT JOIN prior_products existing
                ON h.user_id = existing.user_id
               AND r.recommended_product_id = existing.product_id

            WHERE existing.product_id IS NULL

            GROUP BY h.user_id, r.recommended_product_id
        """

    else:

        candidate_sql = """
            SELECT
                u.user_id,
                p.product_id AS recommended_product_id,
                p.purchase_orders AS score,
                0.0 AS secondary_score,
                0 AS tertiary_score

            FROM test_users u

            CROSS JOIN popular_products p

            LEFT JOIN prior_products existing
                ON u.user_id = existing.user_id
               AND p.product_id = existing.product_id

            WHERE existing.product_id IS NULL
        """

    query = f"""
        WITH prior_products AS (
            SELECT DISTINCT user_id, product_id
            FROM customer_order_products
            WHERE source = 'prior'
        ),

        train_products AS (
            SELECT DISTINCT user_id, product_id
            FROM customer_order_products
            WHERE source = 'train'
        ),

        test_users AS (
            SELECT DISTINCT user_id
            FROM train_products
        ),

        popular_products AS (
            SELECT
                product_id,
                COUNT(DISTINCT order_id) AS purchase_orders
            FROM customer_order_products
            WHERE source = 'prior'
            GROUP BY product_id
            ORDER BY purchase_orders DESC
            LIMIT 500
        ),

        candidates AS (
            {candidate_sql}
        ),

        ranked_candidates AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY user_id
                    ORDER BY
                        score DESC,
                        secondary_score DESC,
                        tertiary_score DESC,
                        recommended_product_id
                ) AS recommendation_rank
            FROM candidates
        ),

        top_recommendations AS (
            SELECT *
            FROM ranked_candidates
            WHERE recommendation_rank <= {TOP_K}
        ),

        customer_metrics AS (
            SELECT
                u.user_id,

                COUNT(DISTINCT t.recommended_product_id)
                    AS recommendation_count,

                COUNT(DISTINCT CASE
                    WHEN actual.product_id IS NOT NULL
                    THEN t.recommended_product_id
                END) AS hit_count,

                COUNT(DISTINCT actual.product_id)
                    AS actual_product_count

            FROM test_users u

            LEFT JOIN top_recommendations t
                ON u.user_id = t.user_id

            LEFT JOIN train_products actual
                ON u.user_id = actual.user_id
               AND t.recommended_product_id = actual.product_id

            GROUP BY u.user_id
        )

        SELECT
            COUNT(*) AS total_test_customers,

            SUM(
                CASE WHEN recommendation_count > 0
                THEN 1 ELSE 0 END
            ) AS customers_with_recommendations,

            AVG(hit_count * 1.0 / {TOP_K})
                AS precision_at_5,

            AVG(
                CASE
                    WHEN actual_product_count > 0
                    THEN hit_count * 1.0 / actual_product_count
                    ELSE 0
                END
            ) AS recall_at_5,

            SUM(
                CASE WHEN recommendation_count > 0
                THEN 1.0 ELSE 0 END
            ) / COUNT(*) AS recommendation_coverage

        FROM customer_metrics
    """

    result = con.execute(query).df()
    result.insert(0, "method", method)

    results.append(result)

    print(f"\nCompleted: {method.title()}")

con.close()

comparison = pd.concat(results, ignore_index=True)

comparison.to_csv(OUTPUT_FILE, index=False)

print("\nBASELINE COMPARISON RESULTS")
print("-----------------------------------")
print(comparison.to_string(index=False))

print(f"\nSaved: {OUTPUT_FILE}")

print("\n===================================")
print("BASELINE COMPARISON COMPLETED")
print("===================================")