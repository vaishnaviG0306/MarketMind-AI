
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/processed/instacart/instacart.duckdb"
ASSOCIATION_PATH = ROOT / "reports/generated/recommendations/prior_product_recommendations.csv"
V2_PATH = ROOT / "reports/generated/recommendations/hybrid_product_recommendations_v2.csv"
OUTPUT_PATH = ROOT / "reports/generated/recommendations/hybrid_v2_model_comparison.csv"

TOP_K = 5
POPULAR_LIMIT = 500


def main():
    print("\n========== MARKETMIND AI ==========")
    print("HYBRID V2 RECOMMENDATION EVALUATION")
    print("===================================\n")

    con = duckdb.connect(str(DB_PATH))

    association = pd.read_csv(ASSOCIATION_PATH)
    hybrid = pd.read_csv(V2_PATH)

    products = con.execute("""
        SELECT product_id, product_name
        FROM products
    """).df()

    name_to_id = dict(
        zip(products["product_name"], products["product_id"])
    )

    association["input_id"] = association["input_product"].map(name_to_id)
    association["recommended_id"] = association["recommended_product"].map(name_to_id)

    hybrid["input_id"] = hybrid["input_product"].map(name_to_id)
    hybrid["recommended_id"] = hybrid["recommended_product"].map(name_to_id)

    association = association.dropna(subset=["input_id", "recommended_id"])
    hybrid = hybrid.dropna(subset=["input_id", "recommended_id"])

    association["input_id"] = association["input_id"].astype(int)
    association["recommended_id"] = association["recommended_id"].astype(int)

    hybrid["input_id"] = hybrid["input_id"].astype(int)
    hybrid["recommended_id"] = hybrid["recommended_id"].astype(int)

    association = association[
        ["input_id", "recommended_id", "confidence", "lift", "pair_order_count"]
    ]

    hybrid = hybrid[
        ["input_id", "recommended_id", "hybrid_score", "lift", "pair_order_count"]
    ]

    con.register("association_df", association)
    con.register("hybrid_df", hybrid)

    con.execute("CREATE OR REPLACE TEMP TABLE association_rules AS SELECT * FROM association_df")
    con.execute("CREATE OR REPLACE TEMP TABLE hybrid_rules AS SELECT * FROM hybrid_df")

    con.execute("""
        CREATE OR REPLACE TEMP TABLE prior_products AS
        SELECT DISTINCT user_id, product_id
        FROM customer_order_products
        WHERE source = 'prior'
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE train_products AS
        SELECT DISTINCT user_id, product_id
        FROM customer_order_products
        WHERE source = 'train'
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE test_users AS
        SELECT DISTINCT user_id
        FROM train_products
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE popular_products AS
        SELECT product_id,
               COUNT(DISTINCT order_id) AS purchase_orders
        FROM customer_order_products
        WHERE source = 'prior'
        GROUP BY product_id
        ORDER BY purchase_orders DESC
        LIMIT ?
    """, [POPULAR_LIMIT])

    def evaluate(method):
        if method == "association":
            candidate_sql = """
                SELECT
                    p.user_id,
                    r.recommended_id AS product_id,
                    MAX(r.confidence) AS score,
                    MAX(r.lift) AS secondary_score,
                    MAX(r.pair_order_count) AS tertiary_score
                FROM prior_products p
                JOIN association_rules r
                  ON p.product_id = r.input_id
                ANTI JOIN prior_products old
                  ON old.user_id = p.user_id
                 AND old.product_id = r.recommended_id
                GROUP BY p.user_id, r.recommended_id
            """

        elif method == "hybrid_v2":
            candidate_sql = """
                SELECT
                    p.user_id,
                    r.recommended_id AS product_id,
                    MAX(r.hybrid_score) AS score,
                    MAX(r.lift) AS secondary_score,
                    MAX(r.pair_order_count) AS tertiary_score
                FROM prior_products p
                JOIN hybrid_rules r
                  ON p.product_id = r.input_id
                ANTI JOIN prior_products old
                  ON old.user_id = p.user_id
                 AND old.product_id = r.recommended_id
                GROUP BY p.user_id, r.recommended_id
            """

        else:
            candidate_sql = """
                SELECT
                    u.user_id,
                    p.product_id,
                    p.purchase_orders AS score,
                    0 AS secondary_score,
                    0 AS tertiary_score
                FROM test_users u
                CROSS JOIN popular_products p
                ANTI JOIN prior_products old
                  ON old.user_id = u.user_id
                 AND old.product_id = p.product_id
            """

        con.execute("DROP TABLE IF EXISTS candidates")
        con.execute(f"""
            CREATE TEMP TABLE candidates AS
            {candidate_sql}
        """)

        con.execute("""
            CREATE OR REPLACE TEMP TABLE ranked AS
            SELECT
                user_id,
                product_id,
                ROW_NUMBER() OVER (
                    PARTITION BY user_id
                    ORDER BY score DESC,
                             secondary_score DESC,
                             tertiary_score DESC,
                             product_id
                ) AS recommendation_rank
            FROM candidates
        """)

        con.execute("""
            CREATE OR REPLACE TEMP TABLE top_recommendations AS
            SELECT user_id, product_id
            FROM ranked
            WHERE recommendation_rank <= ?
        """, [TOP_K])

        metrics = con.execute("""
            WITH user_metrics AS (
                SELECT
                    u.user_id,
                    COUNT(DISTINCT r.product_id) AS recommended_count,
                    COUNT(DISTINCT t.product_id) AS actual_count,
                    COUNT(DISTINCT CASE
                        WHEN t.product_id IS NOT NULL
                        THEN r.product_id
                    END) AS hits
                FROM test_users u
                LEFT JOIN top_recommendations r
                    ON u.user_id = r.user_id
                LEFT JOIN train_products t
                    ON u.user_id = t.user_id
                   AND r.product_id = t.product_id
                GROUP BY u.user_id
            )
            SELECT
                COUNT(*) AS total_test_customers,
                COUNT(*) FILTER (
                    WHERE recommended_count > 0
                ) AS customers_with_recommendations,
                AVG(hits::DOUBLE / ?) AS precision_at_5,
                AVG(
                    CASE WHEN actual_count > 0
                    THEN hits::DOUBLE / actual_count
                    ELSE 0 END
                ) AS recall_at_5,
                COUNT(*) FILTER (
                    WHERE recommended_count > 0
                )::DOUBLE / COUNT(*) AS recommendation_coverage
            FROM user_metrics
        """, [TOP_K]).df()

        metrics.insert(0, "method", method)

        print(f"Completed: {method}")

        return metrics

    results = pd.concat([
        evaluate("association"),
        evaluate("popularity"),
        evaluate("hybrid_v2")
    ], ignore_index=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nTHREE-MODEL COMPARISON")
    print("-----------------------------------")
    print(results.to_string(index=False))
    print("\nSaved:", OUTPUT_PATH)

    con.close()

    print("\nHYBRID V2 EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
