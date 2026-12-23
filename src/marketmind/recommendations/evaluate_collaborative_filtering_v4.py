from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/processed/instacart/instacart.duckdb"
V4_PATH = ROOT / "reports/generated/recommendations/collaborative_filtering_v4.csv"
V3_PATH = ROOT / "reports/generated/recommendations/personalized_recommendations_v3.csv"
OUTPUT_PATH = ROOT / "reports/generated/recommendations/collaborative_filtering_v4_comparison.csv"

TOP_K = 5
POPULAR_LIMIT = 500


def calculate_metrics(con, method):

    con.execute("DROP TABLE IF EXISTS top_recommendations")

    if method == "popularity":

        con.execute("""
            CREATE TEMP TABLE top_recommendations AS
            SELECT user_id, product_id
            FROM (
                SELECT
                    u.user_id,
                    p.product_id,
                    ROW_NUMBER() OVER (
                        PARTITION BY u.user_id
                        ORDER BY p.purchase_orders DESC, p.product_id
                    ) AS recommendation_rank
                FROM test_users u
                CROSS JOIN popular_products p
                ANTI JOIN prior_products old
                    ON old.user_id = u.user_id
                    AND old.product_id = p.product_id
            )
            WHERE recommendation_rank <= ?
        """, [TOP_K])

    elif method == "personalized_v3":

        con.execute("""
            CREATE TEMP TABLE top_recommendations AS
            SELECT user_id, product_id
            FROM personalized_v3
            WHERE recommendation_rank <= ?
        """, [TOP_K])

    elif method == "collaborative_v4":

        con.execute("""
            CREATE TEMP TABLE top_recommendations AS

            SELECT user_id, product_id
            FROM (
                SELECT
                    p.user_id,
                    r.recommended_product_id AS product_id,

                    SUM(r.similarity_score) AS recommendation_score,

                    SUM(r.common_customers) AS total_common_customers,

                    ROW_NUMBER() OVER (
                        PARTITION BY p.user_id
                        ORDER BY
                            SUM(r.similarity_score) DESC,
                            SUM(r.common_customers) DESC,
                            r.recommended_product_id
                    ) AS recommendation_rank

                FROM prior_products p

                INNER JOIN v4_rules r
                    ON p.product_id = r.input_product_id

                ANTI JOIN prior_products old
                    ON old.user_id = p.user_id
                    AND old.product_id = r.recommended_product_id

                GROUP BY
                    p.user_id,
                    r.recommended_product_id
            )

            WHERE recommendation_rank <= ?
        """, [TOP_K])

    return con.execute("""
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
                CASE
                    WHEN actual_count > 0
                    THEN hits::DOUBLE / actual_count
                    ELSE 0
                END
            ) AS recall_at_5,

            COUNT(*) FILTER (
                WHERE recommended_count > 0
            )::DOUBLE / COUNT(*) AS recommendation_coverage

        FROM user_metrics

    """, [TOP_K]).df()


def main():

    print("\n========== MARKETMIND AI ==========")
    print("COLLABORATIVE FILTERING V4 EVALUATION")
    print("===================================\n")

    con = duckdb.connect(str(DB_PATH))

    print("Loading product mappings...")

    products = con.execute("""
        SELECT product_id, product_name
        FROM products
    """).df()

    name_to_id = dict(
        zip(products["product_name"], products["product_id"])
    )

    print("Loading V4 recommendations...")

    v4 = pd.read_csv(V4_PATH)

    v4["input_product_id"] = v4["input_product"].map(name_to_id)

    v4["recommended_product_id"] = (
        v4["recommended_product"].map(name_to_id)
    )

    v4 = v4.dropna(
        subset=["input_product_id", "recommended_product_id"]
    )

    v4["input_product_id"] = v4["input_product_id"].astype(int)

    v4["recommended_product_id"] = (
        v4["recommended_product_id"].astype(int)
    )

    v4 = v4[
        [
            "input_product_id",
            "recommended_product_id",
            "similarity_score",
            "common_customers"
        ]
    ]

    con.register("v4_df", v4)

    con.execute("""
        CREATE TEMP TABLE v4_rules AS
        SELECT * FROM v4_df
    """)

    print("Loading Personalized V3 recommendations...")

    v3 = pd.read_csv(V3_PATH)

    v3 = v3[
        ["user_id", "product_id", "recommendation_rank"]
    ]

    con.register("v3_df", v3)

    con.execute("""
        CREATE TEMP TABLE personalized_v3 AS
        SELECT * FROM v3_df
    """)

    print("Preparing evaluation dataset...")

    con.execute("""
        CREATE TEMP TABLE prior_products AS
        SELECT DISTINCT
            user_id,
            product_id
        FROM customer_order_products
        WHERE source = 'prior'
    """)

    con.execute("""
        CREATE TEMP TABLE train_products AS
        SELECT DISTINCT
            user_id,
            product_id
        FROM customer_order_products
        WHERE source = 'train'
    """)

    con.execute("""
        CREATE TEMP TABLE test_users AS
        SELECT DISTINCT user_id
        FROM train_products
    """)

    con.execute("""
        CREATE TEMP TABLE popular_products AS
        SELECT
            product_id,
            COUNT(DISTINCT order_id) AS purchase_orders
        FROM customer_order_products
        WHERE source = 'prior'
        GROUP BY product_id
        ORDER BY purchase_orders DESC
        LIMIT ?
    """, [POPULAR_LIMIT])

    print("Evaluating three recommendation models...")

    results = []

    for method in [
        "popularity",
        "personalized_v3",
        "collaborative_v4"
    ]:

        metrics = calculate_metrics(con, method)

        metrics.insert(0, "method", method)

        results.append(metrics)

        print("Completed:", method)

    comparison = pd.concat(
        results,
        ignore_index=True
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nTHREE-MODEL COMPARISON")
    print("-----------------------------------")

    print(
        comparison.to_string(index=False)
    )

    print("\nSaved:", OUTPUT_PATH)

    con.close()

    print("\nCOLLABORATIVE FILTERING V4 EVALUATION COMPLETED")


if __name__ == "__main__":
    main()