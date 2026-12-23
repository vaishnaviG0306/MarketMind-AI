
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/processed/instacart/instacart.duckdb"
OUTPUT_PATH = ROOT / "reports/generated/recommendations/personalized_recommendations_v3.csv"

TOP_POPULAR = 500
TOP_K = 5


def main():
    print("\n========== MARKETMIND AI ==========")
    print("PERSONALIZED RECOMMENDATION ENGINE V3")
    print("===================================\n")

    con = duckdb.connect(str(DB_PATH))

    print("Preparing customer purchase history...")

    con.execute("""
        CREATE OR REPLACE TEMP TABLE prior_user_products AS
        SELECT DISTINCT user_id, product_id
        FROM customer_order_products
        WHERE source = 'prior'
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE test_users AS
        SELECT DISTINCT user_id
        FROM customer_order_products
        WHERE source = 'train'
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE train_products AS
        SELECT DISTINCT user_id, product_id
        FROM customer_order_products
        WHERE source = 'train'
    """)

    print("Calculating customer department preferences...")

    con.execute("""
        CREATE OR REPLACE TEMP TABLE user_department_affinity AS
        WITH department_counts AS (
            SELECT
                user_id,
                department,
                COUNT(*) AS department_purchases
            FROM customer_order_products
            WHERE source = 'prior'
            GROUP BY user_id, department
        )
        SELECT
            user_id,
            department,
            department_purchases,
            department_purchases::DOUBLE
                / SUM(department_purchases) OVER (
                    PARTITION BY user_id
                ) AS department_affinity
        FROM department_counts
    """)

    print("Preparing popular products...")

    con.execute("""
        CREATE OR REPLACE TEMP TABLE popular_products AS
        SELECT
            product_id,
            ANY_VALUE(product_name) AS product_name,
            ANY_VALUE(department) AS department,
            COUNT(DISTINCT order_id) AS purchase_orders
        FROM customer_order_products
        WHERE source = 'prior'
        GROUP BY product_id
        ORDER BY purchase_orders DESC
        LIMIT ?
    """, [TOP_POPULAR])

    con.execute("""
        CREATE OR REPLACE TEMP TABLE popularity_scores AS
        SELECT
            product_id,
            product_name,
            department,
            purchase_orders,
            LN(1 + purchase_orders)
                / MAX(LN(1 + purchase_orders)) OVER ()
                AS popularity_score
        FROM popular_products
    """)

    print("Generating personalized recommendations...")

    con.execute("""
        CREATE OR REPLACE TEMP TABLE candidates AS
        SELECT
            u.user_id,
            p.product_id,
            p.product_name,
            p.department,
            p.purchase_orders,
            p.popularity_score,
            COALESCE(d.department_affinity, 0)
                AS department_affinity
        FROM test_users u
        CROSS JOIN popularity_scores p
        LEFT JOIN user_department_affinity d
            ON u.user_id = d.user_id
            AND p.department = d.department
        ANTI JOIN prior_user_products old
            ON old.user_id = u.user_id
            AND old.product_id = p.product_id
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE ranked_recommendations AS
        SELECT
            *,
            (
                0.60 * popularity_score
                + 0.40 * department_affinity
            ) AS personalized_score
        FROM candidates
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY user_id
            ORDER BY personalized_score DESC,
                     popularity_score DESC,
                     purchase_orders DESC
        ) <= ?
    """, [TOP_K])

    print("Calculating evaluation metrics...")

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
            LEFT JOIN ranked_recommendations r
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
            AVG(hits::DOUBLE / 5) AS precision_at_5,
            AVG(
                CASE WHEN actual_count > 0
                THEN hits::DOUBLE / actual_count
                ELSE 0 END
            ) AS recall_at_5,
            COUNT(*) FILTER (
                WHERE recommended_count > 0
            )::DOUBLE / COUNT(*) AS recommendation_coverage
        FROM user_metrics
    """).df()

    print("\nV3 EVALUATION RESULTS")
    print("-----------------------------------")
    print(metrics.to_string(index=False))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    con.execute("""
        COPY (
            SELECT
                user_id,
                product_id,
                product_name,
                department,
                recommendation_rank,
                popularity_score,
                department_affinity,
                personalized_score
            FROM (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY user_id
                        ORDER BY personalized_score DESC,
                                 popularity_score DESC,
                                 purchase_orders DESC
                    ) AS recommendation_rank
                FROM ranked_recommendations
            )
            ORDER BY user_id, recommendation_rank
        )
        TO ?
        (HEADER, DELIMITER ',')
    """, [str(OUTPUT_PATH)])

    print("\nSaved:", OUTPUT_PATH)

    con.close()

    print("\nPERSONALIZED RECOMMENDATION V3 COMPLETED")


if __name__ == "__main__":
    main()
