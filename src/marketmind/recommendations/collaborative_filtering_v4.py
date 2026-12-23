
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/processed/instacart/instacart.duckdb"
OUTPUT_PATH = ROOT / "reports/generated/recommendations/collaborative_filtering_v4.csv"

TOP_PRODUCTS = 2000
TOP_SIMILAR = 20
MIN_COMMON_CUSTOMERS = 3


def main():
    print("\n========== MARKETMIND AI ==========")
    print("COLLABORATIVE FILTERING V4")
    print("===================================\n")

    con = duckdb.connect(str(DB_PATH), read_only=True)

    print("Selecting popular products...")

    products = con.execute("""
        SELECT
            product_id,
            ANY_VALUE(product_name) AS product_name,
            COUNT(DISTINCT order_id) AS purchase_orders
        FROM customer_order_products
        WHERE source = 'prior'
        GROUP BY product_id
        ORDER BY purchase_orders DESC
        LIMIT ?
    """, [TOP_PRODUCTS]).df()

    product_ids = products["product_id"].tolist()

    print("Selected products:", len(product_ids))
    print("Loading customer purchase history...")

    con.register(
        "selected_products",
        pd.DataFrame({"product_id": product_ids})
    )

    interactions = con.execute("""
        SELECT DISTINCT
            c.user_id,
            c.product_id
        FROM customer_order_products c
        INNER JOIN selected_products p
            ON c.product_id = p.product_id
        WHERE c.source = 'prior'
    """).df()

    con.close()

    print("Customer-product interactions:", len(interactions))

    print("Building sparse customer-product matrix...")

    user_codes, users = pd.factorize(interactions["user_id"])
    product_codes, selected_ids = pd.factorize(interactions["product_id"])

    matrix = csr_matrix(
        (
            np.ones(len(interactions), dtype=np.float32),
            (user_codes, product_codes)
        ),
        shape=(len(users), len(selected_ids)),
        dtype=np.float32
    )

    matrix.data[:] = 1.0

    print("Matrix shape:", matrix.shape)
    print("Calculating product similarities...")

    item_matrix = matrix.T.tocsr()

    cooccurrence = (item_matrix @ item_matrix.T).tocoo()

    item_counts = np.asarray(
        item_matrix.sum(axis=1)
    ).ravel()

    similarities = []

    for source, target, common_users in zip(
        cooccurrence.row,
        cooccurrence.col,
        cooccurrence.data
    ):
        if source == target:
            continue

        if common_users < MIN_COMMON_CUSTOMERS:
            continue

        similarity = common_users / (
            np.sqrt(item_counts[source] * item_counts[target])
        )

        similarities.append((
            selected_ids[source],
            selected_ids[target],
            float(similarity),
            int(common_users)
        ))

    similarity_df = pd.DataFrame(
        similarities,
        columns=[
            "input_product_id",
            "recommended_product_id",
            "similarity_score",
            "common_customers"
        ]
    )

    print("Filtering top similar products...")

    similarity_df = similarity_df.sort_values(
        ["input_product_id", "similarity_score", "common_customers"],
        ascending=[True, False, False]
    )

    similarity_df = (
        similarity_df.groupby("input_product_id")
        .head(TOP_SIMILAR)
        .reset_index(drop=True)
    )

    product_names = products.set_index("product_id")["product_name"]

    similarity_df["input_product"] = (
        similarity_df["input_product_id"].map(product_names)
    )

    similarity_df["recommended_product"] = (
        similarity_df["recommended_product_id"].map(product_names)
    )

    similarity_df["recommendation_rank"] = (
        similarity_df.groupby("input_product_id").cumcount() + 1
    )

    output_columns = [
        "input_product",
        "recommended_product",
        "recommendation_rank",
        "similarity_score",
        "common_customers"
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    similarity_df[output_columns].to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nCOLLABORATIVE FILTERING SUMMARY")
    print("-----------------------------------")
    print("Products analyzed:", len(selected_ids))
    print("Customer interactions:", len(interactions))
    print("Product recommendations:", len(similarity_df))

    print("\nTop recommendations:")
    print(
        similarity_df[output_columns]
        .head(15)
        .to_string(index=False)
    )

    print("\nSaved:", OUTPUT_PATH)
    print("\nCOLLABORATIVE FILTERING V4 COMPLETED")


if __name__ == "__main__":
    main()
