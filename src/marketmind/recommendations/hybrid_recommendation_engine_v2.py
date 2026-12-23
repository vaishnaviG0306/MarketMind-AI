
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/processed/instacart/instacart.duckdb"
RULES_PATH = ROOT / "reports/generated/recommendations/prior_market_basket_association_rules.csv"
OUTPUT_PATH = ROOT / "reports/generated/recommendations/hybrid_product_recommendations_v2.csv"

TOP_POPULAR = 500
TOP_ASSOCIATION = 20
TOP_RECOMMENDATIONS = 10

ASSOCIATION_WEIGHT = 0.60
POPULARITY_WEIGHT = 0.40


def main():
    print("\n========== MARKETMIND AI ==========")
    print("HYBRID RECOMMENDATION ENGINE V2")
    print("===================================\n")

    con = duckdb.connect(str(DB_PATH), read_only=True)

    rules = pd.read_csv(RULES_PATH)

    products = con.execute("""
        SELECT product_id, product_name
        FROM products
    """).df()

    popularity = con.execute("""
        SELECT
            product_id,
            COUNT(DISTINCT order_id) AS purchase_orders
        FROM customer_order_products
        WHERE source = 'prior'
        GROUP BY product_id
        ORDER BY purchase_orders DESC
        LIMIT ?
    """, [TOP_POPULAR]).df()

    product_to_id = dict(
        zip(products["product_name"], products["product_id"])
    )

    id_to_name = dict(
        zip(products["product_id"], products["product_name"])
    )

    popularity["popularity_score"] = (
        np.log1p(popularity["purchase_orders"])
        / np.log1p(popularity["purchase_orders"].max())
    )

    popularity_map = dict(
        zip(popularity["product_id"], popularity["popularity_score"])
    )

    rules["input_id"] = rules["product_a"].map(product_to_id)
    rules["recommended_id"] = rules["product_b"].map(product_to_id)

    reverse = rules.copy()
    reverse["input_id"] = rules["recommended_id"]
    reverse["recommended_id"] = rules["input_id"]
    reverse["confidence"] = rules["confidence_b_to_a"]

    rules["confidence"] = rules["confidence_a_to_b"]

    rules = pd.concat([rules, reverse], ignore_index=True)
    rules = rules.dropna(subset=["input_id", "recommended_id"])

    rules["input_id"] = rules["input_id"].astype(int)
    rules["recommended_id"] = rules["recommended_id"].astype(int)

    rules = rules[
        rules["input_id"] != rules["recommended_id"]
    ]

    rules["popularity_score"] = (
        rules["recommended_id"].map(popularity_map).fillna(0)
    )

    rules["association_score"] = (
        rules["confidence"].clip(0, 1)
    )

    rules["hybrid_score"] = (
        ASSOCIATION_WEIGHT * rules["association_score"]
        + POPULARITY_WEIGHT * rules["popularity_score"]
    )

    rules = rules.sort_values(
        ["input_id", "hybrid_score", "pair_order_count"],
        ascending=[True, False, False]
    )

    rules = rules.groupby("input_id").head(TOP_ASSOCIATION)

    # Add popular products as fallback candidates.
    popular_ids = popularity["product_id"].tolist()

    fallback_rows = []

    for input_id in rules["input_id"].unique():
        for recommended_id in popular_ids:
            if input_id == recommended_id:
                continue

            fallback_rows.append({
                "input_id": input_id,
                "recommended_id": recommended_id,
                "confidence": 0.0,
                "lift": 0.0,
                "pair_order_count": 0,
                "popularity_score": popularity_map.get(
                    recommended_id, 0
                ),
                "association_score": 0.0,
                "hybrid_score": (
                    POPULARITY_WEIGHT
                    * popularity_map.get(recommended_id, 0)
                )
            })

    fallback = pd.DataFrame(fallback_rows)

    candidates = pd.concat(
        [rules, fallback],
        ignore_index=True
    )

    candidates = candidates.drop_duplicates(
        ["input_id", "recommended_id"],
        keep="first"
    )

    candidates = candidates.sort_values(
        ["input_id", "hybrid_score", "pair_order_count"],
        ascending=[True, False, False]
    )

    candidates["recommendation_rank"] = (
        candidates.groupby("input_id").cumcount() + 1
    )

    candidates = candidates[
        candidates["recommendation_rank"] <= TOP_RECOMMENDATIONS
    ].copy()

    candidates["input_product"] = (
        candidates["input_id"].map(id_to_name)
    )

    candidates["recommended_product"] = (
        candidates["recommended_id"].map(id_to_name)
    )

    output_columns = [
        "input_product",
        "recommended_product",
        "recommendation_rank",
        "confidence",
        "lift",
        "pair_order_count",
        "popularity_score",
        "hybrid_score"
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    candidates[output_columns].to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("Association candidates:", len(rules))
    print("Popular products used:", len(popular_ids))
    print("Final recommendations:", len(candidates))
    print("\nTop recommendations:")
    print(candidates[output_columns].head(15).to_string(index=False))

    print("\nSaved:", OUTPUT_PATH)

    con.close()

    print("\nHYBRID RECOMMENDATION V2 COMPLETED")


if __name__ == "__main__":
    main()
