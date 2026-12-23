from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

DB_FILE = ROOT / "data" / "processed" / "instacart" / "instacart.duckdb"

RULES_FILE = (
    ROOT / "reports" / "generated" / "recommendations"
    / "prior_market_basket_association_rules.csv"
)

OUTPUT_DIR = ROOT / "reports" / "generated" / "recommendations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "hybrid_product_recommendations.csv"

con = duckdb.connect(str(DB_FILE))

rules = pd.read_csv(RULES_FILE)

con.register("rules_input", rules)

# Retrieve product popularity from prior orders.
popularity = con.execute("""
    SELECT
        product_id,
        COUNT(DISTINCT order_id) AS purchase_orders
    FROM customer_order_products
    WHERE source = 'prior'
    GROUP BY product_id
""").df()

# Map product names to their IDs and popularity values.
products = con.execute("""
    SELECT product_id, product_name
    FROM products
""").df()

con.close()

product_lookup = products.merge(
    popularity,
    on="product_id",
    how="left"
)

product_lookup["purchase_orders"] = (
    product_lookup["purchase_orders"].fillna(0)
)

name_to_id = dict(
    zip(product_lookup["product_name"], product_lookup["product_id"])
)

popularity_lookup = dict(
    zip(product_lookup["product_id"], product_lookup["purchase_orders"])
)

# Generate both recommendation directions.
forward = rules[
    [
        "product_a",
        "product_b",
        "confidence_a_to_b",
        "lift",
        "pair_order_count",
    ]
].rename(
    columns={
        "product_a": "input_product",
        "product_b": "recommended_product",
        "confidence_a_to_b": "confidence",
    }
)

reverse = rules[
    [
        "product_b",
        "product_a",
        "confidence_b_to_a",
        "lift",
        "pair_order_count",
    ]
].rename(
    columns={
        "product_b": "input_product",
        "product_a": "recommended_product",
        "confidence_b_to_a": "confidence",
    }
)

recommendations = pd.concat(
    [forward, reverse],
    ignore_index=True,
)

recommendations["input_product_id"] = (
    recommendations["input_product"].map(name_to_id)
)

recommendations["recommended_product_id"] = (
    recommendations["recommended_product"].map(name_to_id)
)

recommendations = recommendations.dropna(
    subset=["input_product_id", "recommended_product_id"]
)

recommendations["input_product_id"] = (
    recommendations["input_product_id"].astype(int)
)

recommendations["recommended_product_id"] = (
    recommendations["recommended_product_id"].astype(int)
)

recommendations["popularity"] = (
    recommendations["recommended_product_id"]
    .map(popularity_lookup)
    .fillna(0)
)

# Normalize popularity using log transformation.
recommendations["popularity_score"] = (
    recommendations["popularity"].apply(lambda x: __import__("math").log1p(x))
)

max_popularity = recommendations["popularity_score"].max()

if max_popularity > 0:
    recommendations["popularity_score"] /= max_popularity

# Normalize confidence and lift.
max_lift = recommendations["lift"].max()

recommendations["lift_score"] = (
    recommendations["lift"] / max_lift
    if max_lift > 0 else 0
)

# Hybrid score combines association and popularity signals.
recommendations["hybrid_score"] = (
    0.40 * recommendations["confidence"]
    + 0.30 * recommendations["lift_score"]
    + 0.20 * recommendations["popularity_score"]
    + 0.10 * (
        recommendations["pair_order_count"]
        / recommendations["pair_order_count"].max()
    )
)

recommendations = recommendations.sort_values(
    ["input_product_id", "hybrid_score"],
    ascending=[True, False],
)

recommendations = recommendations.drop_duplicates(
    ["input_product_id", "recommended_product_id"]
)

recommendations["recommendation_rank"] = (
    recommendations.groupby("input_product_id").cumcount() + 1
)

recommendations = recommendations[
    [
        "input_product",
        "recommended_product",
        "recommendation_rank",
        "confidence",
        "lift",
        "pair_order_count",
        "popularity",
        "hybrid_score",
    ]
]

recommendations.to_csv(OUTPUT_FILE, index=False)

print("\n========== MARKETMIND AI ==========")
print("HYBRID RECOMMENDATION ENGINE")
print("===================================")

print(f"\nAssociation rules: {len(rules):,}")
print(f"Hybrid recommendations: {len(recommendations):,}")
print(f"Unique input products: {recommendations['input_product'].nunique():,}")

print("\nTOP 10 HYBRID RECOMMENDATIONS")
print("-----------------------------------")
print(recommendations.head(10).to_string(index=False))

print(f"\nSaved: {OUTPUT_FILE}")

print("\n===================================")
print("HYBRID RECOMMENDATION ENGINE COMPLETED")
print("===================================")