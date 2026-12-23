from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

INPUT_DIR = ROOT / "reports" / "generated" / "customer_intelligence"
OUTPUT_DIR = ROOT / "reports" / "generated" / "recommendations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = INPUT_DIR / "market_basket_association_rules.csv"

rules = pd.read_csv(INPUT_FILE)

if rules.empty:
    raise ValueError("No market basket association rules found.")

required_columns = {
    "product_a",
    "product_b",
    "pair_order_count",
    "support",
    "confidence_a_to_b",
    "confidence_b_to_a",
    "lift",
}

missing = required_columns - set(rules.columns)

if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Create directional recommendations: A recommends B.
recommendations = pd.concat(
    [
        rules[
            [
                "product_a",
                "product_b",
                "pair_order_count",
                "support",
                "confidence_a_to_b",
                "lift",
            ]
        ].rename(
            columns={
                "product_a": "input_product",
                "product_b": "recommended_product",
                "confidence_a_to_b": "confidence",
            }
        ),
        rules[
            [
                "product_b",
                "product_a",
                "pair_order_count",
                "support",
                "confidence_b_to_a",
                "lift",
            ]
        ].rename(
            columns={
                "product_b": "input_product",
                "product_a": "recommended_product",
                "confidence_b_to_a": "confidence",
            }
        ),
    ],
    ignore_index=True,
)

# Rank recommendations using confidence, lift and pair frequency.
recommendations = recommendations.sort_values(
    ["input_product", "confidence", "lift", "pair_order_count"],
    ascending=[True, False, False, False],
)

recommendations = recommendations.drop_duplicates(
    subset=["input_product", "recommended_product"]
)

recommendations["recommendation_rank"] = (
    recommendations.groupby("input_product").cumcount() + 1
)

recommendations = recommendations[
    [
        "input_product",
        "recommended_product",
        "recommendation_rank",
        "pair_order_count",
        "support",
        "confidence",
        "lift",
    ]
]

output_file = OUTPUT_DIR / "product_recommendations.csv"

recommendations.to_csv(output_file, index=False)

print("\n========== MARKETMIND AI ==========")
print("PRODUCT RECOMMENDATION ENGINE")
print("===================================")
print(f"\nAssociation rules loaded: {len(rules):,}")
print(f"Directional recommendations: {len(recommendations):,}")
print(f"Unique input products: {recommendations['input_product'].nunique():,}")
print(f"Saved: {output_file}")

print("\nTOP 10 PRODUCT RECOMMENDATIONS")
print("-----------------------------------")

print(
    recommendations.head(10).to_string(index=False)
)

print("\n===================================")
print("PRODUCT RECOMMENDATION ENGINE COMPLETED")
print("===================================")