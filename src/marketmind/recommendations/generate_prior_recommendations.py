from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    ROOT / "reports" / "generated" / "recommendations"
    / "prior_market_basket_association_rules.csv"
)

OUTPUT_DIR = ROOT / "reports" / "generated" / "recommendations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rules = pd.read_csv(INPUT_FILE)

if rules.empty:
    raise ValueError("No prior-only association rules found.")

# Generate A -> B recommendations.
forward = rules[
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
)

# Generate B -> A recommendations.
reverse = rules[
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
)

recommendations = pd.concat(
    [forward, reverse],
    ignore_index=True,
)

recommendations = recommendations.sort_values(
    ["input_product", "confidence", "lift", "pair_order_count"],
    ascending=[True, False, False, False],
)

recommendations = recommendations.drop_duplicates(
    ["input_product", "recommended_product"]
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

output_file = OUTPUT_DIR / "prior_product_recommendations.csv"

recommendations.to_csv(output_file, index=False)

print("\n========== MARKETMIND AI ==========")
print("PRIOR-ONLY PRODUCT RECOMMENDATIONS")
print("===================================")
print(f"\nRules loaded: {len(rules):,}")
print(f"Recommendations generated: {len(recommendations):,}")
print(f"Unique input products: {recommendations['input_product'].nunique():,}")
print(f"Saved: {output_file}")

print("\nTOP 10 RECOMMENDATIONS")
print("-----------------------------------")
print(recommendations.head(10).to_string(index=False))

print("\n===================================")
print("PRIOR-ONLY RECOMMENDATIONS COMPLETED")
print("===================================")