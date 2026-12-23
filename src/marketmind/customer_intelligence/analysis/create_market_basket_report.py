from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = ROOT / "reports" / "generated" / "customer_intelligence"

df = pd.read_csv(
    DATA_DIR / "market_basket_association_rules.csv"
)

if df.empty:
    raise ValueError("Market basket association results are empty.")

top_lift = df.nlargest(20, "lift")
top_pairs = df.nlargest(20, "pair_order_count")

report = [
    "# MarketMind AI",
    "## Market Basket Analysis Report",
    "",
    "### 1. Project Overview",
    "",
    "This module identifies products frequently purchased together "
    "using historical Instacart order data and association metrics.",
    "",
    "### 2. Dataset and Sampling",
    "",
    "- Dataset: Instacart Market Basket Analysis",
    "- Orders analyzed: 100,000 eligible orders",
    "- Sampling: Deterministic hash-based selection of eligible order IDs",
    f"- Product associations retained: {len(df):,}",
    "- Minimum pair occurrence threshold: 20 orders",
    "",
    "### 3. Association Metrics",
    "",
    "- Support: Proportion of sampled orders containing both products.",
    "- Confidence (A to B): Proportion of orders containing A that also contain B.",
    "- Confidence (B to A): Proportion of orders containing B that also contain A.",
    "- Lift: Ratio of observed pair support to the support expected if the products were independent.",
    "",
    "### 4. Top 20 Associations by Lift",
    "",
    top_lift[
        [
            "product_a",
            "product_b",
            "pair_order_count",
            "support",
            "confidence_a_to_b",
            "confidence_b_to_a",
            "lift",
        ]
    ].to_markdown(index=False),
    "",
    "![Top Associations by Lift](../../figures/customer_intelligence/market_basket_top_lift.png)",
    "",
    "### 5. Top 20 Frequently Co-Purchased Pairs",
    "",
    top_pairs[
        [
            "product_a",
            "product_b",
            "pair_order_count",
            "support",
            "lift",
        ]
    ].to_markdown(index=False),
    "",
    "![Frequently Co-Purchased Pairs](../../figures/customer_intelligence/market_basket_top_pairs.png)",
    "",
    "### 6. Support and Confidence Analysis",
    "",
    "![Support vs Confidence](../../figures/customer_intelligence/market_basket_support_confidence.png)",
    "",
    "### 7. Directional Confidence Analysis",
    "",
    "![Directional Confidence](../../figures/customer_intelligence/market_basket_directional_confidence.png)",
    "",
    "### 8. Methodology",
    "",
    "- Products are paired when they appear in the same order.",
    "- Duplicate product entries within an order are removed before pairing.",
    "- Product pairs are generated using distinct product IDs.",
    "- Pair counts and individual product counts are calculated on the same sample.",
    "- The output retains up to 1,000 associations ranked by lift and pair count.",
    "",
    "### 9. Limitations",
    "",
    "- Results are based on a deterministic sample of 100,000 eligible orders, not the complete dataset.",
    "- The minimum pair count of 20 excludes less frequent associations.",
    "- High lift can occur for rare pairs; it should be interpreted alongside support and pair count.",
    "- Association does not establish causation or prove that one product purchase causes another.",
    "",
    "### 10. Conclusion",
    "",
    "Market Basket Analysis identifies product combinations that occur "
    "together in customer orders. These associations can support "
    "frequently-bought-together recommendations, product bundling, "
    "and cross-selling strategies.",
    "",
]

report_path = DATA_DIR / "market_basket_analysis_report.md"

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n========== MARKETMIND AI ==========")
print("MARKET BASKET ANALYSIS REPORT")
print("===================================")
print(f"\nAssociations documented: {len(df):,}")
print(f"Report saved: {report_path}")
print("\nMARKET BASKET REPORT COMPLETED")
print("===================================")