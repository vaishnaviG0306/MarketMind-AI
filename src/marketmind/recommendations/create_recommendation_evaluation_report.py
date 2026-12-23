from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "reports" / "generated" / "recommendations"

METRICS_FILE = DATA_DIR / "recommendation_evaluation_metrics.csv"
RULES_FILE = DATA_DIR / "prior_market_basket_association_rules.csv"
RECOMMENDATIONS_FILE = DATA_DIR / "prior_product_recommendations.csv"

metrics = pd.read_csv(METRICS_FILE)
rules = pd.read_csv(RULES_FILE)
recommendations = pd.read_csv(RECOMMENDATIONS_FILE)

if metrics.empty:
    raise ValueError("Evaluation metrics file is empty.")

result = metrics.iloc[0]

precision = result["precision_at_5"]
recall = result["recall_at_5"]
coverage = result["recommendation_coverage"]

report = f"""# MarketMind AI
## Product Recommendation Evaluation Report

### 1. Overview

This report evaluates the MarketMind AI product recommendation engine
using historical Instacart purchase data.

Association rules were generated from prior orders. Recommendations
were evaluated against held-out train orders.

### 2. Dataset and Methodology

- Association-rule sample: 100,000 prior orders.
- Association rules: {len(rules):,}
- Directional recommendations: {len(recommendations):,}
- Evaluation history: prior purchases.
- Evaluation targets: train purchases.
- Recommendation cutoff: Top 5 products per customer.

### 3. Evaluation Metrics

| Metric | Result |
|---|---:|
| Precision@5 | {precision:.6f} ({precision * 100:.2f}%) |
| Recall@5 | {recall:.6f} ({recall * 100:.2f}%) |
| Recommendation Coverage | {coverage:.6f} ({coverage * 100:.2f}%) |
| Test Customers | {int(result['total_test_customers']):,} |
| Customers with Recommendations | {int(result['customers_with_recommendations']):,} |

### 4. Metric Interpretation

- Precision@5 measures the proportion of the five recommendation
  positions that match products in held-out orders.
- Recall@5 measures the proportion of held-out products recovered
  by the recommendations.
- Recommendation coverage measures the proportion of test customers
  for whom at least one recommendation was generated.

### 5. Limitations

- Association rules are based on a deterministic sample of 100,000 prior orders.
- Only the top 1,000 association rules are retained.
- Recommendations are evaluated against the Instacart train order set.
- Results reflect historical product associations and do not establish causation.
- This evaluation does not yet compare against popularity-based or random baselines.
- Results should be interpreted as offline evaluation, not live production performance.

### 6. Conclusion

The evaluation measures how effectively the association-based recommendation
engine identifies products appearing in customers' held-out purchases.

Further improvements can include baseline comparisons, broader rule coverage,
and additional ranking strategies.
"""

report_file = DATA_DIR / "recommendation_evaluation_report.md"

report_file.write_text(report, encoding="utf-8")

print("\n========== MARKETMIND AI ==========")
print("RECOMMENDATION EVALUATION REPORT")
print("===================================")
print(f"\nPrecision@5: {precision:.4f}")
print(f"Recall@5: {recall:.4f}")
print(f"Coverage: {coverage:.4f}")
print(f"\nReport saved: {report_file}")
print("\nRECOMMENDATION REPORT COMPLETED")
print("===================================")