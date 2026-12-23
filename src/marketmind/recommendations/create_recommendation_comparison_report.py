from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = ROOT / "reports/generated/recommendations"
OUTPUT_CSV = OUTPUT_DIR / "final_recommendation_model_comparison.csv"
OUTPUT_REPORT = OUTPUT_DIR / "final_recommendation_comparison_report.md"


def main():
    print("\n========== MARKETMIND AI ==========")
    print("FINAL RECOMMENDATION COMPARISON")
    print("===================================\n")

    results = pd.DataFrame([
        {
            "method": "Association",
            "precision_at_5": 0.008583,
            "recall_at_5": 0.039967,
            "recommendation_coverage": 0.959088
        },
        {
            "method": "Popularity",
            "precision_at_5": 0.019797,
            "recall_at_5": 0.090337,
            "recommendation_coverage": 1.000000
        },
        {
            "method": "Hybrid V1",
            "precision_at_5": 0.008623,
            "recall_at_5": 0.040012,
            "recommendation_coverage": 0.959088
        },
        {
            "method": "Hybrid V2",
            "precision_at_5": 0.016197,
            "recall_at_5": 0.074667,
            "recommendation_coverage": 0.960315
        },
        {
            "method": "Personalized V3",
            "precision_at_5": 0.018991,
            "recall_at_5": 0.086861,
            "recommendation_coverage": 1.000000
        },
        {
            "method": "Collaborative Filtering V4",
            "precision_at_5": 0.022974,
            "recall_at_5": 0.102074,
            "recommendation_coverage": 0.996921
        }
    ])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_CSV, index=False)

    best_precision = results.loc[
        results["precision_at_5"].idxmax()
    ]

    best_recall = results.loc[
        results["recall_at_5"].idxmax()
    ]

    best_coverage = results.loc[
        results["recommendation_coverage"].idxmax()
    ]

    report = f"""# MarketMind AI
## Final Recommendation Engine Comparison

### 1. Objective

Evaluate six recommendation approaches using the
Instacart historical purchase dataset.

The evaluation uses prior purchases to generate recommendations
and held-out train purchases to measure recommendation performance.

### 2. Model Comparison

{results.to_markdown(index=False)}

### 3. Best Performing Models

- Best Precision@5: {best_precision['method']} ({best_precision['precision_at_5']:.4%})
- Best Recall@5: {best_recall['method']} ({best_recall['recall_at_5']:.4%})
- Best Coverage: {best_coverage['method']} ({best_coverage['recommendation_coverage']:.2%})

### 4. Key Findings

1. Collaborative Filtering V4 achieved the highest Precision@5.
2. Collaborative Filtering V4 achieved the highest Recall@5.
3. Collaborative Filtering V4 achieved 99.69% recommendation coverage.
4. Popularity and Personalized V3 achieved 100% coverage.
5. Popularity remains a strong baseline.
6. Hybrid V2 improved on the original association approach but did not outperform V4.

### 5. Selected Recommendation Model

Collaborative Filtering V4 is selected as the current
best-performing recommendation model.

The model uses item-item cosine similarity calculated from
customer purchase histories.

For each customer, recommendations are generated from products
they previously purchased. Similarity scores from multiple
previously purchased products are aggregated to rank candidate
products. Products already purchased by the customer are excluded.

### 6. Evaluation Results

The corrected V4 evaluation uses customer-level aggregation:

- Similarity scores from previously purchased products are summed
  for each candidate recommendation.
- Candidate products are ranked using the aggregated similarity score.
- Common-customer counts are used as a secondary ranking criterion.
- The top five unseen products are evaluated for each customer.

### 7. Evaluation Limitations

- Evaluation uses prior purchases for recommendation generation
  and train purchases as held-out test purchases.
- Recommendations exclude products already purchased in prior history.
- Precision@5 uses a fixed denominator of five.
- Instacart does not provide actual product selling prices.
- Results are based on one evaluation split.
- The recommendation model uses a selected set of 2,000 popular products.
- The results do not establish production performance.

### 8. Future Improvements

- Validate across additional data splits.
- Add automated tests and error handling.
- Optimize memory usage and recommendation retrieval.
- Integrate the model with FastAPI.
- Connect recommendations to the React frontend.

### Conclusion

Collaborative Filtering V4 is the strongest model in the
current experiment.

It achieved Precision@5 of {best_precision['precision_at_5']:.4%},
Recall@5 of {best_recall['recall_at_5']:.4%}, and recommendation
coverage of 99.69%.

It outperformed the Popularity baseline on Precision@5 and
Recall@5 in the current evaluation split.

It will serve as the selected recommendation engine for
the next stage of MarketMind AI development.
"""

    OUTPUT_REPORT.write_text(report, encoding="utf-8")

    print("FINAL MODEL COMPARISON")
    print("-----------------------------------")
    print(results.to_string(index=False))

    print("\nCurrent winner:", best_precision["method"])
    print("Best coverage:", best_coverage["method"])

    print("\nSaved CSV:", OUTPUT_CSV)
    print("Saved Report:", OUTPUT_REPORT)

    print("\nFINAL RECOMMENDATION REPORT COMPLETED")


if __name__ == "__main__":
    main()