
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

REPORT_DIR = ROOT / "reports" / "generated"
FIGURE_DIR = ROOT / "reports" / "figures"

OVERALL_FILE = REPORT_DIR / "fixed_origin_model_comparison.csv"
SEGMENT_FILE = REPORT_DIR / "fixed_origin_segment_comparison.csv"

REPORT_FILE = (
    REPORT_DIR / "fixed_origin_forecasting_final_report.md"
)

MODELS = [
    "XGBoost",
    "Random Forest V2",
    "Moving Average",
    "Seasonal Naive",
]


def markdown_table(df):

    if df.empty:
        return "No comparable results available."

    headers = list(df.columns)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in df.iterrows():

        values = []

        for value in row:

            if pd.isna(value):
                values.append("N/A")
            elif isinstance(value, (float, np.floating)):
                values.append(f"{value:.2f}")
            else:
                values.append(str(value))

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def create_overall_chart(overall):

    pivot = overall.pivot(
        index="horizon_days",
        columns="model",
        values="wape",
    )

    pivot = pivot.reindex(columns=MODELS)

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6),
        width=0.75,
    )

    ax.set_title("Fixed-Origin Forecasting: Overall WAPE")
    ax.set_xlabel("Forecast Horizon (Days)")
    ax.set_ylabel("WAPE (%)")
    ax.set_xticklabels(
        [f"{int(x)} days" for x in pivot.index],
        rotation=0,
    )

    ax.legend(title="Model")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    path = FIGURE_DIR / "fixed_origin_overall_comparison.png"

    plt.savefig(path, dpi=200)
    plt.close()

    return path


def create_category_chart(segments):

    data = segments[
        (segments["segment_type"] == "CATEGORY")
        & (segments["horizon_days"] == 14)
    ].copy()

    pivot = data.pivot(
        index="segment",
        columns="model",
        values="wape",
    )

    pivot = pivot.reindex(
        index=["FOODS", "HOUSEHOLD", "HOBBIES"],
        columns=MODELS,
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6),
        width=0.75,
    )

    ax.set_title("14-Day Forecasting Performance by Category")
    ax.set_xlabel("Product Category")
    ax.set_ylabel("WAPE (%)")
    ax.tick_params(axis="x", rotation=0)

    ax.legend(title="Model")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    path = FIGURE_DIR / "fixed_origin_category_comparison.png"

    plt.savefig(path, dpi=200)
    plt.close()

    return path


def create_store_chart(segments):

    data = segments[
        (segments["segment_type"] == "STORE")
        & (segments["horizon_days"] == 14)
    ].copy()

    pivot = data.pivot(
        index="segment",
        columns="model",
        values="wape",
    )

    stores = sorted(pivot.index.tolist())

    pivot = pivot.reindex(
        index=stores,
        columns=MODELS,
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(13, 6),
        width=0.75,
    )

    ax.set_title(
        "14-Day Store Forecasting Performance "
        "(Available Model Results)"
    )

    ax.set_xlabel("Store")
    ax.set_ylabel("WAPE (%)")
    ax.tick_params(axis="x", rotation=0)

    ax.legend(title="Model")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    path = FIGURE_DIR / "fixed_origin_store_comparison.png"

    plt.savefig(path, dpi=200)
    plt.close()

    return path


def main():

    print("\n========================================")
    print(" MARKETMIND AI")
    print(" FINAL FORECASTING REPORT GENERATOR")
    print("========================================")

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not OVERALL_FILE.exists():
        raise FileNotFoundError(OVERALL_FILE)

    if not SEGMENT_FILE.exists():
        raise FileNotFoundError(SEGMENT_FILE)

    overall = pd.read_csv(OVERALL_FILE)
    segments = pd.read_csv(SEGMENT_FILE)

    print("\nLoaded standardized comparison reports.")

    # Validate report structure.
    required_overall = {
        "horizon_days", "model", "mae", "rmse", "wape"
    }

    required_segments = {
        "horizon_days", "segment_type", "segment",
        "model", "mae", "rmse", "wape"
    }

    if not required_overall.issubset(overall.columns):
        raise ValueError("Overall report has unexpected columns.")

    if not required_segments.issubset(segments.columns):
        raise ValueError("Segment report has unexpected columns.")

    # Overall leaderboard.
    overall = overall.sort_values(
        ["horizon_days", "wape"]
    )

    overall_table = overall[
        [
            "horizon_days",
            "model",
            "mae",
            "rmse",
            "wape",
        ]
    ].copy()

    # Category and store results at 14 days.
    categories = segments[
        (segments["segment_type"] == "CATEGORY")
        & (segments["horizon_days"] == 14)
    ].copy()

    stores = segments[
        (segments["segment_type"] == "STORE")
        & (segments["horizon_days"] == 14)
    ].copy()

    category_table = categories[
        ["segment", "model", "mae", "rmse", "wape"]
    ].sort_values(["segment", "wape"])

    store_table = stores[
        ["segment", "model", "mae", "rmse", "wape"]
    ].sort_values(["segment", "wape"])

    # Model coverage.
    coverage = (
        segments.groupby(
            ["model", "segment_type"]
        )["segment"]
        .nunique()
        .reset_index(name="segments_available")
    )

    # Best overall model for each horizon.
    winners = (
        overall.sort_values("wape")
        .groupby("horizon_days")
        .first()
        .reset_index()
    )

    best_14 = winners[
        winners["horizon_days"] == 14
    ].iloc[0]

    # Generate charts.
    overall_chart = create_overall_chart(overall)
    category_chart = create_category_chart(segments)
    store_chart = create_store_chart(segments)

    print("\nGenerated three forecasting charts.")

    # Build final report.
    report = f"""
# MarketMind AI
## Fixed-Origin Demand Forecasting — Final Experiment Report

**Project:** AI-Powered Retail Analytics, Customer Intelligence and Inventory Optimization Platform

**Evaluation type:** Fixed-origin multi-step forecasting

**Forecast horizons:** 7, 14 and 28 days

---

## 1. Executive Summary

MarketMind AI evaluated four demand forecasting approaches:

1. Moving Average (28-day)
2. Seasonal Naive
3. Random Forest V2
4. XGBoost

All models were compared using a fixed forecast origin. Models predict future demand without using actual future sales as input features.

**Overall selected model: XGBoost**

XGBoost achieved the lowest overall WAPE at all three forecast horizons.

The best overall result was a WAPE of **{best_14["wape"]:.2f}%** at the 14-day horizon.

The category results also indicate that different forecasting approaches may be useful for different demand patterns.

## 2. Dataset and Evaluation Setup

The primary forecasting dataset is the Walmart M5 retail sales dataset.

| Dataset characteristic | Value |
|---|---:|
| Products | 3,049 |
| Stores | 10 |
| Product-store series | 30,490 |
| Historical training period | d_1 to d_1885 |
| Validation period | d_1886 to d_1913 |
| Validation days | 28 |
| Forecast horizons | 7, 14, 28 days |

The evaluation includes 853,720 product-store-day observations across the complete 28-day validation period.

### Fixed-Origin Evaluation

The models use the same training cutoff, d_1885.

The forecast is generated from information available at that cutoff. Predicted sales are fed into the history for subsequent forecast days rather than replacing them with actual future sales.

This makes the experiment more representative of a real forecasting situation.

## 3. Evaluation Metrics

- **MAE:** Mean Absolute Error. Measures the average absolute difference between actual and predicted sales.
- **RMSE:** Root Mean Squared Error. Penalizes larger prediction errors more heavily.
- **WAPE:** Weighted Absolute Percentage Error. Measures total absolute error relative to total actual sales.

Lower values indicate better forecasting performance.

WAPE is calculated as:

\\[
WAPE = \\frac{{\\sum |Actual - Forecast|}}{{\\sum Actual}} \\times 100
\\]

## 4. Overall Model Comparison

{markdown_table(overall_table)}

### Overall winners

{markdown_table(winners[["horizon_days", "model", "wape"]])}

![Overall model comparison](../figures/fixed_origin_overall_comparison.png)

### Interpretation

XGBoost achieved the lowest WAPE across all three forecast horizons.

At 7 days, its WAPE was {overall[(overall["model"] == "XGBoost") & (overall["horizon_days"] == 7)]["wape"].iloc[0]:.2f}%.

At 14 days, its WAPE was {overall[(overall["model"] == "XGBoost") & (overall["horizon_days"] == 14)]["wape"].iloc[0]:.2f}%.

At 28 days, its WAPE was {overall[(overall["model"] == "XGBoost") & (overall["horizon_days"] == 28)]["wape"].iloc[0]:.2f}%.

Random Forest V2 was competitive but did not outperform XGBoost overall.

The 28-day Moving Average slightly outperformed Random Forest V2 at the 28-day horizon.

Seasonal Naive produced the highest overall WAPE among the four approaches.

## 5. Category-Level Evaluation

The following table compares available category-level results at the 14-day horizon.

{markdown_table(category_table)}

![Category comparison](../figures/fixed_origin_category_comparison.png)

### Category observations

- **FOODS:** XGBoost achieved the strongest category result.
- **HOUSEHOLD:** XGBoost achieved the strongest category result.
- **HOBBIES:** Moving Average performed better than the available machine-learning models.

HOBBIES has a more intermittent demand pattern, making forecasting more difficult.

A single model may not be ideal for every product category.

## 6. Store-Level Evaluation

The following results show the available store-level comparisons at the 14-day horizon.

{markdown_table(store_table)}

![Store comparison](../figures/fixed_origin_store_comparison.png)

### Store coverage limitation

The current store-level comparison has unequal model coverage.

- Moving Average: 10 stores.
- Seasonal Naive: 10 stores.
- Random Forest V2: CA_4 only.
- XGBoost: CA_4 only.

Therefore, store-level comparisons between machine-learning models and the baselines are incomplete.

The current results should not be interpreted as proof that one model is better across every store.

## 7. Model Coverage

{markdown_table(coverage)}

The coverage difference is important when interpreting segment-level winners.

## 8. Recommended Forecasting Strategy

Based on the current experiment:

| Forecasting task | Recommended approach |
|---|---|
| Overall forecasting | XGBoost |
| FOODS | XGBoost |
| HOUSEHOLD | XGBoost |
| HOBBIES | Moving Average |
| Store-level baseline | Moving Average |

This is an initial model-selection strategy based on the available evaluation results.

Further historical-origin validation is required before production deployment.

## 9. Limitations

1. The M5 dataset represents historical Walmart sales from 2011–2016.
2. Results may not generalize directly to modern retail environments or Indian supermarkets.
3. Intermittent demand remains challenging, especially for HOBBIES.
4. Machine-learning store-level evaluation is currently limited to CA_4.
5. Only one fixed forecast origin has been evaluated in this experiment.
6. The forecast models do not yet incorporate every possible operational factor, such as inventory availability, supplier lead times and stockouts.

## 10. Future Improvements

- Evaluate multiple historical forecast origins.
- Generate Random Forest and XGBoost metrics for all ten stores.
- Investigate intermittent-demand forecasting methods.
- Explore direct multi-horizon forecasting.
- Add prediction intervals and uncertainty estimates.
- Connect forecasts to inventory optimization and replenishment decisions.
- Monitor model performance as new sales data becomes available.

## 11. Final Conclusion

The fixed-origin experiment demonstrates that machine-learning forecasting can outperform simple baselines overall.

XGBoost is the strongest overall model in this experiment, while Moving Average remains a useful approach for intermittent demand and several store-level baseline comparisons.

MarketMind AI will use these results as the foundation for its demand forecasting module.

The next major development phase is customer and product intelligence, followed by recommendation and inventory optimization.

---

**Generated by:** MarketMind AI Forecasting Experiment

**Report type:** Fixed-origin evaluation

**Status:** Forecasting experiment comparison completed; further validation required before production use.
"""

    REPORT_FILE.write_text(
        report.strip() + "\n",
        encoding="utf-8",
    )

    print("\n========== REPORT GENERATED ==========")
    print(f"\nFinal report: {REPORT_FILE}")
    print(f"Figures directory: {FIGURE_DIR}")

    print("\nGenerated files:")
    print("- fixed_origin_overall_comparison.png")
    print("- fixed_origin_category_comparison.png")
    print("- fixed_origin_store_comparison.png")
    print("- fixed_origin_forecasting_final_report.md")

    print("\nFinal forecasting report generation completed.")


if __name__ == "__main__":
    main()
