
import csv
from pathlib import Path
from datetime import date

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "reports" / "generated"

OUTPUT_FILE = REPORT_DIR / "forecasting_experiment_report.md"


def read_csv_file(filename):
    """Read an existing experiment CSV file."""
    path = REPORT_DIR / filename

    if not path.exists():
        return None, f"File not found: {filename}"

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        columns = reader.fieldnames or []

    return {"columns": columns, "rows": rows}, None


def markdown_table(columns, rows):
    """Convert CSV data into a Markdown table."""
    if not columns or not rows:
        return "_No records available._\n"

    def clean(value):
        value = str(value) if value is not None else ""
        return value.replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(clean(c) for c in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"

    lines = [header, separator]

    for row in rows:
        lines.append(
            "| " + " | ".join(clean(row.get(c, "")) for c in columns) + " |"
        )

    return "\n".join(lines) + "\n"


def add_csv_section(report, title, filename, description):
    """Add a CSV report and its contents to the final document."""
    report.append(f"## {title}\n")
    report.append(f"{description}\n")

    data, error = read_csv_file(filename)

    if error:
        report.append(f"**Notice:** {error}\n")
        return

    report.append(markdown_table(data["columns"], data["rows"]))
    report.append("")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = []

    report.append("# MarketMind AI — Forecasting Experiment Report\n")
    report.append(f"**Report generated:** {date.today().isoformat()}\n")
    report.append(
        "**Project:** An AI-Powered Retail Analytics, Customer "
        "Intelligence and Inventory Optimization Platform\n"
    )

    report.append("## 1. Executive Summary\n")
    report.append(
        "This report consolidates the demand forecasting experiments "
        "performed using the Walmart M5 retail sales dataset. "
        "The experiments compare statistical baselines, Random Forest "
        "models, XGBoost, and intermittent-demand forecasting methods.\n"
    )
    report.append(
        "The current overall leader is XGBoost based on WAPE. "
        "However, its improvement over Random Forest V2 is small, "
        "so additional validation is required before production use.\n"
    )

    report.append("## 2. Dataset and Evaluation Setup\n")
    report.append(
        "- Dataset: Walmart M5 Forecasting.\n"
        "- Products: 3,049.\n"
        "- Stores: 10.\n"
        "- Product-store combinations: 30,490.\n"
        "- Daily sales records: 58,327,370.\n"
        "- Training period: d_1 to d_1885.\n"
        "- Validation period: d_1886 to d_1913.\n"
        "- Validation horizon: 28 days.\n"
        "- Validation records: 853,720.\n"
    )
    report.append(
        "The evaluation uses rolling one-day-ahead predictions. "
        "Previous actual sales become available before the next "
        "validation-day prediction. This is not a fixed-origin "
        "28-day forecast.\n"
    )

    report.append("## 3. Overall Model Comparison\n")
    report.append(
        "| Model | MAE | RMSE | WAPE |\n"
        "|---|---:|---:|---:|\n"
        "| 28-Day Moving Average | 1.0050 | 2.0935 | 72.49% |\n"
        "| Random Forest V1 | 0.9785 | 1.9541 | 70.58% |\n"
        "| Random Forest V2 | 0.9740 | 1.9440 | 70.26% |\n"
        "| XGBoost | 0.9730 | 1.9460 | 70.16% |\n"
    )
    report.append(
        "XGBoost reduced WAPE by approximately 2.33 percentage points "
        "compared with the 28-day Moving Average. Its improvement "
        "over Random Forest V2 was approximately 0.10 percentage "
        "points.\n"
    )

    report.append("## 4. Segment-Level Findings\n")
    report.append(
        "The current experiments show that the best model can differ "
        "between product and store segments.\n"
    )
    report.append(
        "| Segment | Best tested model | WAPE |\n"
        "|---|---|---:|\n"
        "| All products | XGBoost | 70.16% |\n"
        "| HOBBIES | 28-Day Moving Average | 102.33% |\n"
        "| CA_4 store | 28-Day Moving Average | 87.60% |\n"
    )
    report.append(
        "HOBBIES and CA_4 have relatively intermittent demand. "
        "Their results suggest that a single forecasting algorithm "
        "may not be optimal for every segment.\n"
    )

    report.append("## 5. XGBoost Feature Importance\n")
    report.append(
        "The leading XGBoost features were rolling_mean_7, "
        "rolling_mean_28, lag_1, lag_7, and lag_28. "
        "Recent sales history contributed strongly to predictions.\n"
    )
    report.append(
        "Feature importance measures model usage, not causation. "
        "It does not prove that changing a feature will cause sales "
        "to change.\n"
    )

    report.append("## 6. Intermittent-Demand Experiments\n")
    report.append(
        "Croston, SBA, and TSB were tested on HOBBIES and CA_4. "
        "They did not outperform the 28-day Moving Average in the "
        "experiments completed so far.\n"
    )

    report.append("## 7. Experiment Limitations\n")
    report.append(
        "1. Random Forest and XGBoost training used sampled training "
        "dates rather than every eligible training observation.\n"
        "2. Results use rolling one-day-ahead evaluation, not "
        "fixed-origin multi-day forecasting.\n"
        "3. The current tree models encode product and store "
        "identifiers numerically, which can introduce artificial "
        "ordering into tree splits.\n"
        "4. Overall metrics can hide differences between individual "
        "products, stores, and categories.\n"
        "5. WAPE can exceed 100% when total absolute prediction "
        "error exceeds total actual sales.\n"
        "6. Feature importance is not a causal explanation.\n"
        "7. These experiments use historical Walmart data and "
        "do not establish performance on every retailer's data.\n"
    )

    report.append("## 8. Recommended Next Improvements\n")
    report.append(
        "1. Test larger and more representative training samples.\n"
        "2. Compare categorical encoding strategies.\n"
        "3. Evaluate 7-, 14-, and 28-day fixed-origin forecasts.\n"
        "4. Perform product-level and category-level error analysis.\n"
        "5. Tune model parameters using chronological validation.\n"
        "6. Compare model performance across multiple time windows.\n"
        "7. Develop a segment-aware model selection strategy.\n"
    )

    report.append("## 9. Detailed Experiment Results\n")

    sections = [
        (
            "Baseline Forecast Metrics",
            "baseline_forecast_metrics.csv",
            "Seasonal Naive baseline results."
        ),
        (
            "7-Day Moving Average Metrics",
            "moving_average_forecast_metrics.csv",
            "Seven-day moving average baseline."
        ),
        (
            "28-Day Moving Average Metrics",
            "moving_average_28_forecast_metrics.csv",
            "Twenty-eight-day moving average baseline."
        ),
        (
            "Random Forest V1 Metrics",
            "random_forest_metrics.csv",
            "Original Random Forest experiment."
        ),
        (
            "Random Forest Category Performance",
            "random_forest_category_performance.csv",
            "Category-level Random Forest results."
        ),
        (
            "Random Forest Store Performance",
            "random_forest_store_performance.csv",
            "Store-level Random Forest results."
        ),
        (
            "Random Forest V1 Feature Importance",
            "random_forest_feature_importance.csv",
            "Original Random Forest feature importance."
        ),
        (
            "Random Forest V2 Comparison",
            "random_forest_v2_comparison.csv",
            "Random Forest V2 model comparisons."
        ),
        (
            "Random Forest V2 Feature Importance",
            "random_forest_v2_feature_importance.csv",
            "Random Forest V2 feature importance."
        ),
        (
            "Random Forest vs Baseline — Categories",
            "rf_vs_baseline_category_comparison.csv",
            "Matched category-level comparison."
        ),
        (
            "Random Forest vs Baseline — Stores",
            "rf_vs_baseline_store_comparison.csv",
            "Matched store-level comparison."
        ),
        (
            "XGBoost Model Comparison",
            "xgboost_model_comparison.csv",
            "Overall, HOBBIES, and CA_4 comparisons."
        ),
        (
            "XGBoost Feature Importance",
            "xgboost_feature_importance.csv",
            "XGBoost feature importance results."
        ),
        (
            "Croston Segment Comparison",
            "croston_segment_comparison.csv",
            "Croston results for selected segments."
        ),
        (
            "Intermittent Model Comparison",
            "intermittent_model_comparison.csv",
            "Croston, SBA, TSB, and Moving Average comparison."
        ),
    ]

    for title, filename, description in sections:
        add_csv_section(report, title, filename, description)

    report.append("## 10. Conclusion\n")
    report.append(
        "The experiments establish a useful forecasting baseline "
        "for MarketMind AI. XGBoost currently leads on the aggregate "
        "validation metrics, while the 28-day Moving Average performs "
        "better on the selected HOBBIES and CA_4 segments. "
        "Further validation and improved training coverage are "
        "necessary before final model selection.\n"
    )

    OUTPUT_FILE.write_text("\n".join(report), encoding="utf-8")

    print("\n========== MARKETMIND AI ==========")
    print("FORECASTING EXPERIMENT REPORT")
    print("==================================")
    print(f"\nOutput: {OUTPUT_FILE}")
    print(f"Sections: {len(sections)} detailed CSV sections")
    print(f"Report size: {OUTPUT_FILE.stat().st_size:,} bytes")
    print("\nForecasting report generated successfully.")


if __name__ == "__main__":
    main()
