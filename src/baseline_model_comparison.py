
from pathlib import Path
import pandas as pd
import matplotlib

# Use a non-interactive backend so charts save directly to disk.
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# MARKETMIND AI
# BASELINE MODEL COMPARISON
# ==========================================

print("\n========== MARKETMIND AI ==========")
print(" BASELINE MODEL COMPARISON")
print("===================================\n")


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "reports" / "generated"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# Existing experiment result files
result_files = [
    RESULTS_DIR / "baseline_forecast_metrics.csv",
    RESULTS_DIR / "moving_average_forecast_metrics.csv",
    RESULTS_DIR / "moving_average_28_forecast_metrics.csv",
]


# ==========================================
# LOAD EXPERIMENT RESULTS
# ==========================================

print("Loading baseline experiment results...\n")

frames = []

for file_path in result_files:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required result file not found: {file_path}"
        )

    df = pd.read_csv(file_path)
    frames.append(df)

    print(f"Loaded: {file_path.name}")


# Combine all experiment results
comparison = pd.concat(
    frames,
    ignore_index=True
)


# ==========================================
# VALIDATE COMPARISON DATA
# ==========================================

required_columns = [
    "model",
    "records_evaluated",
    "MAE",
    "RMSE",
    "WAPE_percent",
]

missing_columns = [
    column
    for column in required_columns
    if column not in comparison.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if comparison[required_columns].isnull().any().any():
    raise ValueError(
        "Comparison data contains missing required values."
    )

if comparison["records_evaluated"].nunique() != 1:
    raise ValueError(
        "Models were evaluated on different record counts."
    )


# Sort models from lowest to highest WAPE
comparison = comparison.sort_values(
    "WAPE_percent"
).reset_index(drop=True)


# Add rank
comparison.insert(
    0,
    "rank",
    range(1, len(comparison) + 1)
)


# ==========================================
# SAVE COMPARISON REPORT
# ==========================================

comparison_file = (
    RESULTS_DIR / "baseline_model_comparison.csv"
)

comparison.to_csv(
    comparison_file,
    index=False
)


# ==========================================
# DISPLAY COMPARISON
# ==========================================

print("\n========== BASELINE MODEL LEADERBOARD ==========")

display_columns = [
    "rank",
    "model",
    "records_evaluated",
    "MAE",
    "RMSE",
    "WAPE_percent",
]

print(
    comparison[display_columns].to_string(
        index=False,
        formatters={
            "MAE": "{:.4f}".format,
            "RMSE": "{:.4f}".format,
            "WAPE_percent": "{:.2f}%".format,
        }
    )
)


# ==========================================
# CALCULATE IMPROVEMENT
# ==========================================

best_model = comparison.iloc[0]
worst_model = comparison.iloc[-1]

improvement = (
    (
        worst_model["WAPE_percent"]
        - best_model["WAPE_percent"]
    )
    / worst_model["WAPE_percent"]
    * 100
)

print("\n========== KEY FINDINGS ==========")

print(f"Best model: {best_model['model']}")
print(f"Best WAPE: {best_model['WAPE_percent']:.2f}%")

print(f"Worst model: {worst_model['model']}")
print(f"Worst WAPE: {worst_model['WAPE_percent']:.2f}%")

print(
    f"Relative WAPE reduction from worst to best: "
    f"{improvement:.2f}%"
)


# ==========================================
# CREATE WAPE COMPARISON CHART
# ==========================================

plt.figure(figsize=(10, 6))

bars = plt.bar(
    comparison["model"],
    comparison["WAPE_percent"]
)

plt.title(
    "MarketMind AI - Baseline Forecasting Comparison",
    fontsize=14
)

plt.xlabel("Forecasting Model")
plt.ylabel("WAPE (%)")

plt.xticks(
    rotation=15,
    ha="right"
)

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

for bar, value in zip(
    bars,
    comparison["WAPE_percent"]
):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

chart_file = (
    FIGURES_DIR / "baseline_model_comparison.png"
)

plt.savefig(
    chart_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# FINAL OUTPUT
# ==========================================

print("\n========== GENERATED FILES ==========")

print(f"Comparison CSV: {comparison_file}")
print(f"WAPE Chart:     {chart_file}")

print("\n======================================")
print("BASELINE MODEL COMPARISON COMPLETED")
print("======================================")
