
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "reports" / "generated"

MODELS = {
    "Moving Average": "fixed_origin_moving_average",
    "Seasonal Naive": "fixed_origin_seasonal_naive",
    "Random Forest V2": "fixed_origin_random_forest_v2",
    "XGBoost": "fixed_origin_xgboost",
}


def inspect_file(path):

    df = pd.read_csv(path)

    print(f"\nFile: {path.name}")
    print("Columns:", df.columns.tolist())
    print("Rows:", len(df))

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))


def main():

    print("\n========== ORIGINAL METRICS FILES ==========")

    for model_name, prefix in MODELS.items():

        print(f"\n\nMODEL: {model_name}")

        inspect_file(
            REPORT_DIR / f"{prefix}_metrics.csv"
        )

        inspect_file(
            REPORT_DIR / f"{prefix}_segments.csv"
        )

    print("\n\n========== COMBINED SEGMENT REPORT ==========")

    combined_path = (
        REPORT_DIR / "fixed_origin_segment_comparison.csv"
    )

    inspect_file(combined_path)

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
