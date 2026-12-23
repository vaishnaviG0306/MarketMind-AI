
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from xgboost import DMatrix


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"
MODEL_PATH = ROOT / "models" / "xgboost" / "xgboost_model.joblib"

OUTPUT_DIR = ROOT / "reports" / "generated" / "explainability"
FIGURE_DIR = ROOT / "reports" / "figures" / "explainability"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = 1885
SAMPLES_PER_SERIES = 20
SHAP_SAMPLE_SIZE = 2000
RANDOM_STATE = 42

CATEGORICAL_COLUMNS = [
    "item_id",
    "store_id",
    "cat_id",
    "dept_id",
    "state_id",
]

OLD_FEATURES = [
    "item_id", "store_id", "cat_id", "dept_id", "state_id",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
    "sell_price", "price_missing",
    "wday", "month", "year",
    "snap_CA", "snap_TX", "snap_WI",
]

FEATURES = OLD_FEATURES + [
    "price_change",
    "price_pct_change",
    "is_event",
    "is_national_event",
    "is_religious_event",
    "is_sporting_event",
    "is_cultural_event",
    "is_snap",
]

REQUIRED_COLUMNS = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
]


# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================

def add_new_features(df):

    df = df.copy()

    df["day_number"] = (
        df["d"]
        .str.extract(r"(\d+)")[0]
        .astype(int)
    )

    df = df.sort_values(
        ["id", "day_number"]
    ).copy()

    previous_price = (
        df.groupby("id")["sell_price"].shift(1)
    )

    valid_prices = (
        df["sell_price"].notna()
        & previous_price.notna()
        & (previous_price != 0)
    )

    df["price_change"] = (
        df["sell_price"] - previous_price
    ).where(valid_prices, 0)

    df["price_pct_change"] = (
        df["sell_price"] / previous_price - 1
    ).where(valid_prices, 0)

    event_1 = df["event_type_1"]
    event_2 = df["event_type_2"]

    df["is_event"] = (
        df["event_name_1"].notna()
        | df["event_name_2"].notna()
    ).astype("int8")

    df["is_national_event"] = (
        event_1.eq("National")
        | event_2.eq("National")
    ).astype("int8")

    df["is_religious_event"] = (
        event_1.eq("Religious")
        | event_2.eq("Religious")
    ).astype("int8")

    df["is_sporting_event"] = (
        event_1.eq("Sporting")
        | event_2.eq("Sporting")
    ).astype("int8")

    df["is_cultural_event"] = (
        event_1.eq("Cultural")
        | event_2.eq("Cultural")
    ).astype("int8")

    snap_by_state = np.select(
        [
            df["state_id"].eq("CA"),
            df["state_id"].eq("TX"),
            df["state_id"].eq("WI"),
        ],
        [
            df["snap_CA"],
            df["snap_TX"],
            df["snap_WI"],
        ],
        default=0,
    )

    df["is_snap"] = snap_by_state.astype("int8")

    return df


# ============================================================
# 3. BUILD ORIGINAL CATEGORY MAPPINGS
# ============================================================

def build_category_maps(partition_files):

    category_values = {
        column: set()
        for column in CATEGORICAL_COLUMNS
    }

    print("\n1. Building original category mappings...")

    for index, file_path in enumerate(
        partition_files, start=1
    ):

        part = pd.read_parquet(
            file_path,
            columns=CATEGORICAL_COLUMNS,
        )

        for column in CATEGORICAL_COLUMNS:
            category_values[column].update(
                part[column].dropna().unique()
            )

        if index % 30 == 0:
            print(
                f"Scanned {index}/{len(partition_files)} partitions"
            )

    category_maps = {
        column: {
            value: code
            for code, value in enumerate(sorted(values))
        }
        for column, values in category_values.items()
    }

    return category_maps


# ============================================================
# 4. REPRODUCE ORIGINAL TRAINING SAMPLE
# ============================================================

def prepare_training_sample(
    partition_files,
    category_maps,
):

    training_samples = []

    print("\n2. Reproducing original training preprocessing...")

    for index, file_path in enumerate(
        partition_files, start=1
    ):

        df = pd.read_parquet(file_path)

        df = add_new_features(df)

        train = df.loc[
            df["day_number"] <= TRAIN_END
        ].copy()

        train = train.dropna(
            subset=REQUIRED_COLUMNS
        )

        for column in CATEGORICAL_COLUMNS:

            train[column] = train[column].map(
                category_maps[column]
            )

            if train[column].isna().any():
                raise ValueError(
                    f"Unknown category in {column}"
                )

        train["price_missing"] = (
            train["sell_price"].isna().astype("int8")
        )

        train["sell_price"] = (
            train["sell_price"].fillna(-1)
        )

        sample = train.groupby(
            "id",
            group_keys=False,
        ).sample(
            n=SAMPLES_PER_SERIES,
            random_state=RANDOM_STATE,
        )

        training_samples.append(
            sample[
                ["id", "units_sold"] + FEATURES
            ]
        )

        if index % 20 == 0:
            print(
                f"Prepared {index}/{len(partition_files)} partitions"
            )

        del df, train, sample

    training_data = pd.concat(
        training_samples,
        ignore_index=True,
    )

    return training_data


# ============================================================
# 5. LOAD MODEL AND PREPARE SHAP INPUT
# ============================================================

print("\n" + "=" * 70)
print("MARKETMIND AI - XGBOOST SHAP EXPLAINABILITY")
print("=" * 70)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

partition_files = sorted(
    FEATURE_DIR.glob("part_*.parquet")
)

if not partition_files:
    raise FileNotFoundError(
        "M5 feature partitions were not found."
    )

print("\nLoading trained XGBoost model...")

model = joblib.load(MODEL_PATH)

if not hasattr(model, "get_booster"):
    raise TypeError("Loaded model is not an XGBoost model.")

booster = model.get_booster()

model_features = list(model.feature_names_in_)

if model_features != FEATURES:
    raise ValueError(
        "Model feature order does not match training configuration."
    )

print("Model loaded successfully.")
print("Model features:", len(model_features))

category_maps = build_category_maps(partition_files)

training_data = prepare_training_sample(
    partition_files,
    category_maps,
)

print("\nReconstructed training records:", len(training_data))
print("Product-store series:", training_data["id"].nunique())

if len(training_data) < SHAP_SAMPLE_SIZE:
    raise ValueError("Insufficient records for SHAP sampling.")

shap_data = training_data.sample(
    n=SHAP_SAMPLE_SIZE,
    random_state=RANDOM_STATE,
).copy()

X = shap_data[FEATURES].astype("float32")

y_actual = shap_data["units_sold"].to_numpy(
    dtype=np.float64
)

print("SHAP sample records:", len(X))


# ============================================================
# 6. CALCULATE TREE SHAP CONTRIBUTIONS
# ============================================================

print("\n3. Calculating TreeSHAP contributions...")

dmatrix = DMatrix(
    X,
    feature_names=FEATURES,
)

contributions = booster.predict(
    dmatrix,
    pred_contribs=True,
)

if contributions.shape != (
    len(X),
    len(FEATURES) + 1,
):
    raise ValueError(
        f"Unexpected SHAP output shape: {contributions.shape}"
    )

shap_values = contributions[:, :-1]
base_values = contributions[:, -1]

predictions = model.predict(X)

reconstructed_predictions = (
    shap_values.sum(axis=1) + base_values
)

max_difference = np.max(
    np.abs(predictions - reconstructed_predictions)
)

print("SHAP calculation completed.")
print("Contribution matrix:", shap_values.shape)
print("Maximum prediction reconstruction difference:", max_difference)

if not np.allclose(
    predictions,
    reconstructed_predictions,
    rtol=1e-4,
    atol=1e-4,
):
    raise ValueError(
        "SHAP contributions do not reconstruct model predictions."
    )


# ============================================================
# 7. GLOBAL FEATURE IMPORTANCE
# ============================================================

print("\n4. Generating global SHAP feature importance...")

importance = pd.DataFrame({
    "feature": FEATURES,
    "mean_absolute_shap": np.abs(shap_values).mean(axis=0),
    "mean_shap": shap_values.mean(axis=0),
    "mean_feature_value": X.mean(axis=0).to_numpy(),
})

importance = importance.sort_values(
    "mean_absolute_shap",
    ascending=False,
).reset_index(drop=True)

importance["importance_rank"] = (
    np.arange(1, len(importance) + 1)
)

importance.to_csv(
    OUTPUT_DIR / "xgboost_shap_feature_importance.csv",
    index=False,
)

print("\nTop 15 SHAP features:")
print(
    importance.head(15).to_string(index=False)
)


# ============================================================
# 8. SAVE INDIVIDUAL SHAP EXPLANATIONS
# ============================================================

print("\n5. Saving individual prediction explanations...")

shap_df = pd.DataFrame(
    shap_values,
    columns=FEATURES,
)

shap_df.insert(
    0,
    "actual_units_sold",
    y_actual,
)

shap_df.insert(
    1,
    "predicted_units_sold",
    predictions,
)

shap_df.insert(
    2,
    "base_value",
    base_values,
)

shap_df.insert(
    3,
    "product_store_id",
    shap_data["id"].to_numpy(),
)

shap_df.to_csv(
    OUTPUT_DIR / "xgboost_shap_sample_explanations.csv",
    index=False,
)

local_rows = []

for row_index in range(min(10, len(X))):

    order = np.argsort(
        np.abs(shap_values[row_index])
    )[::-1][:10]

    for feature_index in order:

        local_rows.append({
            "sample_index": row_index,
            "product_store_id": shap_data.iloc[row_index]["id"],
            "actual_units_sold": y_actual[row_index],
            "predicted_units_sold": predictions[row_index],
            "base_value": base_values[row_index],
            "feature": FEATURES[feature_index],
            "feature_value": X.iloc[row_index, feature_index],
            "shap_value": shap_values[row_index, feature_index],
        })

pd.DataFrame(local_rows).to_csv(
    OUTPUT_DIR / "xgboost_shap_top_local_explanations.csv",
    index=False,
)


# ============================================================
# 9. GLOBAL SHAP IMPORTANCE CHART
# ============================================================

print("\n6. Creating SHAP importance chart...")

plot_data = importance.head(20).sort_values(
    "mean_absolute_shap"
)

plt.figure(figsize=(11, 8))

plt.barh(
    plot_data["feature"],
    plot_data["mean_absolute_shap"],
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Feature")

plt.title(
    "XGBoost - Global SHAP Feature Importance"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "xgboost_shap_global_importance.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# 10. SHAP DISTRIBUTION CHART
# ============================================================

print("\n7. Creating SHAP distribution chart...")

top_features = importance.head(12)["feature"].tolist()

feature_indices = [
    FEATURES.index(feature)
    for feature in top_features
]

rng = np.random.default_rng(RANDOM_STATE)

plt.figure(figsize=(12, 9))

for position, feature_index in enumerate(feature_indices):

    values = shap_values[:, feature_index]

    jitter = rng.uniform(
        -0.25,
        0.25,
        size=len(values),
    )

    plt.scatter(
        values,
        position + jitter,
        s=8,
        alpha=0.25,
        label=None,
    )

plt.yticks(
    range(len(top_features)),
    top_features,
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=1,
)

plt.xlabel("SHAP Value")
plt.ylabel("Feature")

plt.title(
    "XGBoost - SHAP Contribution Distribution"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "xgboost_shap_distribution.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# 11. GENERATE EXPLAINABILITY REPORT
# ============================================================

print("\n8. Generating explainability report...")

report_path = (
    OUTPUT_DIR / "xgboost_shap_explainability_report.md"
)

with open(
    report_path,
    "w",
    encoding="utf-8",
) as report:

    report.write(
        "# XGBoost SHAP Explainability Report\n\n"
    )

    report.write("## Model and analysis details\n\n")
    report.write("- Model: XGBoost Regressor\n")
    report.write("- Explanation method: TreeSHAP\n")
    report.write(f"- Model features: {len(FEATURES)}\n")
    report.write(f"- SHAP sample size: {len(X):,}\n")
    report.write(f"- Training endpoint: d_{TRAIN_END}\n")
    report.write(
        "- Sampling: 20 observations per product-store series, "
        "random_state=42\n"
    )
    report.write(
        "- SHAP sample: reproducible random sample, random_state=42\n"
    )

    report.write("\n## SHAP prediction consistency\n\n")
    report.write(
        f"- Maximum reconstruction difference: {max_difference:.10f}\n"
    )

    report.write(
        "\n## Top 15 global features\n\n"
    )

    report.write(
        importance.head(15).to_markdown(index=False)
    )

    report.write("\n\n## Generated visualizations\n\n")
    report.write(
        "- `xgboost_shap_global_importance.png`\n"
    )
    report.write(
        "- `xgboost_shap_distribution.png`\n"
    )

    report.write("\n## Output files\n\n")
    report.write(
        "- `xgboost_shap_feature_importance.csv`\n"
    )
    report.write(
        "- `xgboost_shap_sample_explanations.csv`\n"
    )
    report.write(
        "- `xgboost_shap_top_local_explanations.csv`\n"
    )

    report.write(
        "\n## Interpretation limitations\n\n"
    )
    report.write(
        "- SHAP values explain model predictions, not causal effects.\n"
    )
    report.write(
        "- Global importance is based on a reproducible sample of "
        "2,000 reconstructed training records.\n"
    )
    report.write(
        "- The analysis explains the existing trained model; "
        "it does not independently validate forecasting accuracy.\n"
    )
    report.write(
        "- Categorical identifiers are numerically encoded, so "
        "their SHAP contributions should not be interpreted as "
        "ordered category effects.\n"
    )

print("\n" + "=" * 70)
print("XGBOOST SHAP ANALYSIS COMPLETED")
print("=" * 70)

print("\nGenerated files:")
print("1.", OUTPUT_DIR / "xgboost_shap_feature_importance.csv")
print("2.", OUTPUT_DIR / "xgboost_shap_sample_explanations.csv")
print("3.", OUTPUT_DIR / "xgboost_shap_top_local_explanations.csv")
print("4.", report_path)
print("5.", FIGURE_DIR / "xgboost_shap_global_importance.png")
print("6.", FIGURE_DIR / "xgboost_shap_distribution.png")
