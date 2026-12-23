
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"

OLD_MODEL_PATH = (
    ROOT / "models" / "random_forest"
    / "random_forest_model.joblib"
)

RF_V2_MODEL_PATH = (
    ROOT / "models" / "random_forest_v2"
    / "random_forest_v2.joblib"
)

MODEL_DIR = ROOT / "models" / "xgboost"
REPORT_DIR = ROOT / "reports" / "generated"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = 1885
SAMPLES_PER_SERIES = 20

CATEGORICAL_COLUMNS = [
    "item_id", "store_id", "cat_id", "dept_id", "state_id"
]

OLD_FEATURES = [
    "item_id", "store_id", "cat_id", "dept_id", "state_id",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
    "sell_price", "price_missing",
    "wday", "month", "year",
    "snap_CA", "snap_TX", "snap_WI",
]

NEW_FEATURES = OLD_FEATURES + [
    "price_change",
    "price_pct_change",
    "is_event",
    "is_national_event",
    "is_religious_event",
    "is_sporting_event",
    "is_cultural_event",
    "is_snap",
]

METHODS = [
    "moving_average",
    "old_random_forest",
    "random_forest_v2",
    "xgboost"
]

SEGMENTS = ["ALL", "HOBBIES", "CA_4"]


print("\n========== MARKETMIND AI ==========")
print(" XGBOOST FORECASTING EXPERIMENT")
print("===================================\n")


# --------------------------------------------------
# 2. CHECK AND LOAD EXISTING MODELS
# --------------------------------------------------

partition_files = sorted(
    FEATURE_DIR.glob("part_*.parquet")
)

if not partition_files:
    raise FileNotFoundError(
        "Feature partitions not found."
    )

for model_path in [
    OLD_MODEL_PATH,
    RF_V2_MODEL_PATH
]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Required model not found: {model_path}"
        )

old_model = joblib.load(OLD_MODEL_PATH)

rf_v2_model = joblib.load(RF_V2_MODEL_PATH)

print("Random Forest V1 loaded.")
print("Random Forest V2 loaded.")
print("Partitions found:", len(partition_files))


# --------------------------------------------------
# 3. BUILD CONSISTENT IDENTIFIER MAPPINGS
# --------------------------------------------------

print("\n1. Preparing identifier mappings...")

category_values = {
    column: set()
    for column in CATEGORICAL_COLUMNS
}

for index, file_path in enumerate(
    partition_files, start=1
):

    part = pd.read_parquet(
        file_path,
        columns=CATEGORICAL_COLUMNS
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

HOBBIES_CODE = category_maps["cat_id"]["HOBBIES"]
CA4_CODE = category_maps["store_id"]["CA_4"]

print("Identifier mappings prepared.")
print("HOBBIES code:", HOBBIES_CODE)
print("CA_4 code:", CA4_CODE)


# --------------------------------------------------
# 4. CREATE ADDITIONAL FEATURES
# --------------------------------------------------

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

    # Price changes.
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

    # Event features.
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

    # SNAP feature.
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
        default=0
    )

    df["is_snap"] = snap_by_state.astype("int8")

    return df


# --------------------------------------------------
# 5. PREPARE TRAINING SAMPLE
# --------------------------------------------------

print("\n2. Preparing XGBoost training data...")

print(
    "Sampling",
    SAMPLES_PER_SERIES,
    "days per product-store series."
)

training_samples = []

required_columns = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28"
]

for index, file_path in enumerate(
    partition_files, start=1
):

    df = pd.read_parquet(file_path)

    df = add_new_features(df)

    train = df.loc[
        df["day_number"] <= TRAIN_END
    ].copy()

    train = train.dropna(
        subset=required_columns
    )

    # Encode identifiers consistently.
    for column in CATEGORICAL_COLUMNS:

        train[column] = train[column].map(
            category_maps[column]
        )

    train["price_missing"] = (
        train["sell_price"].isna().astype("int8")
    )

    train["sell_price"] = (
        train["sell_price"].fillna(-1)
    )

    # Select 20 dates from every product-store series.
    sample = train.groupby(
        "id",
        group_keys=False
    ).sample(
        n=SAMPLES_PER_SERIES,
        random_state=42
    )

    # Keep only required training columns.
    training_samples.append(
        sample[
            ["id", "units_sold"] + NEW_FEATURES
        ]
    )

    if index % 20 == 0:
        print(
            f"Prepared {index}/{len(partition_files)} partitions"
        )


training_data = pd.concat(
    training_samples,
    ignore_index=True
)

X_train = training_data[
    NEW_FEATURES
].astype("float32")

y_train = training_data[
    "units_sold"
].astype("float32")

print("\nTraining records:", len(training_data))
print("Training features:", len(NEW_FEATURES))
print(
    "Product-store series:",
    training_data["id"].nunique()
)

del training_data
del training_samples


# --------------------------------------------------
# 6. TRAIN XGBOOST
# --------------------------------------------------

print("\n3. Training XGBoost model...")

xgb_model = XGBRegressor(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=2,
    random_state=42,
    verbosity=1
)

xgb_model.fit(
    X_train,
    y_train,
    verbose=False
)

xgb_model_path = (
    MODEL_DIR / "xgboost_model.joblib"
)

joblib.dump(
    xgb_model,
    xgb_model_path
)

print("XGBoost training completed.")
print("Saved model:", xgb_model_path)

del X_train
del y_train


# --------------------------------------------------
# 7. PREPARE EVALUATION STATISTICS
# --------------------------------------------------

stats = {
    segment: {
        method: {
            "records": 0,
            "actual_sales": 0.0,
            "forecast_sales": 0.0,
            "absolute_error": 0.0,
            "squared_error": 0.0,
        }
        for method in METHODS
    }
    for segment in SEGMENTS
}


def update_stats(
    segment,
    method,
    actual,
    predictions
):

    values = stats[segment][method]

    errors = actual - predictions

    values["records"] += len(actual)

    values["actual_sales"] += actual.sum()

    values["forecast_sales"] += predictions.sum()

    values["absolute_error"] += (
        np.abs(errors).sum()
    )

    values["squared_error"] += (
        np.square(errors).sum()
    )


# --------------------------------------------------
# 8. EVALUATE ALL MODELS
# --------------------------------------------------

print("\n4. Evaluating forecasting models...")

for index, file_path in enumerate(
    partition_files, start=1
):

    df = pd.read_parquet(file_path)

    df = add_new_features(df)

    validation = df.loc[
        df["day_number"] > TRAIN_END
    ].copy()

    if validation.empty:
        continue

    # Use the same mappings as training.
    for column in CATEGORICAL_COLUMNS:

        validation[column] = validation[column].map(
            category_maps[column]
        )

        if validation[column].isna().any():
            raise ValueError(
                f"Unknown category in {column}"
            )

    validation["price_missing"] = (
        validation["sell_price"].isna().astype("int8")
    )

    validation["sell_price"] = (
        validation["sell_price"].fillna(-1)
    )

    X_new = validation[
        NEW_FEATURES
    ].astype("float32")

    X_old = validation[
        OLD_FEATURES
    ].astype("float32")

    actual = validation[
        "units_sold"
    ].to_numpy(dtype=np.float64)

    predictions = {

        "moving_average": np.maximum(
            validation["rolling_mean_28"].to_numpy(
                dtype=np.float64
            ),
            0
        ),

        "old_random_forest": np.maximum(
            old_model.predict(X_old),
            0
        ),

        "random_forest_v2": np.maximum(
            rf_v2_model.predict(X_new),
            0
        ),

        "xgboost": np.maximum(
            xgb_model.predict(X_new),
            0
        )
    }

    # Overall results.
    for method in METHODS:

        update_stats(
            "ALL",
            method,
            actual,
            predictions[method]
        )

    # Segment results using numeric codes.
    hobbies_mask = (
        validation["cat_id"] == HOBBIES_CODE
    ).to_numpy()

    ca4_mask = (
        validation["store_id"] == CA4_CODE
    ).to_numpy()

    for segment, mask in [
        ("HOBBIES", hobbies_mask),
        ("CA_4", ca4_mask)
    ]:

        segment_actual = actual[mask]

        for method in METHODS:

            update_stats(
                segment,
                method,
                segment_actual,
                predictions[method][mask]
            )

    if index % 20 == 0:
        print(
            f"Evaluated {index}/{len(partition_files)} partitions"
        )


# --------------------------------------------------
# 9. CALCULATE METRICS
# --------------------------------------------------

print("\n5. Preparing model comparison report...")


def calculate_metrics(values):

    records = values["records"]

    actual_sales = values["actual_sales"]

    if records == 0:

        return {
            "records": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "wape": np.nan,
            "actual_sales": 0.0,
            "forecast_sales": 0.0
        }

    return {
        "records": records,

        "mae": (
            values["absolute_error"] / records
        ),

        "rmse": np.sqrt(
            values["squared_error"] / records
        ),

        "wape": (
            values["absolute_error"] / actual_sales * 100
            if actual_sales > 0
            else np.nan
        ),

        "actual_sales": actual_sales,

        "forecast_sales": values["forecast_sales"]
    }


rows = []

for segment in SEGMENTS:

    for method in METHODS:

        metrics = calculate_metrics(
            stats[segment][method]
        )

        rows.append({
            "segment": segment,
            "model": method,
            **metrics
        })


report = pd.DataFrame(rows)

report_path = (
    REPORT_DIR / "xgboost_model_comparison.csv"
)

report.to_csv(
    report_path,
    index=False
)


# --------------------------------------------------
# 10. XGBOOST FEATURE IMPORTANCE
# --------------------------------------------------

importance = pd.DataFrame({

    "feature": NEW_FEATURES,

    "importance": xgb_model.feature_importances_

}).sort_values(
    "importance",
    ascending=False
)

importance_path = (
    REPORT_DIR / "xgboost_feature_importance.csv"
)

importance.to_csv(
    importance_path,
    index=False
)


# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== MODEL COMPARISON ==========")

print(
    report.round(3).to_string(index=False)
)

print("\n========== TOP 15 XGBOOST FEATURES ==========")

print(
    importance.head(15).round(5).to_string(index=False)
)

print("\n========== BEST MODEL BY SEGMENT ==========")

for segment in SEGMENTS:

    segment_report = report.loc[
        (report["segment"] == segment)
        & report["wape"].notna()
    ]

    if segment_report.empty:
        print(f"{segment}: No records found.")
        continue

    best = segment_report.loc[
        segment_report["wape"].idxmin()
    ]

    print(
        f"{segment}: {best['model']} "
        f"(WAPE: {best['wape']:.2f}%)"
    )


# --------------------------------------------------
# 12. SAVE RESULTS
# --------------------------------------------------

print("\nSaved model:", xgb_model_path)
print("Saved comparison:", report_path)
print("Saved feature importance:", importance_path)

print("\nXGBoost experiment completed.")
