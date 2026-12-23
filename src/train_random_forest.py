
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("\n========== MARKETMIND AI ==========")
print(" RANDOM FOREST TRAINING AND EVALUATION")
print("===================================\n")

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "processed" / "sales_features_v1"
TRAIN_FILE = (
    ROOT / "data" / "processed" / "ml_training_v1"
    / "random_forest_train_sample.parquet"
)

OUTPUT_DIR = ROOT / "models" / "random_forest"
REPORT_DIR = ROOT / "reports" / "generated"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = OUTPUT_DIR / "random_forest_model.joblib"
METRICS_FILE = REPORT_DIR / "random_forest_metrics.csv"
IMPORTANCE_FILE = REPORT_DIR / "random_forest_feature_importance.csv"

TRAIN_END = 1885

CATEGORICAL_COLUMNS = [
    "item_id",
    "store_id",
    "cat_id",
    "dept_id",
    "state_id",
]

FEATURE_COLUMNS = [
    "item_id",
    "store_id",
    "cat_id",
    "dept_id",
    "state_id",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "sell_price",
    "price_missing",
    "wday",
    "month",
    "year",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]

# --------------------------------------------------
# 1. Load training sample
# --------------------------------------------------

print("1. LOADING TRAINING SAMPLE")

train = pd.read_parquet(TRAIN_FILE)

print("Training records:", f"{len(train):,}")

X_train = train[FEATURE_COLUMNS].astype("float32")
y_train = train["units_sold"].astype("float32")

print("Training features:", len(FEATURE_COLUMNS))

# --------------------------------------------------
# 2. Build consistent category mappings
# --------------------------------------------------

print("\n2. BUILDING CATEGORY MAPPINGS")

partition_files = sorted(FEATURE_DIR.glob("part_*.parquet"))

category_values = {
    column: set()
    for column in CATEGORICAL_COLUMNS
}

for index, file_path in enumerate(partition_files, start=1):

    part = pd.read_parquet(
        file_path,
        columns=CATEGORICAL_COLUMNS
    )

    for column in CATEGORICAL_COLUMNS:
        category_values[column].update(
            part[column].dropna().unique()
        )

    if index % 30 == 0:
        print(f"Scanned {index}/{len(partition_files)} partitions")

category_maps = {
    column: {
        value: code
        for code, value in enumerate(sorted(values))
    }
    for column, values in category_values.items()
}

# Check that training codes match the global mappings
for column in CATEGORICAL_COLUMNS:

    expected_codes = set(category_maps[column].values())
    actual_codes = set(train[column].unique())

    if actual_codes != expected_codes:
        raise ValueError(
            f"Category mapping mismatch for {column}"
        )

print("Consistent category mappings verified.")

# --------------------------------------------------
# 3. Train Random Forest
# --------------------------------------------------

print("\n3. TRAINING RANDOM FOREST")

model = RandomForestRegressor(
    n_estimators=50,
    max_depth=14,
    min_samples_leaf=5,
    max_features=0.8,
    n_jobs=2,
    random_state=42,
    verbose=1,
)

model.fit(X_train, y_train)

print("\nRandom Forest training completed.")

# Save trained model
joblib.dump(model, MODEL_FILE)

print("Model saved:", MODEL_FILE)

# --------------------------------------------------
# 4. Evaluate on untouched validation period
# --------------------------------------------------

print("\n4. VALIDATION EVALUATION")

total_actual = 0.0
total_absolute_error = 0.0
total_squared_error = 0.0
total_records = 0
total_forecast = 0.0

for index, file_path in enumerate(partition_files, start=1):

    df = pd.read_parquet(file_path)

    day_number = df["d"].str.extract(r"(\d+)")[0].astype(int)

    validation = df.loc[day_number > TRAIN_END].copy()

    if validation.empty:
        continue

    # Encode categories using the training mappings
    for column in CATEGORICAL_COLUMNS:
        validation[column] = (
            validation[column]
            .map(category_maps[column])
        )

        if validation[column].isna().any():
            raise ValueError(
                f"Unknown category in validation: {column}"
            )

    # Handle missing selling prices
    validation["price_missing"] = (
        validation["sell_price"].isna().astype("int8")
    )

    validation["sell_price"] = (
        validation["sell_price"].fillna(-1)
    )

    X_validation = (
        validation[FEATURE_COLUMNS].astype("float32")
    )

    actual = validation["units_sold"].to_numpy(
        dtype=np.float64
    )

    predictions = model.predict(X_validation)

    # Demand cannot be negative
    predictions = np.maximum(predictions, 0)

    errors = actual - predictions

    total_actual += actual.sum()
    total_forecast += predictions.sum()
    total_absolute_error += np.abs(errors).sum()
    total_squared_error += np.square(errors).sum()
    total_records += len(actual)

    if index % 20 == 0:
        print(
            f"Evaluated {index}/{len(partition_files)} partitions"
        )

# --------------------------------------------------
# 5. Calculate metrics
# --------------------------------------------------

mae = total_absolute_error / total_records

rmse = np.sqrt(
    total_squared_error / total_records
)

wape = (
    total_absolute_error / total_actual
) * 100

mean_bias = (
    total_actual - total_forecast
) / total_records

print("\n========== RANDOM FOREST RESULTS ==========")

print("Validation records:", f"{total_records:,}")
print("Actual total sales:", f"{total_actual:,.0f}")
print("Forecast total sales:", f"{total_forecast:,.2f}")

print("\nMAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("WAPE:", round(wape, 2), "%")
print("Mean bias:", round(mean_bias, 4))

# --------------------------------------------------
# 6. Save metrics and feature importance
# --------------------------------------------------

metrics = pd.DataFrame([{
    "model": "Random Forest",
    "validation_records": total_records,
    "mae": mae,
    "rmse": rmse,
    "wape_percent": wape,
    "actual_sales": total_actual,
    "forecast_sales": total_forecast,
    "mean_bias": mean_bias,
}])

metrics.to_csv(METRICS_FILE, index=False)

importance = pd.DataFrame({
    "feature": FEATURE_COLUMNS,
    "importance": model.feature_importances_,
}).sort_values(
    "importance",
    ascending=False
)

importance.to_csv(IMPORTANCE_FILE, index=False)

print("\nSaved metrics:", METRICS_FILE)
print("Saved feature importance:", IMPORTANCE_FILE)

print("\nTOP 10 IMPORTANT FEATURES")
print(importance.head(10).to_string(index=False))

print("\nRandom Forest experiment completed.")
