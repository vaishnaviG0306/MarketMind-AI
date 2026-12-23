from pathlib import Path

import joblib
import duckdb


ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = ROOT / "models" / "xgboost" / "xgboost_model.joblib"
DATA_DIR = ROOT / "data" / "processed" / "sales_features_v1"

print("\n" + "=" * 65)
print("MARKETMIND AI - XGBOOST MODEL DETAILS")
print("=" * 65)

print("\n1. Loading trained model...")

model = joblib.load(MODEL_PATH)

print("Model type:", type(model))
print("Model path:", MODEL_PATH)

print("\n2. Model input features...")

if hasattr(model, "feature_names_in_"):
    features = list(model.feature_names_in_)
    print("Feature names from model:")
    for feature in features:
        print("-", feature)
elif hasattr(model, "get_booster"):
    booster = model.get_booster()
    features = booster.feature_names
    print("Feature names from XGBoost booster:")
    print(features)
else:
    features = None
    print("Feature names are not directly available.")

if hasattr(model, "n_features_in_"):
    print("Number of input features:", model.n_features_in_)

print("\n3. Inspecting training data schema...")

connection = duckdb.connect()

parquet_pattern = str(DATA_DIR / "*.parquet").replace("\\", "/")

schema = connection.execute(
    f"DESCRIBE SELECT * FROM read_parquet('{parquet_pattern}')"
).fetchdf()

print(schema[["column_name", "column_type"]].to_string(index=False))

print("\n4. Sample training data...")

sample = connection.execute(
    f"""
    SELECT *
    FROM read_parquet('{parquet_pattern}')
    LIMIT 5
    """
).fetchdf()

print(sample.to_string(index=False))

connection.close()

print("\n" + "=" * 65)
print("XGBOOST MODEL INSPECTION COMPLETED")
print("=" * 65)