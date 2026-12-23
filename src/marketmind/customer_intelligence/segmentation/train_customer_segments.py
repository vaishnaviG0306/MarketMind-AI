
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATABASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "instacart"
    / "instacart.duckdb"
)

MODEL_DIR = PROJECT_ROOT / "models" / "customer_intelligence"

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "generated"
    / "customer_intelligence"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


print("\n========== MARKETMIND AI ==========")
print("CUSTOMER SEGMENTATION")
print("===================================\n")


# Load customer features.
connection = duckdb.connect(str(DATABASE_PATH))

df = connection.execute("""
    SELECT
        user_id,
        total_orders,
        avg_days_between_orders,
        total_items_purchased,
        avg_basket_size,
        avg_reorder_ratio,
        basket_size_stddev,
        avg_order_hour
    FROM customer_features
""").fetchdf()

connection.close()

print(f"Customers loaded: {len(df):,}")


feature_columns = [
    "total_orders",
    "avg_days_between_orders",
    "total_items_purchased",
    "avg_basket_size",
    "avg_reorder_ratio",
    "basket_size_stddev",
    "avg_order_hour",
]


# Handle missing values.
df[feature_columns] = df[feature_columns].fillna(
    df[feature_columns].median()
)


# Preserve original-scale values for segment reporting.
profile_df = df.copy(deep=True)


# Apply log transformation only to clustering features.
log_columns = [
    "total_orders",
    "total_items_purchased",
    "avg_basket_size",
    "basket_size_stddev",
]

for column in log_columns:
    df[column] = df[column].clip(lower=0)
    df[column] = np.log1p(df[column])


# Standardize transformed features.
scaler = StandardScaler()

scaled_features = scaler.fit_transform(
    df[feature_columns]
)


# Evaluate candidate cluster counts.
print("\nEvaluating candidate cluster counts...")

candidate_clusters = [3, 4, 5, 6]

results = []

sample_size = min(10000, len(df))

evaluation_sample = scaled_features[:sample_size]

for k in candidate_clusters:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    sample_labels = model.fit_predict(
        evaluation_sample
    )

    score = silhouette_score(
        evaluation_sample,
        sample_labels
    )

    results.append({
        "clusters": k,
        "silhouette_score": score
    })

    print(
        f"K={k} | Silhouette Score={score:.4f}"
    )


results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "customer_cluster_evaluation.csv",
    index=False
)


# Select the best cluster count.
best_k = int(
    results_df.loc[
        results_df["silhouette_score"].idxmax(),
        "clusters"
    ]
)

print(f"\nSelected cluster count: {best_k}")


# Train final KMeans model.
final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["segment_id"] = final_model.fit_predict(
    scaled_features
)


# Transfer assignments to original-scale features.
profile_df["segment_id"] = (
    df["segment_id"].to_numpy()
)


# Display segment counts.
print("\nCustomer segment counts:")

print(
    df["segment_id"]
    .value_counts()
    .sort_index()
    .to_string()
)


# Calculate profiles using original-scale values.
segment_profiles = (
    profile_df
    .groupby("segment_id")[feature_columns]
    .mean()
    .round(3)
)

segment_profiles["customer_count"] = (
    profile_df
    .groupby("segment_id")
    .size()
)


# Save corrected segment profiles.
segment_profiles.to_csv(
    REPORT_DIR / "customer_segment_profiles.csv"
)


# Save customer assignments.
df[["user_id", "segment_id"]].to_csv(
    REPORT_DIR / "customer_segment_assignments.csv",
    index=False
)


# Save trained model and preprocessing objects.
joblib.dump(
    final_model,
    MODEL_DIR / "kmeans_customer_segments.joblib"
)

joblib.dump(
    scaler,
    MODEL_DIR / "customer_feature_scaler.joblib"
)

joblib.dump(
    feature_columns,
    MODEL_DIR / "customer_feature_columns.joblib"
)


print("\nCustomer segment profiles (original scale):")

print(
    segment_profiles.to_string()
)


print("\nSaved files:")
print("- customer_cluster_evaluation.csv")
print("- customer_segment_profiles.csv")
print("- customer_segment_assignments.csv")
print("- kmeans_customer_segments.joblib")
print("- customer_feature_scaler.joblib")
print("- customer_feature_columns.joblib")


print("\n===================================")
print("CUSTOMER SEGMENTATION COMPLETED")
print("===================================")
