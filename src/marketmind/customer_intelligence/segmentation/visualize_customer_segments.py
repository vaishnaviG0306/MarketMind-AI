
from pathlib import Path

import duckdb
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATABASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "instacart"
    / "instacart.duckdb"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "generated"
    / "customer_intelligence"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "reports"
    / "figures"
    / "customer_intelligence"
)

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PROFILE_FILE = REPORT_DIR / "customer_segment_profiles.csv"
ASSIGNMENT_FILE = REPORT_DIR / "customer_segment_assignments.csv"


print("\n========== MARKETMIND AI ==========")
print("CUSTOMER SEGMENT VISUALIZATION")
print("===================================\n")


# Load corrected original-scale segment profiles.
profiles = pd.read_csv(PROFILE_FILE)

assignments = pd.read_csv(ASSIGNMENT_FILE)


# 1. Customer distribution across segments.
plt.figure(figsize=(9, 6))

plt.bar(
    profiles["segment_id"].astype(str),
    profiles["customer_count"]
)

plt.title("Customer Distribution Across Segments")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "customer_segment_distribution.png",
    dpi=300
)

plt.close()

print("Created customer segment distribution chart.")


# 2. Original-scale customer behavior comparison.
metrics = [
    "total_orders",
    "avg_days_between_orders",
    "total_items_purchased",
    "avg_basket_size",
    "avg_reorder_ratio",
    "basket_size_stddev",
    "avg_order_hour",
]

metric_labels = {
    "total_orders": "Average Orders per Customer",
    "avg_days_between_orders": "Average Days Between Orders",
    "total_items_purchased": "Average Items Purchased per Customer",
    "avg_basket_size": "Average Basket Size",
    "avg_reorder_ratio": "Average Reorder Ratio",
    "basket_size_stddev": "Basket Size Standard Deviation",
    "avg_order_hour": "Average Order Hour",
}

for metric in metrics:

    plt.figure(figsize=(9, 6))

    values = profiles[metric]

    if metric == "avg_reorder_ratio":
        values = values * 100

    plt.bar(
        profiles["segment_id"].astype(str),
        values
    )

    plt.title(
        f"{metric_labels[metric]} by Customer Segment"
    )

    plt.xlabel("Customer Segment")

    if metric == "avg_reorder_ratio":
        plt.ylabel("Reorder Ratio (%)")
    else:
        plt.ylabel(metric_labels[metric])

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{metric}_by_segment.png",
        dpi=300
    )

    plt.close()

    print(f"Created {metric} comparison chart.")


# 3. Customer feature correlation using individual customer records.
connection = duckdb.connect(str(DATABASE_PATH))

customer_data = connection.execute("""
    SELECT
        f.total_orders,
        f.avg_days_between_orders,
        f.total_items_purchased,
        f.avg_basket_size,
        f.avg_reorder_ratio,
        f.basket_size_stddev,
        f.avg_order_hour,
        a.segment_id
    FROM customer_features f
    INNER JOIN read_csv_auto(?) a
        ON f.user_id = a.user_id
""", [str(ASSIGNMENT_FILE)]).fetchdf()

connection.close()


feature_columns = [
    "total_orders",
    "avg_days_between_orders",
    "total_items_purchased",
    "avg_basket_size",
    "avg_reorder_ratio",
    "basket_size_stddev",
    "avg_order_hour",
]


# 4. Customer feature correlation heatmap.
plt.figure(figsize=(11, 8))

correlation = customer_data[feature_columns].corr()

plt.imshow(
    correlation,
    aspect="auto",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(feature_columns)),
    feature_columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(feature_columns)),
    feature_columns
)

plt.title("Customer Feature Correlation")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "customer_feature_correlation.png",
    dpi=300
)

plt.close()

print("Created customer feature correlation chart.")


# 5. Save a segment profile comparison table.
profile_comparison = profiles[
    ["segment_id"] + metrics + ["customer_count"]
].copy()

profile_comparison.to_csv(
    REPORT_DIR / "customer_segment_profile_comparison.csv",
    index=False
)

print("Created customer segment profile comparison CSV.")


print("\nSaved visualizations in:")
print(FIGURE_DIR)

print("\n===================================")
print("CUSTOMER VISUALIZATION COMPLETED")
print("===================================")
