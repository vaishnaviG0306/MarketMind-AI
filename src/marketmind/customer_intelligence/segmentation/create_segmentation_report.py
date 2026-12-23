
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[4]

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "generated"
    / "customer_intelligence"
)

PROFILE_FILE = REPORT_DIR / "customer_segment_profiles.csv"
EVALUATION_FILE = REPORT_DIR / "customer_cluster_evaluation.csv"

OUTPUT_FILE = REPORT_DIR / "customer_segmentation_report.md"


profiles = pd.read_csv(PROFILE_FILE)
evaluation = pd.read_csv(EVALUATION_FILE)

best_row = evaluation.loc[
    evaluation["silhouette_score"].idxmax()
]

best_k = int(best_row["clusters"])
best_score = float(best_row["silhouette_score"])

total_customers = int(profiles["customer_count"].sum())


with open(OUTPUT_FILE, "w", encoding="utf-8") as report:

    report.write("# MarketMind AI\n")
    report.write("## Customer Segmentation - Experiment Report\n\n")

    report.write("### 1. Dataset Overview\n\n")
    report.write(f"- Total customers analyzed: {total_customers:,}\n")
    report.write("- Dataset: Instacart Market Basket Analysis\n")
    report.write(
        "- Customer features: order frequency, basket size, "
        "reorder ratio, ordering interval and ordering time.\n"
    )
    report.write("- Monetary spending data: Not available.\n\n")

    report.write("### 2. Clustering Evaluation\n\n")
    report.write("| Clusters | Silhouette Score |\n")
    report.write("|---:|---:|\n")

    for _, row in evaluation.iterrows():
        report.write(
            f"| {int(row['clusters'])} | "
            f"{row['silhouette_score']:.4f} |\n"
        )

    report.write(f"\nSelected clusters: **{best_k}**\n\n")
    report.write(f"Best silhouette score: **{best_score:.4f}**\n\n")

    report.write("### 3. Customer Segment Profiles\n\n")
    report.write(
        "The following metrics are calculated using original-scale "
        "customer features, not log-transformed clustering values.\n\n"
    )

    for _, row in profiles.iterrows():

        segment = int(row["segment_id"])

        report.write(f"#### Segment {segment}\n\n")
        report.write(
            f"- Customers: {int(row['customer_count']):,}\n"
        )
        report.write(
            f"- Average total orders: {row['total_orders']:.2f}\n"
        )
        report.write(
            f"- Average days between orders: "
            f"{row['avg_days_between_orders']:.2f}\n"
        )
        report.write(
            f"- Average items purchased: "
            f"{row['total_items_purchased']:.2f}\n"
        )
        report.write(
            f"- Average basket size: "
            f"{row['avg_basket_size']:.2f}\n"
        )
        report.write(
            f"- Average reorder ratio: "
            f"{row['avg_reorder_ratio']:.4f}\n"
        )
        report.write(
            f"- Basket size standard deviation: "
            f"{row['basket_size_stddev']:.2f}\n"
        )
        report.write(
            f"- Average order hour: "
            f"{row['avg_order_hour']:.2f}\n\n"
        )

    report.write("### 4. Methodology\n\n")
    report.write(
        "- Customer-level behavioral features were created.\n"
    )
    report.write(
        "- Skewed count and basket features were log-transformed "
        "for clustering only.\n"
    )
    report.write(
        "- Original-scale features were preserved for segment "
        "profile reporting.\n"
    )
    report.write(
        "- Features were standardized using StandardScaler.\n"
    )
    report.write(
        "- K-Means clustering was evaluated for K = 3, 4, 5, 6.\n"
    )
    report.write(
        "- Silhouette score was calculated on a fixed "
        "10,000-customer evaluation sample.\n\n"
    )

    report.write("### 5. Limitations\n\n")
    report.write(
        "- Instacart does not provide actual product prices "
        "or customer spending amounts.\n"
    )
    report.write(
        "- Segments represent observed historical behavior.\n"
    )
    report.write(
        "- The selected cluster count is based on silhouette "
        "score and should also be reviewed for business usefulness.\n"
    )
    report.write(
        "- The evaluation sample is the first 10,000 customers "
        "in the loaded dataset, not a random sample.\n\n"
    )

    report.write("### 6. Conclusion\n\n")
    report.write(
        f"The experiment selected {best_k} customer segments "
        f"with a silhouette score of {best_score:.4f}. "
        "The resulting original-scale profiles provide a foundation "
        "for customer intelligence and targeted retail strategies.\n"
    )


print("\n========== MARKETMIND AI ==========")
print("CUSTOMER SEGMENTATION REPORT")
print("===================================")
print(f"\nReport saved: {OUTPUT_FILE}")
print("\nCUSTOMER SEGMENTATION REPORT CREATED")
print("===================================")
