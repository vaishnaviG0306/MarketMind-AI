from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = ROOT / "reports" / "generated" / "customer_intelligence"
FIGURE_DIR = ROOT / "reports" / "figures" / "customer_intelligence"

summary = pd.read_csv(
    DATA_DIR / "customer_purchase_behavior_summary.csv"
)

frequency = pd.read_csv(
    DATA_DIR / "customer_order_frequency.csv"
)

basket = pd.read_csv(
    DATA_DIR / "customer_basket_size_distribution.csv"
)

reorder = pd.read_csv(
    DATA_DIR / "customer_reorder_behavior.csv"
)

day_patterns = pd.read_csv(
    DATA_DIR / "customer_order_day_patterns.csv"
)

hour_patterns = pd.read_csv(
    DATA_DIR / "customer_order_hour_patterns.csv"
)

metrics = summary.iloc[0]

day_names = [
    "Sunday", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday"
]

peak_day = day_patterns.loc[
    day_patterns["total_orders"].idxmax()
]

peak_hour = hour_patterns.loc[
    hour_patterns["total_orders"].idxmax()
]

largest_reorder_category = reorder.loc[
    reorder["customer_count"].idxmax()
]

report = []

report.extend([
    "# MarketMind AI",
    "## Customer Purchase Behavior Analysis Report",
    "",
    "### 1. Project Overview",
    "",
    "This analysis examines customer ordering frequency, average basket size, "
    "reorder behavior, and ordering time patterns using the Instacart "
    "Market Basket Analysis dataset.",
    "",
    "### 2. Dataset Overview",
    "",
    f"- Total customers: {int(metrics['total_customers']):,}",
    f"- Average orders per customer: {metrics['avg_orders_per_customer']:.2f}",
    f"- Average basket size per customer: {metrics['avg_basket_size']:.2f}",
    f"- Average customer reorder ratio: {metrics['avg_reorder_ratio']:.4f}",
    "",
    "### 3. Customer Order Frequency",
    "",
    frequency.to_markdown(index=False),
    "",
    "![Customer Order Frequency](../../figures/customer_intelligence/customer_order_frequency.png)",
    "",
    "### 4. Customer Basket Size Distribution",
    "",
    basket.to_markdown(index=False),
    "",
    "![Customer Basket Size](../../figures/customer_intelligence/customer_basket_size_distribution.png)",
    "",
    "### 5. Customer Reorder Behavior",
    "",
    reorder.to_markdown(index=False),
    "",
    "![Customer Reorder Behavior](../../figures/customer_intelligence/customer_reorder_behavior.png)",
    "",
    "### 6. Ordering Patterns by Day",
    "",
    day_patterns.to_markdown(index=False),
    "",
    f"- Highest order volume day: {day_names[int(peak_day['order_dow'])]}",
    "",
    "![Orders by Day](../../figures/customer_intelligence/customer_orders_by_day.png)",
    "",
    "### 7. Ordering Patterns by Hour",
    "",
    hour_patterns.to_markdown(index=False),
    "",
    f"- Highest order volume hour: {int(peak_hour['order_hour'])}:00",
    "",
    "![Orders by Hour](../../figures/customer_intelligence/customer_orders_by_hour.png)",
    "",
    "### 8. Key Findings",
    "",
    f"- The analysis covers {int(metrics['total_customers']):,} customers.",
    f"- Average recorded orders per customer: {metrics['avg_orders_per_customer']:.2f}.",
    f"- Average basket size per customer: {metrics['avg_basket_size']:.2f} items.",
    f"- Average reorder ratio: {metrics['avg_reorder_ratio']:.4f}.",
    f"- Largest customer reorder category: {largest_reorder_category['reorder_category']}.",
    f"- Highest order volume occurs on {day_names[int(peak_day['order_dow'])]}.",
    f"- Highest order volume hour: {int(peak_hour['order_hour'])}:00.",
    "",
    "### 9. Methodology",
    "",
    "- Customer order frequency is calculated from the prepared customer summary.",
    "- Average basket size is calculated at customer level.",
    "- Reorder ratio represents the proportion of purchased items marked as reordered.",
    "- Day and hour patterns are calculated from historical customer orders.",
    "",
    "### 10. Limitations",
    "",
    "- The dataset does not provide actual calendar dates for customer orders.",
    "- The dataset does not provide actual product selling prices or customer spending.",
    "- Customer ordering patterns reflect historical Instacart data.",
    "- The average basket size reported here is the average of customer-level average basket sizes.",
    "",
    "### 11. Conclusion",
    "",
    "The analysis provides insights into customer purchase frequency, basket "
    "characteristics, reorder behavior, and ordering time patterns. These "
    "findings can support customer segmentation, product recommendations, "
    "and retail demand planning.",
    ""
])

report_path = DATA_DIR / "customer_purchase_behavior_report.md"

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n========== MARKETMIND AI ==========")
print("CUSTOMER PURCHASE BEHAVIOR REPORT")
print("===================================")
print(f"\nReport saved: {report_path}")
print("\nCUSTOMER PURCHASE BEHAVIOR REPORT COMPLETED")
print("===================================")