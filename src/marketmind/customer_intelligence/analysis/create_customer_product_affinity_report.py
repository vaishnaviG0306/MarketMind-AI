from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = ROOT / "reports" / "generated" / "customer_intelligence"

summary = pd.read_csv(
    DATA_DIR / "customer_product_affinity_summary.csv"
)

top_products = pd.read_csv(
    DATA_DIR / "top_customer_products.csv"
)

department_products = pd.read_csv(
    DATA_DIR / "department_top_products.csv"
)

diversity = pd.read_csv(
    DATA_DIR / "customer_product_diversity.csv"
)

reorder = pd.read_csv(
    DATA_DIR / "top_products_by_reorder.csv"
)

metrics = summary.iloc[0]

report = [
    "# MarketMind AI",
    "## Customer Product Affinity Analysis Report",
    "",
    "### 1. Project Overview",
    "",
    "This analysis examines customer-product relationships, product popularity, "
    "department-level preferences, customer product diversity, and reorder behavior "
    "using the Instacart Market Basket Analysis dataset.",
    "",
    "### 2. Dataset Overview",
    "",
    f"- Customers analyzed: {int(metrics['customers_analyzed']):,}",
    f"- Unique products: {int(metrics['unique_products']):,}",
    f"- Product purchases: {int(metrics['total_product_purchases']):,}",
    f"- Departments analyzed: {int(metrics['departments_analyzed']):,}",
    "",
    "### 3. Top 20 Products by Purchase Volume",
    "",
    top_products.head(20).to_markdown(index=False),
    "",
    "![Top Customer Products](../../figures/customer_intelligence/top_customer_products.png)",
    "",
    "### 4. Most Purchased Products by Department",
    "",
    department_products.to_markdown(index=False),
    "",
    "![Top Product by Department](../../figures/customer_intelligence/top_product_by_department.png)",
    "",
    "### 5. Customer Product Diversity",
    "",
    "This analysis measures how many distinct products each customer purchased.",
    "",
    diversity.describe().to_markdown(),
    "",
    "![Customer Product Diversity](../../figures/customer_intelligence/customer_product_diversity.png)",
    "",
    "### 6. Products by Reorder Rate",
    "",
    "Products are included in this ranking only when they have at least 100 recorded purchases.",
    "",
    reorder.head(20).to_markdown(index=False),
    "",
    "![Products by Reorder Rate](../../figures/customer_intelligence/top_products_by_reorder_rate.png)",
    "",
    "### 7. Methodology",
    "",
    "- Purchase volume is calculated from historical product-order records.",
    "- Product-level unique customers are counted using distinct customer IDs.",
    "- Department rankings use product purchase counts within each department.",
    "- Customer product diversity is measured using distinct products purchased.",
    "- Reorder rate is the average of the reordered indicator.",
    "",
    "### 8. Limitations",
    "",
    "- The dataset does not include actual product selling prices.",
    "- Product affinity in this report does not establish that two products were purchased together in the same order.",
    "- The analysis reflects historical Instacart customer behavior.",
    "- High reorder rates should be interpreted alongside purchase volume.",
    "",
    "### 9. Conclusion",
    "",
    "The analysis identifies popular products, department preferences, customer "
    "product diversity, and products with high reorder rates. These findings "
    "provide a foundation for personalized product recommendations and "
    "market-basket analysis.",
    ""
]

report_path = DATA_DIR / "customer_product_affinity_report.md"

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n========== MARKETMIND AI ==========")
print("CUSTOMER PRODUCT AFFINITY REPORT")
print("===================================")
print(f"\nReport saved: {report_path}")
print("\nCUSTOMER PRODUCT AFFINITY REPORT COMPLETED")
print("===================================")