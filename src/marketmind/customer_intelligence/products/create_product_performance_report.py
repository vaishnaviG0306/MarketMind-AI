from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = ROOT / "reports" / "generated" / "customer_intelligence"
OUTPUT_DIR = DATA_DIR
FIGURE_DIR = ROOT / "reports" / "figures" / "customer_intelligence"

top_products = pd.read_csv(DATA_DIR / "top_20_products.csv")
department_data = pd.read_csv(DATA_DIR / "department_product_performance.csv")
top_reordered = pd.read_csv(DATA_DIR / "top_reordered_products.csv")

report_path = OUTPUT_DIR / "product_performance_report.md"

lines = []

lines.append("# MarketMind AI")
lines.append("## Product Performance Analysis Report")
lines.append("")
lines.append("### 1. Project Overview")
lines.append(
    "This report analyzes product-level purchasing behavior using "
    "the Instacart Market Basket Analysis dataset."
)
lines.append("")
lines.append("### 2. Dataset Overview")
lines.append("- Dataset: Instacart Market Basket Analysis")
lines.append("- Historical product purchases: 33,819,106")
lines.append("- Products with observed purchases: 49,685")
lines.append("- Total recorded reorders: 19,955,360")
lines.append("- Overall reorder rate: 59.01%")
lines.append("")
lines.append("### 3. Top 20 Products by Purchase Volume")
lines.append("")
lines.append(top_products.to_markdown(index=False))
lines.append("")
lines.append("### 4. Department-Level Performance")
lines.append("")
lines.append(department_data.to_markdown(index=False))
lines.append("")
lines.append("### 5. Top Products by Reorder Rate")
lines.append("")
lines.append(top_reordered.to_markdown(index=False))
lines.append("")
lines.append("### 6. Visualizations")
lines.append("")
for filename in [
    "top_20_products.png",
    "department_purchase_performance.png",
    "department_reorder_performance.png",
    "top_reordered_products.png",
]:
    lines.append(f"![{filename}](../../figures/customer_intelligence/{filename})")
    lines.append("")

lines.append("### 7. Methodology")
lines.append(
    "- Purchase volume is calculated using the number of historical "
    "product-order records."
)
lines.append(
    "- Unique customers are counted at the product level."
)
lines.append(
    "- Reorder rate is calculated as the average of the reordered indicator."
)
lines.append(
    "- Department-level customer counts, where summed from product-level "
    "counts, are not equivalent to distinct department customers."
)
lines.append("")
lines.append("### 8. Limitations")
lines.append(
    "- Instacart does not provide actual product selling prices in this dataset."
)
lines.append(
    "- Revenue and profit rankings cannot be calculated from these records."
)
lines.append(
    "- The analysis reflects historical Instacart purchasing behavior, "
    "not current retail demand."
)
lines.append("")
lines.append("### 9. Conclusion")
lines.append(
    "The product performance analysis identifies frequently purchased "
    "products, department-level purchase patterns, and products with "
    "high reorder rates. These results can support further customer "
    "intelligence and recommendation-system development."
)
lines.append("")

report_path.write_text("\n".join(lines), encoding="utf-8")

print("\n========== MARKETMIND AI ==========")
print("PRODUCT PERFORMANCE REPORT")
print("===================================")
print(f"\nReport saved: {report_path}")
print("\nPRODUCT PERFORMANCE REPORT COMPLETED")
print("===================================")