from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[4]

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "generated" / "customer_intelligence"
)

FIGURE_DIR = (
    PROJECT_ROOT / "reports" / "figures" / "customer_intelligence"
)

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("\n========== MARKETMIND AI ==========")
print("PRODUCT PERFORMANCE VISUALIZATION")
print("===================================\n")

top_products = pd.read_csv(REPORT_DIR / "top_20_products.csv")
departments = pd.read_csv(
    REPORT_DIR / "department_product_performance.csv"
)
reordered = pd.read_csv(
    REPORT_DIR / "top_reordered_products.csv"
)

# 1. Top 20 products by purchase count
top = top_products.sort_values("total_purchases")

plt.figure(figsize=(12, 9))
plt.barh(top["product_name"], top["total_purchases"])
plt.title("Top 20 Products by Purchase Count")
plt.xlabel("Total Purchases")
plt.ylabel("Product")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "top_20_products.png",
    dpi=300
)
plt.close()

print("Created top 20 products chart.")

# 2. Department-level purchase performance
department_plot = departments.sort_values("total_purchases")

plt.figure(figsize=(12, 9))
plt.barh(
    department_plot["department"],
    department_plot["total_purchases"]
)
plt.title("Product Purchases by Department")
plt.xlabel("Total Purchases")
plt.ylabel("Department")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "department_purchase_performance.png",
    dpi=300
)
plt.close()

print("Created department purchase chart.")

# 3. Department-level average reorder rate
reorder_plot = departments.sort_values("avg_product_reorder_rate")

plt.figure(figsize=(12, 9))
plt.barh(
    reorder_plot["department"],
    reorder_plot["avg_product_reorder_rate"]
)
plt.title("Average Product Reorder Rate by Department")
plt.xlabel("Average Reorder Rate")
plt.ylabel("Department")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "department_reorder_performance.png",
    dpi=300
)
plt.close()

print("Created department reorder chart.")

# 4. Top reordered products
top_reordered = reordered.sort_values("reorder_rate")

plt.figure(figsize=(12, 9))
plt.barh(
    top_reordered["product_name"],
    top_reordered["reorder_rate"]
)
plt.title("Top 20 Products by Reorder Rate")
plt.xlabel("Reorder Rate")
plt.ylabel("Product")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "top_reordered_products.png",
    dpi=300
)
plt.close()

print("Created top reordered products chart.")

print("\nSaved charts in:")
print(FIGURE_DIR)

print("\n===================================")
print("PRODUCT VISUALIZATION COMPLETED")
print("===================================")