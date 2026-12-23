from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = ROOT / "reports" / "generated" / "customer_intelligence"
FIGURE_DIR = ROOT / "reports" / "figures" / "customer_intelligence"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("\n========== MARKETMIND AI ==========")
print("CUSTOMER PRODUCT AFFINITY VISUALIZATION")
print("===================================")


# 1. Top 20 products by customer purchases

df = pd.read_csv(DATA_DIR / "top_customer_products.csv")
top20 = df.head(20).sort_values("purchase_count")

plt.figure(figsize=(12, 8))
plt.barh(top20["product_name"], top20["purchase_count"])
plt.title("Top 20 Products by Purchase Volume")
plt.xlabel("Purchase Count")
plt.ylabel("Product")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "top_customer_products.png", dpi=300)
plt.close()

print("Created: top_customer_products.png")


# 2. Top products by department

df = pd.read_csv(DATA_DIR / "department_top_products.csv")

top_department_products = (
    df.sort_values(["department", "product_rank"])
    .groupby("department", group_keys=False)
    .head(1)
    .sort_values("purchase_count")
)

plt.figure(figsize=(12, 8))
plt.barh(
    top_department_products["department"],
    top_department_products["purchase_count"]
)
plt.title("Most Purchased Product in Each Department")
plt.xlabel("Purchase Count")
plt.ylabel("Department")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "top_product_by_department.png", dpi=300)
plt.close()

print("Created: top_product_by_department.png")


# 3. Customer product diversity distribution

df = pd.read_csv(DATA_DIR / "customer_product_diversity.csv")

plt.figure(figsize=(12, 6))
plt.hist(
    df["unique_products_purchased"],
    bins=50,
    edgecolor="black"
)
plt.title("Customer Product Diversity Distribution")
plt.xlabel("Number of Unique Products Purchased")
plt.ylabel("Number of Customers")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "customer_product_diversity.png", dpi=300)
plt.close()

print("Created: customer_product_diversity.png")


# 4. Top 20 products by reorder rate

df = pd.read_csv(DATA_DIR / "top_products_by_reorder.csv")
top20 = df.head(20).sort_values("reorder_rate")

plt.figure(figsize=(12, 8))
plt.barh(
    top20["product_name"],
    top20["reorder_rate"]
)
plt.title("Top 20 Products by Reorder Rate")
plt.xlabel("Reorder Rate")
plt.ylabel("Product")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "top_products_by_reorder_rate.png", dpi=300)
plt.close()

print("Created: top_products_by_reorder_rate.png")


print("\n===================================")
print("CUSTOMER PRODUCT AFFINITY VISUALIZATION COMPLETED")
print("===================================")