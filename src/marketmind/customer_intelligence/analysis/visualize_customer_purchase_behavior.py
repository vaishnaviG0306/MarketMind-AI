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
print("CUSTOMER PURCHASE BEHAVIOR VISUALIZATION")
print("===================================")


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Created: {filename}")


# 1. Customer order frequency

df = pd.read_csv(DATA_DIR / "customer_order_frequency.csv")

plt.figure(figsize=(12, 6))
plt.bar(df["total_orders"], df["customer_count"])
plt.title("Customer Order Frequency Distribution")
plt.xlabel("Total Orders")
plt.ylabel("Number of Customers")
plt.grid(axis="y", alpha=0.3)

save_chart("customer_order_frequency.png")


# 2. Average basket size distribution

df = pd.read_csv(DATA_DIR / "customer_basket_size_distribution.csv")

plt.figure(figsize=(12, 6))
plt.bar(df["basket_size"], df["customer_count"])
plt.title("Customer Average Basket Size Distribution")
plt.xlabel("Average Basket Size")
plt.ylabel("Number of Customers")
plt.grid(axis="y", alpha=0.3)

save_chart("customer_basket_size_distribution.png")


# 3. Customer reorder behavior

df = pd.read_csv(DATA_DIR / "customer_reorder_behavior.csv")

plt.figure(figsize=(9, 6))
plt.bar(df["reorder_category"], df["customer_count"])
plt.title("Customer Reorder Behavior")
plt.xlabel("Reorder Category")
plt.ylabel("Number of Customers")
plt.grid(axis="y", alpha=0.3)

save_chart("customer_reorder_behavior.png")


# 4. Orders by day of week

df = pd.read_csv(DATA_DIR / "customer_order_day_patterns.csv")

day_names = [
    "Sunday", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday"
]

plt.figure(figsize=(10, 6))
plt.bar(
    df["order_dow"].map(dict(enumerate(day_names))),
    df["total_orders"]
)
plt.title("Customer Orders by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Total Orders")
plt.xticks(rotation=30)
plt.grid(axis="y", alpha=0.3)

save_chart("customer_orders_by_day.png")


# 5. Orders by hour

df = pd.read_csv(DATA_DIR / "customer_order_hour_patterns.csv")

plt.figure(figsize=(12, 6))
plt.plot(
    df["order_hour"],
    df["total_orders"],
    marker="o"
)
plt.title("Customer Orders by Hour of Day")
plt.xlabel("Hour of Day")
plt.ylabel("Total Orders")
plt.xticks(range(0, 24))
plt.grid(alpha=0.3)

save_chart("customer_orders_by_hour.png")


print("\n===================================")
print("CUSTOMER BEHAVIOR VISUALIZATION COMPLETED")
print("===================================")