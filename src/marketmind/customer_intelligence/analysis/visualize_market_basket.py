from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = ROOT / "reports" / "generated" / "customer_intelligence"
FIGURE_DIR = ROOT / "reports" / "figures" / "customer_intelligence"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "market_basket_association_rules.csv"

df = pd.read_csv(INPUT_FILE)

print("\n========== MARKETMIND AI ==========")
print("MARKET BASKET VISUALIZATION")
print("===================================")

if df.empty:
    raise ValueError("No association results found.")

# 1. Top 20 product pairs by lift

top_lift = df.nlargest(20, "lift").copy()

top_lift["product_pair"] = (
    top_lift["product_a"] + " + " + top_lift["product_b"]
)

top_lift = top_lift.sort_values("lift")

plt.figure(figsize=(14, 9))
plt.barh(top_lift["product_pair"], top_lift["lift"])
plt.title("Top 20 Product Associations by Lift")
plt.xlabel("Lift")
plt.ylabel("Product Pair")
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "market_basket_top_lift.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("Created: market_basket_top_lift.png")


# 2. Top 20 product pairs by co-purchase count

top_pairs = df.nlargest(20, "pair_order_count").copy()

top_pairs["product_pair"] = (
    top_pairs["product_a"] + " + " + top_pairs["product_b"]
)

top_pairs = top_pairs.sort_values("pair_order_count")

plt.figure(figsize=(14, 9))
plt.barh(
    top_pairs["product_pair"],
    top_pairs["pair_order_count"]
)
plt.title("Top 20 Frequently Co-Purchased Product Pairs")
plt.xlabel("Number of Orders Containing Both Products")
plt.ylabel("Product Pair")
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "market_basket_top_pairs.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("Created: market_basket_top_pairs.png")


# 3. Support versus confidence

plt.figure(figsize=(10, 7))
plt.scatter(
    df["support"],
    df["confidence_a_to_b"],
    alpha=0.6
)
plt.title("Support vs Confidence")
plt.xlabel("Support")
plt.ylabel("Confidence (A to B)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "market_basket_support_confidence.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("Created: market_basket_support_confidence.png")


# 4. Confidence in both directions

plt.figure(figsize=(9, 7))
plt.scatter(
    df["confidence_a_to_b"],
    df["confidence_b_to_a"],
    alpha=0.6
)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("Directional Confidence Comparison")
plt.xlabel("Confidence: A to B")
plt.ylabel("Confidence: B to A")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "market_basket_directional_confidence.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("Created: market_basket_directional_confidence.png")


print("\n===================================")
print("MARKET BASKET VISUALIZATION COMPLETED")
print("===================================")