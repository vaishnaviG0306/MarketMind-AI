from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEARCH_DIRS = [
    ROOT / "src",
    ROOT / "notebooks",
]

KEYWORDS = [
    "XGBRegressor",
    "xgboost_model.joblib",
    "price_pct_change",
    "price_missing",
    "price_change",
]

print("\n" + "=" * 70)
print("MARKETMIND AI - FIND XGBOOST TRAINING SCRIPT")
print("=" * 70)

for directory in SEARCH_DIRS:
    if not directory.exists():
        continue

    for path in directory.rglob("*"):
        if path.suffix.lower() not in {".py", ".ipynb"}:
            continue

        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
            matched = [keyword for keyword in KEYWORDS if keyword in content]

            if matched:
                print("\nFile:", path.relative_to(ROOT))
                print("Matched keywords:", ", ".join(matched))

                lines = content.splitlines()

                for index, line in enumerate(lines):
                    if any(keyword in line for keyword in matched):
                        start = max(0, index - 3)
                        end = min(len(lines), index + 5)

                        print(f"\n--- Lines {start + 1}-{end} ---")
                        for line_number in range(start, end):
                            print(f"{line_number + 1}: {lines[line_number]}")

        except Exception as error:
            print(f"Could not inspect {path}: {error}")

print("\n" + "=" * 70)
print("SCRIPT SEARCH COMPLETED")
print("=" * 70)