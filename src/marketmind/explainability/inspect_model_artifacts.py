from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

SEARCH_DIRS = [
    ROOT / "models",
    ROOT / "data" / "processed",
    ROOT / "reports" / "generated",
]

EXTENSIONS = {
    ".joblib",
    ".pkl",
    ".pickle",
    ".json",
    ".ubj",
    ".model",
    ".parquet",
}

print("\n" + "=" * 70)
print("MARKETMIND AI - MODEL ARTIFACT INSPECTION")
print("=" * 70)

for directory in SEARCH_DIRS:
    print(f"\nSEARCH DIRECTORY: {directory}")

    if not directory.exists():
        print("Directory does not exist.")
        continue

    files = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )

    if not files:
        print("No matching artifacts found.")
        continue

    for path in files:
        relative_path = path.relative_to(ROOT)
        size_mb = path.stat().st_size / (1024 * 1024)

        print(f"{relative_path} | {size_mb:.2f} MB")

print("\n" + "=" * 70)
print("MODEL ARTIFACT INSPECTION COMPLETED")
print("=" * 70)