from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "random_forest_v2" / "random_forest_v2.joblib"


def main():
    print("\n========== MARKETMIND AI ==========")
    print(" RANDOM FOREST V2 MODEL INSPECTION")
    print("===================================\n")

    if not MODEL_PATH.exists():
        print("ERROR: Model file not found.")
        print(f"Expected location: {MODEL_PATH}")
        return

    model = joblib.load(MODEL_PATH)

    print("1. MODEL INFORMATION")
    print(f"Model type: {type(model).__name__}")

    if hasattr(model, "n_estimators"):
        print(f"Number of trees: {model.n_estimators}")

    if hasattr(model, "max_depth"):
        print(f"Maximum depth: {model.max_depth}")

    print("\n2. EXPECTED INPUT FEATURES")

    if hasattr(model, "feature_names_in_"):
        features = list(model.feature_names_in_)

        for index, feature in enumerate(features, start=1):
            print(f"{index:2}. {feature}")

        print(f"\nTotal features: {len(features)}")

    else:
        print("Feature names are not stored in this model.")

    print("\n3. MODEL FEATURE COUNT")

    if hasattr(model, "n_features_in_"):
        print(f"Expected feature count: {model.n_features_in_}")

    print("\n4. MODEL INSPECTION COMPLETE")
    print("===================================\n")


if __name__ == "__main__":
    main()