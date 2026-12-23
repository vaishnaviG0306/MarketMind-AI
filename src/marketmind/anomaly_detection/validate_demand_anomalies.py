from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    ROOT / "data" / "processed" / "anomaly_detection"
    / "demand_anomaly_analysis.csv"
)

MIN_BASELINE_STD = 1e-6

REPORT_DIR = ROOT / "reports" / "generated" / "anomaly_detection"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 65)
print("MARKETMIND AI - ANOMALY DETECTION VALIDATION")
print("=" * 65)

df = pd.read_csv(INPUT_FILE)

checks = []


def record_check(name, passed, details):
    checks.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": details
    })


print("\n1. Checking dataset structure...")

record_check(
    "Dataset is not empty",
    len(df) > 0,
    f"{len(df):,} records"
)

duplicates = int(
    df.duplicated(["item_id", "store_id", "d"]).sum()
)

record_check(
    "No duplicate product-store-day records",
    duplicates == 0,
    f"{duplicates:,} duplicates"
)

print("\n2. Checking required values...")

required_columns = [
    "item_id",
    "store_id",
    "d",
    "date",
    "units_sold",
    "anomaly_type"
]

missing = int(df[required_columns].isna().sum().sum())

record_check(
    "No missing essential values",
    missing == 0,
    f"{missing:,} missing values"
)

record_check(
    "No negative observed demand",
    (df["units_sold"] >= 0).all(),
    f"{(df['units_sold'] < 0).sum():,} negative values"
)

print("\n3. Checking baseline availability...")

insufficient = df["anomaly_type"] == "INSUFFICIENT_BASELINE"

valid_baseline = (
    df["baseline_mean"].notna()
    & df["baseline_std"].notna()
    & (df["baseline_std"] > MIN_BASELINE_STD)
)

baseline_errors = int(
    (insufficient == valid_baseline).sum()
)

record_check(
    "Baseline availability matches classification",
    baseline_errors == 0,
    f"{baseline_errors:,} mismatches"
)

unstable_anomaly_errors = int(
    (
        (df["baseline_std"] <= MIN_BASELINE_STD)
        & df["anomaly_type"].isin(["DEMAND_SPIKE", "DEMAND_DROP"])
    ).sum()
)

record_check(
    "Near-zero baseline standard deviations excluded",
    unstable_anomaly_errors == 0,
    f"{unstable_anomaly_errors:,} mismatches"
)

print("\n4. Validating anomaly score calculations...")

expected_scores = (
    df.loc[valid_baseline, "units_sold"]
    - df.loc[valid_baseline, "baseline_mean"]
) / df.loc[valid_baseline, "baseline_std"]

actual_scores = df.loc[valid_baseline, "anomaly_score"]

score_errors = int(
    (~np.isclose(
        expected_scores,
        actual_scores,
        rtol=1e-5,
        atol=1e-5,
        equal_nan=False
    )).sum()
)

record_check(
    "Anomaly score formula",
    score_errors == 0,
    f"{score_errors:,} mismatches"
)

print("\n5. Validating spike and drop classifications...")

spike_errors = int(
    (
        (df["anomaly_type"] == "DEMAND_SPIKE")
        & (df["anomaly_score"] < 3)
    ).sum()
)

drop_errors = int(
    (
        (df["anomaly_type"] == "DEMAND_DROP")
        & (df["anomaly_score"] > -3)
    ).sum()
)

record_check(
    "Demand spike threshold",
    spike_errors == 0,
    f"{spike_errors:,} mismatches"
)

record_check(
    "Demand drop threshold",
    drop_errors == 0,
    f"{drop_errors:,} mismatches"
)

print("\n6. Checking anomaly score availability...")

anomalies = df[
    df["anomaly_type"].isin(["DEMAND_SPIKE", "DEMAND_DROP"])
]

missing_scores = int(anomalies["anomaly_score"].isna().sum())

record_check(
    "Detected anomalies have valid scores",
    missing_scores == 0,
    f"{missing_scores:,} missing scores"
)

print("\n7. Checking historical baseline calculation...")

sample = (
    df.groupby(["item_id", "store_id"], sort=False)
    .head(35)
    .copy()
)

sample = sample.sort_values(
    ["item_id", "store_id", "date"]
)

expected_baseline = (
    sample.groupby(["item_id", "store_id"])["units_sold"]
    .transform(
        lambda x: x.shift(1).rolling(
            28,
            min_periods=14
        ).mean()
    )
)

comparison = np.isclose(
    sample["baseline_mean"].to_numpy(),
    expected_baseline.to_numpy(),
    rtol=1e-5,
    atol=1e-5,
    equal_nan=True
)

baseline_calculation_errors = int((~comparison).sum())

record_check(
    "Historical baseline excludes current observation",
    baseline_calculation_errors == 0,
    f"{baseline_calculation_errors:,} mismatches"
)

print("\n8. Checking classification consistency...")

allowed_types = {
    "NORMAL",
    "DEMAND_SPIKE",
    "DEMAND_DROP",
    "INSUFFICIENT_BASELINE"
}

invalid_types = int(
    (~df["anomaly_type"].isin(allowed_types)).sum()
)

record_check(
    "Only valid anomaly classifications exist",
    invalid_types == 0,
    f"{invalid_types:,} invalid classifications"
)

print("\n9. Validation results")

results = pd.DataFrame(checks)

print(results.to_string(index=False))

passed = int((results["status"] == "PASS").sum())
failed = int((results["status"] == "FAIL").sum())

print("\n" + "=" * 65)
print(f"TOTAL CHECKS: {len(results)}")
print(f"PASSED: {passed}")
print(f"FAILED: {failed}")
print("=" * 65)

output_file = REPORT_DIR / "anomaly_validation_results.csv"
results.to_csv(output_file, index=False)

print(f"\nValidation report saved: {output_file}")

if failed:
    print("\nVALIDATION FAILED. Review failed checks.")
    raise SystemExit(1)

print("\nALL ANOMALY VALIDATION CHECKS PASSED.")