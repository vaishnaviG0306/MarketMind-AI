
from fastapi import APIRouter, HTTPException, Query

from app.services.analytics_service import load_analytics_file


router = APIRouter(
    prefix="/anomalies",
    tags=["Anomaly Detection"]
)

BASE_PATH = "anomaly_detection/"


def load_anomaly_data(
    filename: str,
    limit: int = 100,
    offset: int = 0
):
    result = load_analytics_file(
        BASE_PATH + filename,
        limit=limit,
        offset=offset
    )

    if not result["available"]:
        raise HTTPException(
            status_code=404,
            detail=result["message"]
        )

    return result["records"]


@router.get("/department-summary")
def get_anomalies_by_department():
    records = load_anomaly_data(
        "anomalies_by_department.csv"
    )

    return {
        "module": "Anomalies by Department",
        "total_departments": len(records),
        "data": records
    }


@router.get("/store-summary")
def get_anomalies_by_store():
    records = load_anomaly_data(
        "anomalies_by_store.csv"
    )

    return {
        "module": "Anomalies by Store",
        "total_stores": len(records),
        "data": records
    }


@router.get("/daily-trends")
def get_daily_anomaly_trends(
    limit: int = Query(default=30, ge=1, le=500),
    offset: int = Query(default=0, ge=0)
):
    # Load the complete daily trends report.
    all_records = load_anomaly_data(
        "daily_anomaly_trends.csv",
        limit=500,
        offset=0
    )

    # Sort records chronologically.
    all_records = sorted(
        all_records,
        key=lambda record: record["date"]
    )

    # Select the latest requested date window.
    end_index = max(0, len(all_records) - offset)
    start_index = max(0, end_index - limit)

    records = all_records[start_index:end_index]

    return {
        "module": "Daily Anomaly Trends",
        "records_returned": len(records),
        "data": records
    }


@router.get("/largest-spikes")
def get_largest_demand_spikes(
    limit: int = Query(default=20, ge=1, le=100)
):
    records = load_anomaly_data(
        "largest_demand_spikes.csv",
        limit
    )

    return {
        "module": "Largest Demand Spikes",
        "records_returned": len(records),
        "data": records
    }


@router.get("/largest-drops")
def get_largest_demand_drops(
    limit: int = Query(default=20, ge=1, le=100)
):
    records = load_anomaly_data(
        "largest_demand_drops.csv",
        limit
    )

    return {
        "module": "Largest Demand Drops",
        "records_returned": len(records),
        "data": records
    }


@router.get("/top-products")
def get_top_anomalous_products(
    limit: int = Query(default=20, ge=1, le=100)
):
    records = load_anomaly_data(
        "top_100_anomalous_products.csv",
        limit
    )

    return {
        "module": "Top Anomalous Products",
        "records_returned": len(records),
        "data": records
    }


@router.get("/validation")
def get_anomaly_validation():
    records = load_anomaly_data(
        "anomaly_validation_results.csv",
        limit=200
    )

    passed = sum(
        1 for record in records
        if str(record.get("status", "")).upper() == "PASS"
    )

    failed = sum(
        1 for record in records
        if str(record.get("status", "")).upper() == "FAIL"
    )

    return {
        "module": "Anomaly Detection Validation",
        "total_checks": len(records),
        "passed": passed,
        "failed": failed,
        "data": records
    }
