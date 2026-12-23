
from fastapi import APIRouter, HTTPException, Query

from app.services.analytics_service import load_analytics_file


router = APIRouter(
    prefix="/inventory",
    tags=["Inventory Optimization"]
)


def load_inventory_data(filename: str, limit: int = 100):
    result = load_analytics_file(
        f"inventory/{filename}",
        limit=limit
    )

    if not result["available"]:
        raise HTTPException(
            status_code=404,
            detail=result["message"]
        )

    return result["records"]


@router.get("/department-summary")
def get_inventory_department_summary():
    records = load_inventory_data(
        "inventory_department_summary.csv",
        limit=100
    )

    return {
        "module": "Inventory Department Summary",
        "total_categories": len(records),
        "data": records
    }


@router.get("/store-summary")
def get_inventory_store_summary():
    records = load_inventory_data(
        "inventory_store_summary.csv",
        limit=100
    )

    return {
        "module": "Inventory Store Summary",
        "total_stores": len(records),
        "data": records
    }


@router.get("/validation")
def get_inventory_validation():
    records = load_inventory_data(
        "inventory_validation_results.csv",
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
        "module": "Inventory Data Validation",
        "total_checks": len(records),
        "passed": passed,
        "failed": failed,
        "data": records
    }
