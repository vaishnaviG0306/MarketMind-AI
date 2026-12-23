
from fastapi import APIRouter, HTTPException, Query

from app.services.analytics_service import load_analytics_file


router = APIRouter(
    prefix="/customer-intelligence",
    tags=["Customer Intelligence"]
)

BASE_PATH = "customer_intelligence/"


def get_dataset(filename: str, limit: int, offset: int = 0):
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


@router.get("/segmentation/profiles")
def get_customer_segment_profiles():
    records = get_dataset(
        "customer_segment_profiles.csv",
        limit=100
    )

    return {
        "module": "Customer Segmentation",
        "total_segments": len(records),
        "data": records
    }


@router.get("/segmentation/assignments")
def get_customer_segment_assignments(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0)
):
    records = get_dataset(
        "customer_segment_assignments.csv",
        limit=limit,
        offset=offset
    )

    return {
        "module": "Customer Segment Assignments",
        "limit": limit,
        "offset": offset,
        "records_returned": len(records),
        "data": records
    }


@router.get("/purchase-behavior")
def get_customer_purchase_behavior():
    records = get_dataset(
        "customer_purchase_behavior_summary.csv",
        limit=10
    )

    return {
        "module": "Customer Intelligence",
        "analysis": "Customer Purchase Behavior",
        "total_records_returned": len(records),
        "data": records
    }


@router.get("/products/summary")
def get_product_analysis_summary():
    records = get_dataset(
        "product_analysis_summary.csv",
        limit=10
    )

    return {
        "module": "Product Performance",
        "total_records_returned": len(records),
        "data": records
    }


@router.get("/products/department-performance")
def get_department_product_performance():
    records = get_dataset(
        "department_product_performance.csv",
        limit=100
    )

    return {
        "module": "Department Product Performance",
        "total_departments": len(records),
        "data": records
    }


@router.get("/products/affinity")
def get_customer_product_affinity():
    records = get_dataset(
        "customer_product_affinity_summary.csv",
        limit=10
    )

    return {
        "module": "Customer Product Affinity",
        "total_records_returned": len(records),
        "data": records
    }


@router.get("/market-basket/rules")
def get_market_basket_rules(
    limit: int = Query(default=20, ge=1, le=500),
    offset: int = Query(default=0, ge=0)
):
    records = get_dataset(
        "market_basket_association_rules.csv",
        limit=limit,
        offset=offset
    )

    return {
        "module": "Market Basket Analysis",
        "limit": limit,
        "offset": offset,
        "rules_returned": len(records),
        "data": records
    }
