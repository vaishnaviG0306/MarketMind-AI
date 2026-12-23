
from fastapi import APIRouter, HTTPException, Query

from app.services.analytics_service import load_analytics_file


router = APIRouter(
    prefix="/forecasting",
    tags=["Demand Forecasting"]
)


@router.get("/")
def get_forecasting_metrics(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0)
):
    result = load_analytics_file(
        "fixed_origin_model_comparison.csv",
        limit=limit,
        offset=offset
    )

    if not result["available"]:
        raise HTTPException(
            status_code=404,
            detail=result["message"]
        )

    return {
        "module": "Demand Forecasting",
        "description": "Fixed-origin model evaluation metrics",
        "records_returned": len(result["records"]),
        "limit": limit,
        "offset": offset,
        "data": result["records"]
    }


@router.get("/segments")
def get_forecasting_segments(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0)
):
    result = load_analytics_file(
        "fixed_origin_segment_comparison.csv",
        limit=limit,
        offset=offset
    )

    if not result["available"]:
        raise HTTPException(
            status_code=404,
            detail=result["message"]
        )

    return {
        "module": "Forecasting Segment Analysis",
        "records_returned": len(result["records"]),
        "limit": limit,
        "offset": offset,
        "data": result["records"]
    }
