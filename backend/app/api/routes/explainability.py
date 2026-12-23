
from fastapi import APIRouter, HTTPException, Query

from app.services.analytics_service import load_analytics_file


router = APIRouter(
    prefix="/explainability",
    tags=["Model Explainability"]
)

BASE_PATH = "explainability/"


def load_explainability_data(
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


@router.get("/feature-importance")
def get_feature_importance():
    records = load_explainability_data(
        "xgboost_shap_feature_importance.csv",
        limit=100
    )

    return {
        "module": "Global SHAP Feature Importance",
        "total_features": len(records),
        "data": records
    }


@router.get("/sample-explanations")
def get_sample_explanations(
    limit: int = Query(default=20, ge=1, le=500),
    offset: int = Query(default=0, ge=0)
):
    records = load_explainability_data(
        "xgboost_shap_sample_explanations.csv",
        limit,
        offset
    )

    return {
        "module": "Individual Prediction Explanations",
        "records_returned": len(records),
        "data": records
    }


@router.get("/local-explanations")
def get_local_explanations(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    product_store_id: str | None = None
):
    records = load_explainability_data(
        "xgboost_shap_top_local_explanations.csv",
        limit,
        offset
    )

    if product_store_id:
        records = [
            record for record in records
            if record.get("product_store_id") == product_store_id
        ]

    return {
        "module": "Top Local SHAP Explanations",
        "records_returned": len(records),
        "product_store_id": product_store_id,
        "data": records
    }
