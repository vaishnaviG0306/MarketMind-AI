
import pandas as pd

from fastapi import APIRouter, HTTPException, Query

from app.core.config import REPORTS_DIR
from app.services.analytics_service import load_analytics_file


router = APIRouter(
    prefix="/products",
    tags=["Product Analytics & Recommendations"]
)


def load_recommendation_data(
    filename: str,
    limit: int = 100,
    input_product: str | None = None
):
    file_path = REPORTS_DIR / "recommendations" / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Analytics file not found: {filename}"
        )

    try:
        dataframe = pd.read_csv(file_path)

        if input_product:
            if "input_product" not in dataframe.columns:
                raise HTTPException(
                    status_code=400,
                    detail="This dataset does not support product filtering."
                )

            dataframe = dataframe[
                dataframe["input_product"].str.contains(
                    input_product,
                    case=False,
                    na=False,
                    regex=False
                )
            ]

        total_records = len(dataframe)

        dataframe = dataframe.head(limit)

        dataframe = dataframe.astype(object).where(
            pd.notna(dataframe), None
        )

        return {
            "available": True,
            "total_matching_records": total_records,
            "records": dataframe.to_dict(orient="records")
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )


def load_customer_product_file(
    filename: str,
    limit: int = 20
):
    result = load_analytics_file(
        f"customer_intelligence/{filename}",
        limit=limit
    )

    if not result["available"]:
        raise HTTPException(
            status_code=404,
            detail=result["message"]
        )

    return result["records"]


@router.get("/top-selling")
def get_top_selling_products(
    limit: int = Query(default=20, ge=1, le=100)
):
    records = load_customer_product_file(
        "top_20_products.csv",
        limit
    )

    return {
        "module": "Top Selling Products",
        "records_returned": len(records),
        "data": records
    }


@router.get("/most-reordered")
def get_most_reordered_products(
    limit: int = Query(default=20, ge=1, le=100)
):
    records = load_customer_product_file(
        "top_products_by_reorder.csv",
        limit
    )

    return {
        "module": "Most Reordered Products",
        "records_returned": len(records),
        "data": records
    }


@router.get("/department-top-products")
def get_department_top_products(
    limit: int = Query(default=50, ge=1, le=500)
):
    records = load_customer_product_file(
        "department_top_products.csv",
        limit
    )

    return {
        "module": "Department-wise Top Products",
        "records_returned": len(records),
        "data": records
    }


@router.get("/recommendations/model-comparison")
def get_recommendation_model_comparison():
    result = load_analytics_file(
        "recommendations/final_recommendation_model_comparison.csv",
        limit=100
    )

    if not result["available"]:
        raise HTTPException(
            status_code=404,
            detail=result["message"]
        )

    return {
        "module": "Recommendation Model Evaluation",
        "models_compared": len(result["records"]),
        "data": result["records"]
    }


@router.get("/recommendations/hybrid")
def get_hybrid_recommendations(
    input_product: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=500)
):
    result = load_recommendation_data(
        "hybrid_product_recommendations_v2.csv",
        limit,
        input_product
    )

    return {
        "module": "Hybrid Product Recommendations",
        "filter": input_product,
        "records_returned": len(result["records"]),
        "total_matching_records": result["total_matching_records"],
        "data": result["records"]
    }


@router.get("/recommendations/association")
def get_association_recommendations(
    input_product: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=500)
):
    result = load_recommendation_data(
        "product_recommendations.csv",
        limit,
        input_product
    )

    return {
        "module": "Association-based Product Recommendations",
        "filter": input_product,
        "records_returned": len(result["records"]),
        "total_matching_records": result["total_matching_records"],
        "data": result["records"]
    }


@router.get("/recommendations/prior")
def get_prior_recommendations(
    input_product: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=500)
):
    result = load_recommendation_data(
        "prior_product_recommendations.csv",
        limit,
        input_product
    )

    return {
        "module": "Prior Product Recommendations",
        "filter": input_product,
        "records_returned": len(result["records"]),
        "total_matching_records": result["total_matching_records"],
        "data": result["records"]
    }
