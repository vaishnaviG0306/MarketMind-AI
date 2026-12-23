
import pandas as pd

from app.core.config import REPORTS_DIR


ANALYTICS_SOURCES = {
    "forecasting": "fixed_origin_model_comparison.csv",
    "customer_behavior": (
        "customer_intelligence/"
        "customer_purchase_behavior_summary.csv"
    ),
    "recommendations": (
        "recommendations/"
        "final_recommendation_model_comparison.csv"
    ),
    "inventory": (
        "inventory/inventory_department_summary.csv"
    ),
    "anomalies": (
        "anomaly_detection/anomalies_by_department.csv"
    ),
    "explainability": (
        "explainability/"
        "xgboost_shap_feature_importance.csv"
    ),
}


def load_analytics_file(
    relative_path: str,
    limit: int = 10,
    offset: int = 0
):
    file_path = REPORTS_DIR / relative_path

    if not file_path.exists():
        return {
            "available": False,
            "records": [],
            "message": "Analytics file not found."
        }

    try:
        dataframe = pd.read_csv(
            file_path,
            skiprows=range(1, offset + 1),
            nrows=limit
        )

        dataframe = dataframe.astype(object).where(
            pd.notna(dataframe), None
        )

        return {
            "available": True,
            "records": dataframe.to_dict(orient="records"),
            "message": "Analytics loaded successfully."
        }

    except Exception as exc:
        return {
            "available": False,
            "records": [],
            "message": str(exc)
        }


def get_executive_overview():
    overview = {}

    for module, relative_path in ANALYTICS_SOURCES.items():
        overview[module] = load_analytics_file(
            relative_path,
            limit=10
        )

    available_modules = sum(
        1 for item in overview.values()
        if item["available"]
    )

    return {
        "project": "MarketMind AI",
        "description": (
            "AI-powered retail analytics and "
            "inventory optimization platform."
        ),
        "available_modules": available_modules,
        "total_modules": len(ANALYTICS_SOURCES),
        "analytics": overview
    }
