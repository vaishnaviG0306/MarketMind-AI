import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import (
    API_TITLE,
    API_DESCRIPTION,
    API_VERSION,
    API_PREFIX,
)

from app.api.routes import (
    overview,
    forecasting,
    customer_intelligence,
    product_analytics,
    inventory,
    anomaly_detection,
    explainability,
    reports,
)

app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
)

frontend_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

configured_origins = os.getenv("FRONTEND_URL", "")

frontend_origins.extend(
    origin.strip().rstrip("/")
    for origin in configured_origins.split(",")
    if origin.strip()
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=frontend_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Welcome to MarketMind AI API",
        "version": API_VERSION,
        "documentation": "/docs",
    }


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "application": "MarketMind AI API",
    }


app.include_router(overview.router, prefix=API_PREFIX)
app.include_router(forecasting.router, prefix=API_PREFIX)
app.include_router(customer_intelligence.router, prefix=API_PREFIX)
app.include_router(product_analytics.router, prefix=API_PREFIX)
app.include_router(inventory.router, prefix=API_PREFIX)
app.include_router(anomaly_detection.router, prefix=API_PREFIX)
app.include_router(explainability.router, prefix=API_PREFIX)
app.include_router(reports.router, prefix=API_PREFIX)
