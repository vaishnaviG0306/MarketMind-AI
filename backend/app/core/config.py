import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

REPORTS_DIR = Path(
    os.getenv(
        "REPORTS_DIR",
        str(PROJECT_ROOT / "reports" / "generated")
    )
)

API_TITLE = "MarketMind AI API"
API_DESCRIPTION = (
    "AI-powered retail analytics, customer intelligence, "
    "recommendations and inventory optimization."
)
API_VERSION = "1.0.0"
API_PREFIX = "/api/v1"
