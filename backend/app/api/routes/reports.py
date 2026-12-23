from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse


router = APIRouter(
    prefix="/reports",
    tags=["Business Reports"]
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]

REPORTS_DIRECTORY = (
    PROJECT_ROOT
    / "reports"
    / "generated"
    / "business_reports"
)

REPORT_FILES = {
    "executive-pdf": {
        "path": REPORTS_DIRECTORY / "MarketMind_AI_Executive_Report.pdf",
        "filename": "MarketMind_AI_Executive_Report.pdf",
        "media_type": "application/pdf",
    },
    "analytics-workbook": {
        "path": REPORTS_DIRECTORY / "MarketMind_AI_Analytics_Workbook.xlsx",
        "filename": "MarketMind_AI_Analytics_Workbook.xlsx",
        "media_type": (
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
    },
}


@router.get("/executive-pdf", summary="Download Executive Report PDF")
def download_executive_report():
    report = REPORT_FILES["executive-pdf"]
    path = report["path"]

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Executive PDF report was not found."
        )

    return FileResponse(
        path=path,
        media_type=report["media_type"],
        filename=report["filename"],
    )


@router.get(
    "/analytics-workbook",
    summary="Download Analytics Workbook Excel"
)
def download_analytics_workbook():
    report = REPORT_FILES["analytics-workbook"]
    path = report["path"]

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Analytics Excel workbook was not found."
        )

    return FileResponse(
        path=path,
        media_type=report["media_type"],
        filename=report["filename"],
    )