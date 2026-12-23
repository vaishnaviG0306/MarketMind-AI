
from fastapi import APIRouter

from app.services.analytics_service import (
    get_executive_overview
)

router = APIRouter(
    prefix="/overview",
    tags=["Executive Overview"]
)


@router.get("/")
def executive_overview():
    return get_executive_overview()
