"""AI Analysis API endpoint (Phase 3)."""
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException

from app.core.exceptions import (
    AnalysisError,
    LLMOutputValidationError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.core.security import AuthContext, get_auth_context
from app.schemas.analysis import AnalysisInput, AnalysisResult
from app.services.analysis_service import AnalysisService

router = APIRouter(prefix="/api/v1/analysis", tags=["analysis"])

_STATUS = {
    LLMUnavailableError: 503,
    LLMTimeoutError: 504,
    LLMOutputValidationError: 502,
    AnalysisError: 500,
}


@lru_cache
def get_analysis_service() -> AnalysisService:
    return AnalysisService()


@router.post("", response_model=AnalysisResult)
async def analyze_message(
    payload: AnalysisInput,
    _auth: AuthContext = Depends(get_auth_context),
    service: AnalysisService = Depends(get_analysis_service),
) -> AnalysisResult:
    """Analyze a text or transcribed WhatsApp message using local Qwen3 14B."""
    try:
        return await service.analyze(payload)
    except AnalysisError as exc:
        raise HTTPException(_STATUS.get(type(exc), 500), exc.code) from exc
