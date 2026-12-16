"""
Response Restoration Route
"""

import logging
from fastapi import APIRouter, HTTPException
from backend.api.schemas import RestoreRequest, RestoreResponse
from backend.api.service import PromptShieldService

logger = logging.getLogger("promptshield.api")
router = APIRouter(tags=["Restoration"])


@router.post("/restore", response_model=RestoreResponse)
def restore_response(request: RestoreRequest):
    """
    Perform controlled response restoration (Phase 5).
    Substitutes authorized placeholders in an LLM response using the session mapping
    while keeping prohibited or credential tokens strictly masked.
    """
    try:
        service = PromptShieldService()
        return service.restore_response(
            llm_response=request.llm_response,
            session_id=request.session_id,
            allow_all_restoration=request.allow_all_restoration,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[/restore] Processing failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while restoring the response.",
        )
