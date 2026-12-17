"""
End-to-End Process Route
"""

import logging
from fastapi import APIRouter, HTTPException
from backend.api.schemas import ProcessRequest, ProcessResponse
from backend.api.service import PromptShieldService

logger = logging.getLogger("promptshield.api")
router = APIRouter(tags=["End-to-End Orchestration"])


@router.post("/process", response_model=ProcessResponse)
def process_prompt(request: ProcessRequest):
    """
    Execute complete end-to-end prompt protection and response restoration (Phases 1-5).
    Pipeline: Sanitize -> LLM Generation -> Controlled Restoration.
    """
    try:
        service = PromptShieldService()
        return service.process_end_to_end(
            prompt=request.prompt,
            session_id=request.session_id,
            security_level_str=request.security_level or "BALANCED",
            system_prompt=request.system_prompt,
            llm_provider_name=request.llm_provider or "mock",
            context_hint=request.context_hint,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[/process] Processing failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while processing the prompt.",
        )
