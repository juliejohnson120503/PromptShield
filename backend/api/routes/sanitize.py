"""
Prompt Sanitization Route
"""

import logging
from fastapi import APIRouter, HTTPException
from backend.api.schemas import SanitizeRequest, SanitizeResponse
from backend.api.service import PromptShieldService
from backend.semantic_masker import filter_approved_entity_ids

logger = logging.getLogger("promptshield.api")
router = APIRouter(tags=["Sanitization"])


@router.post("/sanitize", response_model=SanitizeResponse)
def sanitize_prompt(request: SanitizeRequest):
    """
    Perform context-aware semantic masking (Phase 4).
    Replaces sensitive tokens with type-safe placeholders, retains public/task-relevant entities,
    and stores the mapping in local session memory.
    """
    try:
        service = PromptShieldService()
        safe_approved = filter_approved_entity_ids(
            request.approved_entity_ids,
            block_mandatory_credentials=True,
            block_regulated_pii=True,
        )
        return service.sanitize_prompt(
            prompt=request.prompt,
            session_id=request.session_id,
            security_level_str=request.security_level or "BALANCED",
            approved_entity_ids=safe_approved,
            masked_entity_ids=request.masked_entity_ids,
            context_hint=request.context_hint,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[/sanitize] Processing failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while sanitizing the prompt.",
        )
