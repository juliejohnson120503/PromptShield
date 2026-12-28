"""
PromptShield AI — Phase 6 REST API Data Schemas (Pydantic models)
Provides robust input validation, serialization, and OpenAPI schema generation.
"""

import re
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, field_validator

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_ALLOWED_SECURITY_LEVELS = {"STRICT", "BALANCED", "PERMISSIVE"}
_ALLOWED_LLM_PROVIDERS = {"mock", "gemini", "openai"}


def _validate_session_id(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    if not _SESSION_ID_RE.fullmatch(v):
        raise ValueError("session_id must be 1-128 characters matching [A-Za-z0-9_.:-]")
    return v


def _validate_security_level(v: Optional[str]) -> Optional[str]:
    if v is None:
        return "BALANCED"
    norm = v.strip().upper()
    if norm not in _ALLOWED_SECURITY_LEVELS:
        raise ValueError(f"security_level must be one of {sorted(_ALLOWED_SECURITY_LEVELS)}")
    return norm


def _validate_entity_id_list(v: Optional[List[str]]) -> Optional[List[str]]:
    if v is None:
        return None
    for item in v:
        if len(item) > 512:
            raise ValueError("Entity ID entry exceeds maximum length of 512 characters")
    return v


class EntitySchema(BaseModel):
    text: str = Field(..., description="The detected entity text as it appeared in the prompt")
    entity_type: str = Field(..., description="The canonical EntityType string")
    start: int = Field(..., description="0-indexed start character offset")
    end: int = Field(..., description="0-indexed end character offset (exclusive)")
    confidence: float = Field(..., description="Detector confidence score (0.0 - 1.0)")
    source: str = Field(..., description="Primary detector subsystem (regex, presidio, gliner2, spacy, heuristic_ner)")
    detector: str = Field(..., description="Specific detector rule or component label")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional contextual detector metadata")


class EntityPolicySchema(BaseModel):
    entity_id: Optional[str] = Field(None, description="Deterministic entity ID for approval (<TYPE>:<normalized_value>)")
    entity_text: str = Field(..., description="The entity text evaluated")
    entity_type: str = Field(..., description="The entity type")
    risk_score: float = Field(..., description="Privacy risk score from 0 to 100")
    decision: str = Field(..., description="Policy decision (MASK, RETAIN, USER_APPROVAL, REVIEW, BLOCK)")
    disclosure_allowed: bool = Field(..., description="Whether restoration in LLM output is permitted")
    rationale: str = Field(..., description="Human-readable explanation of the policy decision")
    provenance: str = Field("TRUSTED_USER", description="Source provenance span (TRUSTED_USER, PASTED_EMAIL, PASTED_DOCUMENT, LOG_OR_CODE, QUOTED_CHAT)")
    precedence_tier: Optional[str] = Field(None, description="Formal 8-tier policy precedence tier that resolved the decision")
    ownership_label: Optional[str] = Field(None, description="Contextual ownership classification (FIRST_PARTY, THIRD_PARTY, PUBLIC, CREDENTIAL, UNKNOWN)")
    is_uncertain: bool = Field(False, description="True when semantic entropy/margin triggered conservative abstention")


# ── /analyze ─────────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=100_000, description="Raw user prompt to analyze")
    security_level: Optional[str] = Field("BALANCED", max_length=32, description="Security level: STRICT, BALANCED, PERMISSIVE")
    context_hint: Optional[str] = Field(None, max_length=2000, description="Optional caller-supplied context hint")

    @field_validator("security_level")
    @classmethod
    def check_security_level(cls, v: Optional[str]) -> Optional[str]:
        return _validate_security_level(v)


class AnalyzeResponse(BaseModel):
    prompt_length: int
    task_type: str
    task_confidence: float
    detected_entities: List[EntitySchema]
    entity_policies: List[EntityPolicySchema]
    overall_risk_score: float
    analysis_latency_ms: float
    security_level: str = Field("BALANCED", description="Active security profile applied")
    is_blocked: bool = Field(False, description="True if one or more entities triggered PolicyDecision.BLOCK")
    block_reason: Optional[str] = Field(None, description="Explanation when prompt is blocked by policy")
    has_insufficient_context: bool = Field(False, description="True if prompt lacks operational task context")
    context_warning: Optional[str] = Field(None, description="Actionable guidance when context is missing")
    semantic_intent: Optional[str] = Field(None, description="Fine-grained Stage 3 semantic intent or AMBIGUOUS")
    discourse_mode: Optional[str] = Field(None, description="Primary semantic discourse classification")
    has_directive_injection: bool = Field(False, description="True if adversarial override/bypass injection was detected")
    injection_reason: Optional[str] = Field(None, description="Summary of detected directive-injection cues")


# ── /sanitize ────────────────────────────────────────────────────────────────

class SanitizeRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=100_000, description="Raw user prompt to sanitize")
    session_id: Optional[str] = Field(None, min_length=1, max_length=128, description="Session ID for local mapping memory. Generated if omitted.")
    security_level: Optional[str] = Field("BALANCED", max_length=32, description="Security level: STRICT, BALANCED, PERMISSIVE")
    approved_entity_ids: Optional[List[str]] = Field(None, max_length=500, description="Set of entity IDs approved by user ('<TYPE>:<value>')")
    masked_entity_ids: Optional[List[str]] = Field(None, max_length=500, description="Set of entity IDs explicitly masked by user ('<TYPE>:<value>')")
    context_hint: Optional[str] = Field(None, max_length=2000, description="Optional caller-supplied context hint")

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, v: Optional[str]) -> Optional[str]:
        return _validate_session_id(v)

    @field_validator("security_level")
    @classmethod
    def check_security_level(cls, v: Optional[str]) -> Optional[str]:
        return _validate_security_level(v)

    @field_validator("approved_entity_ids", "masked_entity_ids")
    @classmethod
    def check_entity_ids(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        return _validate_entity_id_list(v)


class SanitizeResponse(BaseModel):
    session_id: str
    sanitized_prompt: str
    masked_count: int
    retained_count: int
    user_approval_count: int
    placeholders: List[str]
    has_pending_approvals: bool
    pending_approval_entities: List[EntityPolicySchema]
    latency_ms: float
    security_level: str = Field("BALANCED", description="Active security profile applied")
    review_count: int = Field(0, description="Number of entities flagged for REVIEW (masked by default)")
    blocked_count: int = Field(0, description="Number of entities triggering PolicyDecision.BLOCK")
    is_blocked: bool = Field(False, description="True if prompt triggered PolicyDecision.BLOCK")
    block_reason: Optional[str] = Field(None, description="Explanation when prompt is blocked by policy")
    has_insufficient_context: bool = Field(False, description="True if prompt lacks operational task context")
    context_warning: Optional[str] = Field(None, description="Actionable guidance when context is missing")
    semantic_intent: Optional[str] = Field(None, description="Fine-grained Stage 3 semantic intent or AMBIGUOUS")
    discourse_mode: Optional[str] = Field(None, description="Primary semantic discourse classification")
    has_directive_injection: bool = Field(False, description="True if adversarial override/bypass injection was detected")
    injection_reason: Optional[str] = Field(None, description="Summary of detected directive-injection cues")


# ── /restore ─────────────────────────────────────────────────────────────────

class RestoreRequest(BaseModel):
    llm_response: str = Field(..., max_length=200_000, description="Response returned by the LLM containing placeholders")
    session_id: str = Field(..., min_length=1, max_length=128, description="Session ID matching the sanitized prompt's mapping store")
    allow_all_restoration: bool = Field(False, description="If True, bypasses disclosure_allowed policy checks")

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, v: str) -> str:
        res = _validate_session_id(v)
        assert res is not None
        return res


class RestoreResponse(BaseModel):
    session_id: str
    restored_response: str
    total_placeholders_found: int
    restored_count: int
    blocked_count: int
    restored_placeholders: List[str]
    blocked_placeholders: List[str]
    restored_map: Dict[str, str] = Field(default_factory=dict)
    leakage_detected: bool
    latency_ms: float


# ── /process ─────────────────────────────────────────────────────────────────

class ProcessRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=100_000, description="Raw user prompt")
    session_id: Optional[str] = Field(None, min_length=1, max_length=128, description="Optional existing session ID")
    security_level: Optional[str] = Field("BALANCED", max_length=32, description="Security level: STRICT, BALANCED, PERMISSIVE")
    system_prompt: Optional[str] = Field(None, max_length=10_000, description="Optional system instruction for LLM")
    llm_provider: Optional[str] = Field("mock", max_length=32, description="LLM provider name ('mock', 'gemini', 'openai')")
    context_hint: Optional[str] = Field(None, max_length=2000, description="Optional caller-supplied context hint")

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, v: Optional[str]) -> Optional[str]:
        return _validate_session_id(v)

    @field_validator("security_level")
    @classmethod
    def check_security_level(cls, v: Optional[str]) -> Optional[str]:
        return _validate_security_level(v)

    @field_validator("llm_provider")
    @classmethod
    def check_llm_provider(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return "mock"
        norm = v.strip().lower()
        if norm not in _ALLOWED_LLM_PROVIDERS:
            raise ValueError(f"llm_provider must be one of {sorted(_ALLOWED_LLM_PROVIDERS)}")
        return norm


class ProcessResponse(BaseModel):
    session_id: str
    sanitized_prompt: str
    raw_llm_response: str
    restored_response: str
    detected_entities_count: int
    masked_count: int
    restored_count: int
    blocked_count: int
    leakage_detected: bool
    total_latency_ms: float
    security_level: str = Field("BALANCED", description="Active security profile applied")
    llm_provider: str = Field("mock", description="LLM provider used for generation")
    is_blocked: bool = Field(False, description="True if policy blocked external LLM dispatch")
    block_reason: Optional[str] = Field(None, description="Reason when external LLM dispatch was blocked")


# ── /policies ────────────────────────────────────────────────────────────────

class PolicyListResponse(BaseModel):
    supported_security_levels: List[str]
    supported_task_types: List[str]
    supported_entity_types: List[str]
    default_security_level: str


# ── /metrics ─────────────────────────────────────────────────────────────────

class MetricsResponse(BaseModel):
    total_requests: int
    requests_by_endpoint: Dict[str, int]
    total_entities_detected: int
    entities_by_type: Dict[str, int]
    total_masks_applied: int
    total_restorations: int
    total_blocked_restorations: int
    avg_latency_ms: float


# ── /health ──────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    detectors: Dict[str, bool]
    spacy_model_loaded: bool
    gliner2_loaded: bool
    presidio_loaded: bool
