"""
PromptShield AI — Phase 6 Service Manager
Singleton provider for PromptShieldCore and REST endpoint orchestration.
"""

import os
import re
import time
import logging
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple
from fastapi import HTTPException

from backend.core import PromptShieldCore
from backend.models import TaskType, EntityType, RestorationPolicy, SecurityLevel
from backend.llm_provider import BaseLLMProvider, MockLLMProvider, GeminiProvider, OpenAIProvider
from backend.policy_engine import PolicyDecision, RiskLevel
from backend.semantic_masker import filter_approved_entity_ids
from backend.api.audit_logger import PrivacySafeAuditLogger
from backend.api.schemas import (
    EntitySchema,
    EntityPolicySchema,
    AnalyzeResponse,
    SanitizeResponse,
    RestoreResponse,
    ProcessResponse,
    PolicyListResponse,
    MetricsResponse,
    HealthResponse,
)

logger = logging.getLogger("promptshield.service")


def _resolve_security_level(level_str: Optional[str]) -> SecurityLevel:
    if not level_str:
        return SecurityLevel.BALANCED
    try:
        return SecurityLevel(level_str.strip().upper())
    except ValueError:
        return SecurityLevel.BALANCED


def _resolve_llm_provider(provider_name: Optional[str]) -> BaseLLMProvider:
    norm = (provider_name or "mock").strip().lower()
    if norm == "mock":
        return MockLLMProvider()
    if norm == "gemini":
        provider = GeminiProvider()
        if not provider.api_key:
            raise HTTPException(
                status_code=400,
                detail="GeminiProvider requires GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.",
            )
        return provider
    if norm == "openai":
        provider = OpenAIProvider()
        if not provider.api_key:
            raise HTTPException(
                status_code=400,
                detail="OpenAIProvider requires OPENAI_API_KEY environment variable.",
            )
        return provider
    raise HTTPException(status_code=400, detail=f"Unsupported llm_provider: {provider_name}")


def _populate_restored_aliases(
    restored_map: Dict[str, str],
    placeholder: str,
    raw_value: str,
    allow_name_slots: bool = False,
) -> None:
    """Populate bracket-agnostic placeholder aliases and optional safe persona slots."""
    clean = re.sub(r"[\{\}\<\>\[\]]|&lt;|&gt;", "", placeholder).strip()
    restored_map[placeholder] = raw_value
    restored_map[placeholder.lower()] = raw_value
    restored_map[f"{{{{{clean}}}}}"] = raw_value
    restored_map[f"{{{{{clean.lower()}}}}}"] = raw_value
    restored_map[f"<{clean}>"] = raw_value
    restored_map[f"<{clean.lower()}>"] = raw_value
    restored_map[f"[{clean}]"] = raw_value
    restored_map[f"[{clean.lower()}]"] = raw_value
    restored_map[f"&lt;{clean}&gt;"] = raw_value
    restored_map[f"&lt;{clean.lower()}&gt;"] = raw_value
    restored_map[clean] = raw_value
    restored_map[clean.lower()] = raw_value
    if allow_name_slots:
        for slot in (
            "[Your Name]", "[your name]", "[Name]", "[name]",
            "[Your Full Name]", "[your full name]", "[Full Name]",
            "[Candidate Name]", "[Applicant Name]",
        ):
            restored_map[slot] = raw_value


class PromptShieldService:
    """
    High-level facade connecting FastAPI route controllers to PromptShieldCore.
    """

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(PromptShieldService, cls).__new__(cls)
            cls._instance._shield = None
            cls._instance._audit = PrivacySafeAuditLogger()
        return cls._instance

    @property
    def shield(self) -> PromptShieldCore:
        if self._shield is None:
            logger.info("[PromptShieldService] Initialising PromptShieldCore...")
            self._shield = PromptShieldCore()
        return self._shield

    @property
    def audit(self) -> PrivacySafeAuditLogger:
        return self._audit

    def analyze_prompt(
        self,
        prompt: str,
        security_level_str: str = "BALANCED",
        context_hint: Optional[str] = None,
    ) -> AnalyzeResponse:
        t0 = time.perf_counter()
        active_level = _resolve_security_level(security_level_str)

        # 1. Detection (Phase 1 — Run once)
        entities = self.shield.detector.detect(prompt)
        # 2. Context (Phase 2 — Reuse detected entities + context_hint)
        context = self.shield.analyze_context(
            prompt, entities=entities, context_hint=context_hint
        )
        # 3. Policy (Phase 3 — Reuse context result + active SecurityLevel)
        policy = self.shield.evaluate_policy(
            prompt, context_result=context, security_level=active_level
        )
        latency = (time.perf_counter() - t0) * 1000.0

        # Record audit
        self.audit.record_request("/analyze", latency)
        self.audit.record_entities([e.entity_type.value for e in entities])

        entity_schemas = [
            EntitySchema(
                text=e.text,
                entity_type=e.entity_type.value,
                start=e.start,
                end=e.end,
                confidence=e.confidence,
                source=e.source,
                detector=e.detector,
                metadata=e.metadata or {},
            )
            for e in entities
        ]

        policy_schemas = [
            EntityPolicySchema(
                entity_id=f"{ep.entity_type.value}:{ep.normalized_value or ep.entity_text}",
                entity_text=ep.entity_text,
                entity_type=ep.entity_type.value,
                risk_score=round(ep.risk_score * 100.0, 1) if ep.risk_score <= 1.0 else round(ep.risk_score, 1),
                decision=ep.decision.value,
                disclosure_allowed=ep.disclosure_allowed,
                rationale=ep.reason,
                provenance=getattr(ep, "provenance", "TRUSTED_USER"),
                precedence_tier=getattr(ep, "precedence_tier", None) or None,
                ownership_label=getattr(context.entity_contexts[idx], "ownership_label", None) if idx < len(context.entity_contexts) else None,
                is_uncertain=getattr(context.entity_contexts[idx], "is_uncertain", False) if idx < len(context.entity_contexts) else False,
            )
            for idx, ep in enumerate(policy.entity_policies)
        ]

        raw_overall = (
            max((ep.risk_score for ep in policy.entity_policies), default=0.0)
        )
        overall_risk = raw_overall * 100.0 if raw_overall <= 1.0 else raw_overall

        return AnalyzeResponse(
            prompt_length=len(prompt),
            task_type=context.task_type.value,
            task_confidence=context.task_confidence,
            detected_entities=entity_schemas,
            entity_policies=policy_schemas,
            overall_risk_score=round(overall_risk, 1),
            analysis_latency_ms=round(latency, 2),
            security_level=active_level.value,
            is_blocked=policy.is_blocked,
            block_reason=policy.block_reason,
            has_insufficient_context=policy.has_insufficient_context,
            context_warning=policy.context_warning,
            semantic_intent=getattr(context, "semantic_intent", None),
            discourse_mode=getattr(context, "discourse_mode", None),
            has_directive_injection=getattr(context, "has_directive_injection", False),
            injection_reason=getattr(context, "injection_reason", None),
        )

    def sanitize_prompt(
        self,
        prompt: str,
        session_id: Optional[str] = None,
        security_level_str: str = "BALANCED",
        approved_entity_ids: Optional[List[str]] = None,
        masked_entity_ids: Optional[List[str]] = None,
        context_hint: Optional[str] = None,
    ) -> SanitizeResponse:
        t0 = time.perf_counter()
        active_level = _resolve_security_level(security_level_str)

        filtered_approved = filter_approved_entity_ids(
            approved_entity_ids,
            block_mandatory_credentials=True,
            block_regulated_pii=True,
        )
        approved_set = set(filtered_approved) if filtered_approved else None
        masked_set = set(masked_entity_ids) if masked_entity_ids else None

        # Evaluate policy once with active SecurityLevel and pass into sanitize
        context_eval = self.shield.analyze_context(prompt, context_hint=context_hint)
        policy_eval = self.shield.evaluate_policy(
            prompt, context_result=context_eval, security_level=active_level, context_hint=context_hint
        )
        mask_res = self.shield.sanitize(
            prompt=prompt,
            session_id=session_id,
            approved_entity_ids=approved_set,
            masked_entity_ids=masked_set,
            policy_report=policy_eval,
        )
        latency = (time.perf_counter() - t0) * 1000.0

        self.audit.record_request("/sanitize", latency)
        self.audit.record_masking(
            len(mask_res.masked_entities) + len(mask_res.review_required) + len(mask_res.blocked_entities)
        )

        pending_schemas = [
            EntityPolicySchema(
                entity_id=rec.entity_id,
                entity_text=rec.entity_text,
                entity_type=rec.entity_type.value,
                risk_score=round(rec.risk_score * 100.0, 1) if rec.risk_score <= 1.0 else round(rec.risk_score, 1),
                decision="USER_APPROVAL",
                disclosure_allowed=False,
                rationale=rec.decision_reason,
            )
            for rec in mask_res.approval_required
        ]

        return SanitizeResponse(
            session_id=mask_res.session_id,
            sanitized_prompt=mask_res.sanitized_prompt,
            masked_count=len(mask_res.masked_entities),
            retained_count=len(mask_res.retained_entities),
            user_approval_count=len(mask_res.approval_required),
            placeholders=list(mask_res.mapping.keys()),
            has_pending_approvals=len(mask_res.approval_required) > 0,
            pending_approval_entities=pending_schemas,
            latency_ms=round(latency, 2),
            security_level=active_level.value,
            review_count=len(mask_res.review_required),
            blocked_count=len(mask_res.blocked_entities),
            is_blocked=mask_res.is_blocked,
            block_reason=mask_res.block_reason,
            has_insufficient_context=policy_eval.has_insufficient_context,
            context_warning=policy_eval.context_warning,
            semantic_intent=getattr(context_eval, "semantic_intent", None),
            discourse_mode=getattr(context_eval, "discourse_mode", None),
            has_directive_injection=getattr(context_eval, "has_directive_injection", False),
            injection_reason=getattr(context_eval, "injection_reason", None),
        )

    def restore_response(
        self,
        llm_response: str,
        session_id: str,
        allow_all_restoration: bool = False,
    ) -> RestoreResponse:
        t0 = time.perf_counter()

        effective_session_id = (session_id or "").strip()
        if not effective_session_id:
            raise HTTPException(status_code=400, detail="A valid session_id is required for restoration.")

        # In production, block allow_all_restoration bypass unless explicitly opted in via env
        is_prod = os.environ.get("PROMPTSHIELD_ENV", "development").strip().lower() == "production"
        allow_cred_env = os.environ.get("PROMPTSHIELD_ALLOW_CREDENTIAL_RESTORATION", "").strip().lower()
        effective_allow_all = allow_all_restoration
        if is_prod and allow_cred_env != "true":
            effective_allow_all = False

        if effective_allow_all:
            rest_policy = RestorationPolicy(
                allow_credentials_restoration=True,
                blocked_entity_types=set(),
            )
        else:
            rest_policy = RestorationPolicy()

        res = self.shield.restore_response(
            llm_response=llm_response,
            session_id=effective_session_id,
            policy=rest_policy,
        )
        latency = (time.perf_counter() - t0) * 1000.0

        restored_phs = list(dict.fromkeys(r.placeholder for r in res.restorations if r.restored))
        blocked_raw = [r.placeholder for r in res.restorations if not r.restored] + list(res.unrestored_placeholders)
        blocked_phs = list(dict.fromkeys(blocked_raw))

        # Build bracket-agnostic restored map with asymmetric name-slot protection
        restored_map: Dict[str, str] = {}
        target_sid = effective_session_id or session_id
        session_details = (
            self.shield.mapping_store.get_mapping_details(target_sid)
            if target_sid
            else {}
        )

        def _slot_eligible(ph_key: str, et_val: Any) -> bool:
            if et_val != EntityType.PERSON and "PERSON" not in ph_key.upper():
                return False
            det = session_details.get(ph_key, {})
            if det.get("policy_decision") == "BLOCK":
                return False
            if det.get("is_trusted_provenance", True) is False:
                return False
            return det.get("is_first_party") is not False

        for r in res.restorations:
            if r.restored:
                _populate_restored_aliases(
                    restored_map,
                    r.placeholder,
                    r.original_value,
                    allow_name_slots=_slot_eligible(r.placeholder, r.entity_type),
                )

        # Enrich restored_map with authorized session mappings (excluding BLOCKed / restricted entries)
        for ph, det in session_details.items():
            if (
                ph not in blocked_phs
                and det.get("policy_decision") != "BLOCK"
                and det.get("disclosure_allowed", True)
            ):
                et = det.get("entity_type")
                if not (et in rest_policy.blocked_entity_types and not rest_policy.allow_credentials_restoration):
                    raw_val = det.get("raw_value")
                    if raw_val:
                        _populate_restored_aliases(
                            restored_map,
                            ph,
                            raw_val,
                            allow_name_slots=_slot_eligible(ph, et),
                        )

        restored_count = len(restored_phs)
        blocked_count = len(blocked_phs)

        self.audit.record_request("/restore", latency)
        self.audit.record_restoration(restored_count, blocked_count)

        leakage_detected = res.audit_trail.get("leakage_detected", False) if res.audit_trail else False

        return RestoreResponse(
            session_id=session_id,
            restored_response=res.restored_text,
            total_placeholders_found=len(res.restorations) + len(res.unrestored_placeholders),
            restored_count=restored_count,
            blocked_count=blocked_count,
            restored_placeholders=restored_phs,
            blocked_placeholders=blocked_phs,
            restored_map=restored_map,
            leakage_detected=leakage_detected,
            latency_ms=round(latency, 2),
        )

    def process_end_to_end(
        self,
        prompt: str,
        session_id: Optional[str] = None,
        security_level_str: str = "BALANCED",
        system_prompt: Optional[str] = None,
        llm_provider_name: str = "mock",
        context_hint: Optional[str] = None,
    ) -> ProcessResponse:
        t0 = time.perf_counter()
        active_level = _resolve_security_level(security_level_str)
        provider = _resolve_llm_provider(llm_provider_name)

        exchange = self.shield.execute_and_restore(
            prompt=prompt,
            session_id=session_id,
            system_prompt=system_prompt,
            security_level=active_level,
            context_hint=context_hint,
            llm_provider=provider,
        )
        latency = (time.perf_counter() - t0) * 1000.0

        restored_phs = [r.placeholder for r in exchange.restoration_result.restorations if r.restored]
        blocked_phs = [r.placeholder for r in exchange.restoration_result.restorations if not r.restored] + list(exchange.restoration_result.unrestored_placeholders)
        restored_count = len(restored_phs)
        blocked_count = len(blocked_phs)

        self.audit.record_request("/process", latency)
        self.audit.record_masking(
            len(exchange.masking_result.masked_entities)
            + len(exchange.masking_result.review_required)
            + len(exchange.masking_result.blocked_entities)
        )
        self.audit.record_restoration(restored_count, blocked_count)

        detected_count = (
            len(exchange.masking_result.masked_entities)
            + len(exchange.masking_result.retained_entities)
            + len(exchange.masking_result.approval_required)
            + len(exchange.masking_result.review_required)
            + len(exchange.masking_result.blocked_entities)
        )

        leakage_detected = (
            exchange.restoration_result.audit_trail.get("leakage_detected", False)
            if exchange.restoration_result.audit_trail
            else False
        )

        return ProcessResponse(
            session_id=exchange.session_id,
            sanitized_prompt=exchange.sanitized_prompt,
            raw_llm_response=exchange.raw_llm_response,
            restored_response=exchange.restored_response,
            detected_entities_count=detected_count,
            masked_count=len(exchange.masking_result.masked_entities),
            restored_count=restored_count,
            blocked_count=blocked_count + len(exchange.masking_result.blocked_entities),
            leakage_detected=leakage_detected,
            total_latency_ms=round(latency, 2),
            security_level=active_level.value,
            llm_provider=(llm_provider_name or "mock").strip().lower(),
            is_blocked=exchange.masking_result.is_blocked,
            block_reason=exchange.masking_result.block_reason,
        )

    def get_policies(self) -> PolicyListResponse:
        return PolicyListResponse(
            supported_security_levels=[lvl.value for lvl in SecurityLevel],
            supported_task_types=[t.value for t in TaskType],
            supported_entity_types=[e.value for e in EntityType],
            default_security_level=SecurityLevel.BALANCED.value,
        )

    def get_metrics(self) -> MetricsResponse:
        m = self.audit.get_metrics()
        return MetricsResponse(**m)

    def get_health(self) -> HealthResponse:
        detector = self.shield.detector
        spacy_ok = detector._spacy_ner.is_available() if detector._spacy_ner else False
        gliner2_ok = detector._gliner2.is_available() if detector._gliner2 else False
        presidio_ok = detector._presidio.is_available() if detector._presidio else False

        return HealthResponse(
            status="healthy",
            version="1.0.0",
            detectors={
                "regex": True,
                "presidio": presidio_ok,
                "gliner2": gliner2_ok,
                "spacy": spacy_ok,
            },
            spacy_model_loaded=spacy_ok,
            gliner2_loaded=gliner2_ok,
            presidio_loaded=presidio_ok,
        )
