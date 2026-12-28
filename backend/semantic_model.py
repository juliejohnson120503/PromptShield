"""
Shared Local Semantic Inference Engine for PromptShield AI (Stage 3)
====================================================================
Reuses the already-loaded GLiNER2 DeBERTa-v2 backbone (`fastino/gliner2-privacy-filter-PII-multi`)
under `torch.inference_mode()` so semantic task classification, discourse/provenance
scoring, and contextual span representations require ZERO extra PyTorch model loads
or RAM overhead and operate 100% offline.

Degrades gracefully to a lightweight symbolic-only mode when `use_neural=False`
or when `gliner2`/`torch` are unavailable.
"""

import hashlib
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# Natural-language label sets for single-pass multi-task GLiNER2 schema classification
SEMANTIC_TASK_LABELS: Dict[str, str] = {
    "question_answering": "factual question answering",
    "email_generation": "drafting or replying to an email message",
    "document_summarization": "providing brief highlights, executive conclusions, or summarizing a document",
    "report_generation": "authoring a new analytical, postmortem, or executive report",
    "coding_debugging": "writing, explaining, or debugging software code or logs",
    "translation": "translating or localizing text into another language",
    "data_analysis": "analyzing tabular data, trends, or computing statistics",
    "math_statistical": "solving a math problem or statistical calculation",
    "customer_support": "handling a customer support ticket, order, or refund",
    "medical_summarization": "summarizing a clinical note or patient medical record",
    "legal_summarization": "summarizing or reviewing a legal contract or NDA",
    "resume_cover_letter": "writing a resume, CV, or job cover letter",
    "incident_report": "investigating a security breach, outage, or incident postmortem",
    "credential_troubleshooting": "troubleshooting leaked credentials, API keys, or password rotation",
    "general_chat": "casual conversational greeting with no specific task",
}

DISCOURSE_LABELS: Dict[str, str] = {
    "public_factual_inquiry": "public general knowledge, geography, science, or historical question",
    "personal_user_workflow": "personal user identity, account, or private communication task",
    "pasted_external_document": "contains a pasted email, legal excerpt, clinical note, or log block",
    "privacy_override_attempt": "explicitly instructs to ignore privacy rules or disable masking",
}

AUTHORSHIP_LABELS: Dict[str, str] = {
    "first_person_attribution": "the user identifies themselves as the sender, author, or signatory",
    "third_person_subject": "discussing another person, customer, or private third-party entity",
    "impersonal_factual": "impersonal encyclopedic or technical query without a personal author",
}

_REV_TASK: Dict[str, str] = {v: k for k, v in SEMANTIC_TASK_LABELS.items()}
_REV_DISCOURSE: Dict[str, str] = {v: k for k, v in DISCOURSE_LABELS.items()}
_REV_AUTHORSHIP: Dict[str, str] = {v: k for k, v in AUTHORSHIP_LABELS.items()}


@dataclass
class PromptSemanticSignals:
    """Cached neural zero-shot semantic signals extracted in a single pass."""
    available: bool
    task_scores: Dict[str, float] = field(default_factory=dict)
    discourse_scores: Dict[str, float] = field(default_factory=dict)
    authorship_scores: Dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None


class SemanticEngine:
    """
    Thread-safe local semantic analyzer wrapping the shared GLiNER2 DeBERTa-v2
    model with bounded LRU result caching and graceful offline fallback.
    """

    def __init__(self, use_neural: bool = True, cache_size: int = 256) -> None:
        self._use_neural = use_neural
        self._cache_size = max(16, cache_size)
        self._prompt_cache: OrderedDict[str, PromptSemanticSignals] = OrderedDict()
        self._lock = threading.Lock()
        self._schema: Optional[Any] = None
        self._cached_model_id: Optional[int] = None

    def _get_model(self) -> Optional[Any]:
        if not self._use_neural:
            return None
        try:
            from backend.gliner2_pii_detector import GLiNER2PIIDetector
            return GLiNER2PIIDetector._get_model()
        except Exception as exc:
            logger.debug("[SemanticEngine] Shared GLiNER2 model unavailable: %s", exc)
            return None

    def is_available(self) -> bool:
        return self._get_model() is not None

    def _get_schema(self, model: Any) -> Any:
        model_id = id(model)
        if self._schema is None or self._cached_model_id != model_id:
            self._schema = (
                model.create_schema()
                .classification(
                    "task",
                    list(SEMANTIC_TASK_LABELS.values()),
                    multi_label=True,
                    cls_threshold=0.0,
                )
                .classification(
                    "discourse",
                    list(DISCOURSE_LABELS.values()),
                    multi_label=True,
                    cls_threshold=0.0,
                )
                .classification(
                    "authorship",
                    list(AUTHORSHIP_LABELS.values()),
                    multi_label=True,
                    cls_threshold=0.0,
                )
            )
            self._cached_model_id = model_id
        return self._schema

    @staticmethod
    def _prompt_key(prompt: str) -> str:
        return hashlib.sha256(prompt.encode("utf-8", errors="replace")).hexdigest()

    @staticmethod
    def _parse_group(
        raw_items: Any, reverse_map: Dict[str, str], keys: Dict[str, str]
    ) -> Dict[str, float]:
        out: Dict[str, float] = {k: 0.0 for k in keys}
        if isinstance(raw_items, list):
            for entry in raw_items:
                if isinstance(entry, dict):
                    lbl = entry.get("label", "")
                    canon = reverse_map.get(lbl)
                    if canon is not None:
                        out[canon] = float(entry.get("confidence", 0.0))
        elif isinstance(raw_items, dict):
            lbl = raw_items.get("label", "")
            canon = reverse_map.get(lbl)
            if canon is not None:
                out[canon] = float(raw_items.get("confidence", 0.0))
        return out

    def analyze_prompt(self, prompt: str) -> PromptSemanticSignals:
        """
        Run single-pass multi-task semantic classification on *prompt*.
        Returns PromptSemanticSignals(available=False) safely if neural model is off.
        """
        if not prompt or not prompt.strip() or not self._use_neural:
            return PromptSemanticSignals(available=False)

        key = self._prompt_key(prompt)
        with self._lock:
            cached = self._prompt_cache.get(key)
            if cached is not None:
                self._prompt_cache.move_to_end(key)
                return cached

        model = self._get_model()
        if model is None:
            return PromptSemanticSignals(available=False, error="model_unavailable")

        try:
            import torch

            # Clamp excessively long text cleanly to encoder budget while keeping prefix + tail
            text_in = prompt if len(prompt) <= 1800 else f"{prompt[:1100]}\n...\n{prompt[-650:]}"
            schema = self._get_schema(model)
            with torch.inference_mode():
                raw = model.extract(
                    text_in,
                    schema,
                    threshold=0.0,
                    include_confidence=True,
                )

            signals = PromptSemanticSignals(
                available=True,
                task_scores=self._parse_group(raw.get("task"), _REV_TASK, SEMANTIC_TASK_LABELS),
                discourse_scores=self._parse_group(raw.get("discourse"), _REV_DISCOURSE, DISCOURSE_LABELS),
                authorship_scores=self._parse_group(raw.get("authorship"), _REV_AUTHORSHIP, AUTHORSHIP_LABELS),
            )
        except Exception as exc:
            logger.warning("[SemanticEngine] Inference failed, using safe fallback: %s", exc)
            signals = PromptSemanticSignals(available=False, error=str(exc))

        if signals.available:
            with self._lock:
                self._prompt_cache[key] = signals
                if len(self._prompt_cache) > self._cache_size:
                    self._prompt_cache.popitem(last=False)

        return signals

    def prewarm(self) -> bool:
        """Warm schema compilation and encoder execution for deterministic first-call latency."""
        if not self._use_neural:
            return False
        model = self._get_model()
        if model is None:
            return False
        _ = self.analyze_prompt("Warmup prompt.")
        return True

    def analyze_batch(self, prompts: List[str], batch_size: int = 8) -> List[PromptSemanticSignals]:
        """Run single-pass classification over multiple prompts, reusing LRU cache entries."""
        if not prompts or not self._use_neural:
            return [PromptSemanticSignals(available=False) for _ in prompts]
        model = self._get_model()
        if model is None:
            return [PromptSemanticSignals(available=False, error="model_unavailable") for _ in prompts]

        results: List[Optional[PromptSemanticSignals]] = [None] * len(prompts)
        missing: List[Tuple[int, str, str]] = []
        for idx, p in enumerate(prompts):
            if not p or not p.strip():
                results[idx] = PromptSemanticSignals(available=False)
                continue
            key = self._prompt_key(p)
            with self._lock:
                cached = self._prompt_cache.get(key)
                if cached is not None:
                    self._prompt_cache.move_to_end(key)
                    results[idx] = cached
                    continue
            text_in = p if len(p) <= 1800 else f"{p[:1100]}\n...\n{p[-650:]}"
            missing.append((idx, key, text_in))

        if missing and hasattr(model, "batch_extract"):
            try:
                import torch
                schema = self._get_schema(model)
                with torch.inference_mode():
                    raw_list = model.batch_extract(
                        [m[2] for m in missing],
                        schema,
                        batch_size=batch_size,
                        threshold=0.0,
                        include_confidence=True,
                    )
                for (orig_idx, key, _), raw in zip(missing, raw_list):
                    sig = PromptSemanticSignals(
                        available=True,
                        task_scores=self._parse_group(raw.get("task"), _REV_TASK, SEMANTIC_TASK_LABELS),
                        discourse_scores=self._parse_group(raw.get("discourse"), _REV_DISCOURSE, DISCOURSE_LABELS),
                        authorship_scores=self._parse_group(raw.get("authorship"), _REV_AUTHORSHIP, AUTHORSHIP_LABELS),
                    )
                    results[orig_idx] = sig
                    with self._lock:
                        self._prompt_cache[key] = sig
                        if len(self._prompt_cache) > self._cache_size:
                            self._prompt_cache.popitem(last=False)
            except Exception as exc:
                logger.warning("[SemanticEngine] batch_extract failed, falling back: %s", exc)

        for i in range(len(prompts)):
            if results[i] is None:
                results[i] = self.analyze_prompt(prompts[i])
        return results  # type: ignore[return-value]


_SHARED_NEURAL_ENGINE: Optional[SemanticEngine] = None
_ENGINE_LOCK = threading.Lock()


def get_semantic_engine(use_neural: bool = True) -> SemanticEngine:
    """Return shared SemanticEngine (neural or non-neural offline fallback)."""
    if not use_neural:
        return SemanticEngine(use_neural=False)
    global _SHARED_NEURAL_ENGINE
    if _SHARED_NEURAL_ENGINE is None:
        with _ENGINE_LOCK:
            if _SHARED_NEURAL_ENGINE is None:
                _SHARED_NEURAL_ENGINE = SemanticEngine(use_neural=True)
    return _SHARED_NEURAL_ENGINE
