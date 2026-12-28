"""
PromptShield AI — GLiNER2-PII Detector (Production)
===================================================
Wraps the production GLiNER2-PII model (fastino/gliner2-privacy-filter-PII-multi)
using the official gliner2 package API.

KEY DESIGN PRINCIPLES
---------------------
• Preserves ALL 42 native GLiNER2-PII labels — never drops or collapses
  them inside the detector itself.
• Provides an ADDITIONAL canonical PromptShield label via backend.config.GLINER2_ENTITY_MAPPING.
• Unknown / unmapped native labels map to EntityType.PII_OTHER (safe fallback with audit trail).
• Identifies itself as source="gliner2" with detector="gliner2_<native_label>".
• Graceful degradation: if gliner2 is not installed or the model fails to
  load, detect() returns [] safely without raising exceptions.
• Span integrity: every entity is verified with text[start:end] == text
  before being returned.
"""

import contextlib
import logging
import importlib.util
import re
from typing import Any, Dict, List, Optional

from backend.models import DetectedEntity, EntityType
from backend.normalization import normalize_entity_value
from backend import config
from backend import entity_validators as validators

logger = logging.getLogger(__name__)

CORPORATE_SUFFIX_PATTERN = re.compile(
    r"(?i)\b(?:inc\.?|corp\.?|corporation|llc|ltd\.?|limited|co\.?|technologies|solutions|group|holdings|enterprises|systems|studios|labs|foundation|university|institute)\b"
)

# Expose constants for backward compatibility
GLINER2_PII_LABELS = config.GLINER2_PII_LABELS
GLINER2_TO_CANONICAL = config.GLINER2_ENTITY_MAPPING
GLINER2_MODEL_NAME = config.GLINER2_MODEL_NAME
GLINER2_DEFAULT_THRESHOLD = config.GLINER2_DEFAULT_THRESHOLD


def _check_memory_available(min_mb: float = 650.0) -> bool:
    """Ensure sufficient free physical RAM before loading large transformer weights."""
    import platform
    if platform.system() == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                avail_mb = stat.ullAvailPhys / (1024 * 1024)
                if avail_mb < min_mb:
                    logger.warning(
                        "[GLiNER2PIIDetector] Low physical memory (%.1f MB available, need >= %.1f MB). "
                        "Skipping GLiNER2 neural model to prevent OS pagefile crash; hybrid detectors remain active.",
                        avail_mb,
                        min_mb,
                    )
                    return False
        except Exception:
            pass
    return True


def _load_gliner2_model(model_name: str = config.GLINER2_MODEL_NAME) -> Optional[Any]:
    """
    Attempt to load GLiNER2 model using the official gliner2 package.
    Returns the model instance on success, or None on failure.
    """
    if not _check_memory_available():
        return None

    try:
        import sys
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
        if hasattr(sys.stderr, "reconfigure"):
            try:
                sys.stderr.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

        from gliner2 import GLiNER2
        logger.info("[GLiNER2PIIDetector] Loading production GLiNER2 model: %s ...", model_name)
        model = GLiNER2.from_pretrained(model_name)
        logger.info("[GLiNER2PIIDetector] Model %s loaded successfully.", model_name)
        return model

    except ImportError:
        logger.warning(
            "[GLiNER2PIIDetector] 'gliner2' package not installed. "
            "Install with: pip install \"gliner2[local]\""
        )
        return None
    except Exception as exc:
        logger.warning(
            "[GLiNER2PIIDetector] Failed to load model '%s': %s",
            model_name, exc,
        )
        return None


class GLiNER2PIIDetector:
    """
    GLiNER2-PII Open-Vocabulary PII Detector.

    Uses fastino/gliner2-privacy-filter-PII-multi with the complete 42-label taxonomy.
    Preserves native GLiNER2 labels; maps them cleanly into PromptShield's
    canonical EntityType schema.

    The detector identifies itself as source="gliner2".
    """

    _model: Optional[Any] = None
    _initialised: bool = False

    def __init__(
        self,
        labels: Optional[List[str]] = None,
        threshold: float = config.GLINER2_DEFAULT_THRESHOLD,
        model_name: str = config.GLINER2_MODEL_NAME,
    ):
        self.labels = labels or list(config.GLINER2_PII_LABELS)
        self.threshold = threshold
        self.model_name = model_name

    @classmethod
    def _get_model(cls, model_name: str = config.GLINER2_MODEL_NAME) -> Optional[Any]:
        if not cls._initialised:
            cls._model = _load_gliner2_model(model_name)
            cls._initialised = True
        return cls._model

    @classmethod
    def is_installed(cls) -> bool:
        """Return True if the gliner2 package is installed."""
        try:
            return importlib.util.find_spec("gliner2") is not None
        except Exception:
            return False

    def is_available(self) -> bool:
        """Return True if the GLiNER2 model is loaded and ready."""
        return self._get_model(self.model_name) is not None

    @staticmethod
    def _inference_context():
        try:
            import torch
            return torch.inference_mode()
        except Exception:
            return contextlib.nullcontext()

    def _extract_dict_to_raw(self, extraction: Any) -> List[Dict[str, Any]]:
        raw_entities: List[Dict[str, Any]] = []
        entity_dict = extraction.get("entities", extraction) if isinstance(extraction, dict) else {}
        for lbl, items in entity_dict.items():
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        raw_entities.append({
                            "label": lbl,
                            "text": item.get("text", ""),
                            "start": item.get("start", -1),
                            "end": item.get("end", -1),
                            "score": item.get("confidence", self.threshold),
                        })
        return raw_entities

    def detect(self, prompt: str) -> List[DetectedEntity]:
        """
        Extract PII entities from *prompt* using GLiNER2-PII under torch.inference_mode().

        For every detection:
          - native GLiNER2 label is preserved in entity.metadata["gliner2_label"]
          - canonical PromptShield label is stored in entity.entity_type
          - entities with unknown native labels map to EntityType.PII_OTHER
          - source is "gliner2"
          - span integrity is verified: prompt[start:end] == entity.text

        Returns [] gracefully if model is unavailable or prompt is empty.
        """
        if not prompt or not prompt.strip():
            return []

        model = self._get_model(self.model_name)
        if model is None:
            return []

        raw_entities: List[Dict[str, Any]] = []
        if hasattr(model, "extract_entities"):
            try:
                with self._inference_context():
                    extraction = model.extract_entities(
                        prompt,
                        self.labels,
                        threshold=self.threshold,
                        include_confidence=True,
                        include_spans=True,
                    )
                raw_entities = self._extract_dict_to_raw(extraction)
            except Exception as exc:
                logger.warning("[GLiNER2PIIDetector] extract_entities failed: %s", exc)
                return []
        elif hasattr(model, "predict_entities"):
            try:
                with self._inference_context():
                    raw_entities = model.predict_entities(
                        prompt,
                        self.labels,
                        flat_ner=True,
                        threshold=self.threshold,
                    )
            except Exception as exc:
                logger.warning("[GLiNER2PIIDetector] predict_entities failed: %s", exc)
                return []

        return self._postprocess_raw_entities(raw_entities, prompt)

    def detect_batch(self, prompts: List[str], batch_size: int = 8) -> List[List[DetectedEntity]]:
        """Batch-extract PII entities across multiple prompts cleanly."""
        if not prompts:
            return []
        model = self._get_model(self.model_name)
        if model is None:
            return [[] for _ in prompts]
        if hasattr(model, "batch_extract_entities"):
            non_empty_indices = [i for i, p in enumerate(prompts) if p and p.strip()]
            results: List[List[DetectedEntity]] = [[] for _ in prompts]
            if not non_empty_indices:
                return results
            try:
                sub_prompts = [prompts[i] for i in non_empty_indices]
                with self._inference_context():
                    extractions = model.batch_extract_entities(
                        sub_prompts,
                        self.labels,
                        batch_size=batch_size,
                        threshold=self.threshold,
                        include_confidence=True,
                        include_spans=True,
                    )
                for orig_idx, ext in zip(non_empty_indices, extractions):
                    raw_entities = self._extract_dict_to_raw(ext)
                    results[orig_idx] = self._postprocess_raw_entities(raw_entities, prompts[orig_idx])
                return results
            except Exception as exc:
                logger.warning("[GLiNER2PIIDetector] batch_extract_entities failed, falling back: %s", exc)
        return [self.detect(p) for p in prompts]

    def _postprocess_raw_entities(self, raw_entities: List[Dict[str, Any]], prompt: str) -> List[DetectedEntity]:
        entities: List[DetectedEntity] = []

        for ent in raw_entities:
            gliner2_label = ent.get("label", "").lower().strip()
            text          = ent.get("text", "")
            start         = ent.get("start", -1)
            end           = ent.get("end", -1)
            raw_score     = float(ent.get("score", self.threshold))

            # --- Span integrity check ---
            if start < 0 or end <= start or end > len(prompt):
                logger.debug(
                    "[GLiNER2PIIDetector] Invalid span [%d:%d] (label=%s) — skipping.",
                    start, end, gliner2_label,
                )
                continue

            actual = prompt[start:end]
            if actual != text:
                logger.debug(
                    "[GLiNER2PIIDetector] Span mismatch at [%d:%d] (label=%s) — skipping.",
                    start, end, gliner2_label,
                )
                continue

            # --- Excluded tokens filter (keywords falsely tagged as entities) ---
            if validators.is_excluded_token(text):
                logger.debug(
                    "[GLiNER2PIIDetector] Excluded token (len=%d, label=%s) — skipping.",
                    len(text), gliner2_label,
                )
                continue

            # --- Canonical label lookup ---
            canonical_str = config.GLINER2_ENTITY_MAPPING.get(gliner2_label)
            is_unsupported = False

            if canonical_str is not None:
                try:
                    entity_type = EntityType(canonical_str)
                except ValueError:
                    logger.warning(
                        "[GLiNER2PIIDetector] Canonical string '%s' not a valid EntityType",
                        canonical_str,
                    )
                    entity_type = EntityType.PII_OTHER
                    is_unsupported = True
            else:
                logger.warning(
                    "[GLiNER2PIIDetector] Unknown native label '%s' mapped to PII_OTHER",
                    gliner2_label,
                )
                entity_type = EntityType.PII_OTHER
                is_unsupported = True

            # If classified as EMAIL: validate and clean
            if entity_type == EntityType.EMAIL:
                is_valid, cleaned_email = validators.validate_email(text)
                if not is_valid:
                    continue
                if cleaned_email != text:
                    text = cleaned_email
                    end = start + len(text)

            # If classified as DATE: validate against non-specific, relative, or isolated terms
            if entity_type == EntityType.DATE:
                if not validators.validate_date(text, prompt, start, end):
                    continue

            # If classified as IP_ADDRESS: check syntax
            if entity_type == EntityType.IP_ADDRESS and not validators.validate_ip_address(text):
                continue

            # If classified as PERSON: validate structure, possessives, and corporate suffixes
            if entity_type == EntityType.PERSON:
                is_valid, cleaned_person = validators.validate_person(text)
                if not is_valid:
                    continue
                if validators.is_excluded_token(cleaned_person):
                    continue
                if cleaned_person != text:
                    offset_shift = prompt.find(cleaned_person, start)
                    if offset_shift != -1 and offset_shift < end:
                        start = offset_shift
                    text = cleaned_person
                    end = start + len(text)

            # Format validation for CREDIT_CARD (clean brand prefix)
            if entity_type == EntityType.CREDIT_CARD:
                is_valid, cleaned_cc = validators.validate_credit_card(text)
                if not is_valid:
                    continue
                if cleaned_cc != text:
                    offset_shift = prompt.find(cleaned_cc, start)
                    if offset_shift != -1 and offset_shift < end:
                        start = offset_shift
                    text = cleaned_cc
                    end = start + len(text)

            # Format validation for API_KEY and ACCESS_TOKEN
            if entity_type in (EntityType.API_KEY, EntityType.ACCESS_TOKEN):
                if not validators.validate_api_key(text):
                    continue

            # Format validation for PASSWORD (passwords do not contain spaces)
            if entity_type == EntityType.PASSWORD:
                if " " in text:
                    continue

            # Format validation for BANK_ACCOUNT / IBAN
            if entity_type == EntityType.BANK_ACCOUNT and not validators.validate_bank_account(text):
                continue

            # Format validation for customer/user/ticket/order IDs and usernames
            if entity_type in (EntityType.CUSTOMER_ID, EntityType.USER_ID, EntityType.TICKET_ID, EntityType.ORDER_ID):
                if not validators.validate_structured_id(text, prompt, start):
                    continue
            if entity_type == EntityType.USERNAME:
                if not validators.validate_username(text, prompt, start):
                    continue

            # Format validation for PHONE
            if entity_type == EntityType.PHONE and not validators.validate_phone(text):
                continue

            # Format validation for LOCATION
            if entity_type == EntityType.LOCATION and not validators.validate_location(text):
                continue

            entities.append(
                DetectedEntity(
                    text=text,
                    entity_type=entity_type,
                    start=start,
                    end=end,
                    normalized_value=normalize_entity_value(entity_type, text),
                    confidence=round(raw_score, 4),
                    source="gliner2",
                    detector=f"gliner2_{gliner2_label}",
                    metadata={
                        "gliner2_label":     gliner2_label,
                        "canonical_label":   entity_type.value,
                        "is_unsupported":    is_unsupported,
                        "raw_score":         raw_score,
                    },
                )
            )

        # Merge adjacent sub-name PERSON entities (e.g. first_name + last_name / middle_name)
        if len(entities) > 1:
            merged_entities: List[DetectedEntity] = []
            sorted_ents = sorted(entities, key=lambda e: (e.start, e.end))
            idx = 0
            while idx < len(sorted_ents):
                curr = sorted_ents[idx]
                if curr.entity_type == EntityType.PERSON:
                    next_idx = idx + 1
                    while next_idx < len(sorted_ents):
                        nxt = sorted_ents[next_idx]
                        if nxt.entity_type == EntityType.PERSON and nxt.start >= curr.end:
                            gap = prompt[curr.end:nxt.start]
                            if re.fullmatch(r"[\s\-']+", gap) and len(gap) <= 5:
                                combined_text = prompt[curr.start:nxt.end]
                                is_valid, _ = validators.validate_person(combined_text)
                                if is_valid:
                                    curr = DetectedEntity(
                                        text=combined_text,
                                        entity_type=EntityType.PERSON,
                                        start=curr.start,
                                        end=nxt.end,
                                        normalized_value=normalize_entity_value(EntityType.PERSON, combined_text),
                                        confidence=max(curr.confidence, nxt.confidence),
                                        source="gliner2",
                                        detector="gliner2_full_name",
                                        metadata={
                                            "gliner2_label": "full_name",
                                            "canonical_label": "PERSON",
                                            "is_unsupported": False,
                                            "raw_score": max(curr.confidence, nxt.confidence),
                                        },
                                    )
                                    next_idx += 1
                                    continue
                        break
                    merged_entities.append(curr)
                    idx = next_idx
                else:
                    merged_entities.append(curr)
                    idx += 1
            entities = merged_entities

        return entities

    def get_status(self) -> Dict[str, Any]:
        """Return a status dict for diagnostics."""
        loaded = self.is_available()
        return {
            "active":       loaded,
            "model_loaded": loaded,
            "model_name":   self.model_name,
            "labels_count": len(self.labels),
            "threshold":    self.threshold,
            "note": (
                f"GLiNER2-PII loaded ({len(self.labels)} labels)"
                if loaded
                else "GLiNER2-PII unavailable or not installed"
            ),
        }
