"""
PromptShield AI — Regex / Rule-Based Detector (Phase 1).

This module is the STRUCTURED, DETERMINISTIC detection engine.
It handles entity types that have well-defined, explicit lexical patterns:

    EMAIL, PHONE, CREDIT_CARD (with Luhn validation), API_KEY,
    ACCESS_TOKEN, PASSWORD, BANK_ACCOUNT, IP_ADDRESS,
    ORDER_ID, USER_ID, CUSTOMER_ID, DATE.

Design decisions
----------------
• Uses only Python standard-library `re` — zero ML dependencies.
• All patterns are imported from `backend/config.py`; none are
  defined here.  This keeps the detector logic clean and the patterns
  easy to audit.
• Luhn validation is kept here (not in config) because it is an
  algorithm, not a pattern.
• Confidence values come from `config.CONFIDENCE_BASELINES` so they
  can be tuned in one place.
• Does NOT decide whether a detected entity must be masked.
• Returns `DetectedEntity` objects with `source="regex"`.

Limitations
-----------
• Regex cannot understand semantics.  A 16-digit number that passes
  Luhn is a *candidate* credit card — not a proven one.
• Phone patterns may produce false positives for long numeric IDs.
• API key patterns are signature-based and will miss novel formats.
• Results feed into EntityFusionEngine for deduplication before use.
"""

import re
from typing import List

from backend.models import EntityType, DetectedEntity
from backend.normalization import normalize_entity_value
from backend import config
from backend import entity_validators as validators


# ============================================================
# Luhn (mod-10) Validator — Credit Card
# ============================================================

def is_luhn_valid(number_str: str) -> bool:
    """
    Validate a numeric string using the Luhn (mod-10) algorithm.

    Strips all non-digit characters before validation so that
    space/hyphen separated card numbers (e.g. '4111 1111 1111 1111')
    are handled correctly.

    Returns False for strings shorter than 13 or longer than 19 digits
    to exclude arbitrary numeric sequences such as order numbers.
    """
    digits = [int(d) for d in re.sub(r"\D", "", number_str)]
    if len(digits) < 13 or len(digits) > 19:
        return False

    checksum = 0
    for idx, digit in enumerate(reversed(digits)):
        if idx % 2 == 1:
            doubled = digit * 2
            checksum += (doubled - 9) if doubled > 9 else doubled
        else:
            checksum += digit
    return checksum % 10 == 0


def detect_card_brand(card_digits: str) -> str:
    """Identify the credit card issuer brand based on leading digits."""
    clean = re.sub(r"\D", "", card_digits)
    if clean.startswith("4"):
        return "Visa"
    if clean.startswith(("51", "52", "53", "54", "55")) or (
        len(clean) >= 4 and 2221 <= int(clean[:4]) <= 2720
    ):
        return "Mastercard"
    if clean.startswith(("34", "37")):
        return "American Express"
    if clean.startswith(("6011", "65")) or (
        len(clean) >= 6 and 622126 <= int(clean[:6]) <= 622925
    ):
        return "Discover"
    if clean.startswith(("300", "301", "302", "303", "304", "305", "36", "38")):
        return "Diners Club"
    return "Unknown"


# ============================================================
# RegexDetector
# ============================================================

class RegexDetector:
    """
    Structured / deterministic entity detector.

    Applies compiled regex patterns from ``backend.config`` to identify
    explicit-format sensitive entities in a prompt string.

    All results carry ``source="regex"`` so the fusion engine can
    distinguish them from Presidio / spaCy detections.
    """

    def detect(self, prompt: str) -> List[DetectedEntity]:
        """
        Run all structured regex detectors over *prompt*.

        Returns a flat list of ``DetectedEntity`` objects ordered by
        first appearance.  Overlap resolution is handled by the caller
        (EntityFusionEngine), not here.
        """
        if not prompt or not prompt.strip():
            return []

        candidates: List[DetectedEntity] = []
        candidates.extend(self._detect_emails(prompt))
        candidates.extend(self._detect_phones(prompt))
        candidates.extend(self._detect_credit_cards(prompt))
        candidates.extend(self._detect_api_keys(prompt))
        candidates.extend(self._detect_access_tokens(prompt))
        candidates.extend(self._detect_passwords(prompt))
        candidates.extend(self._detect_bank_accounts(prompt))
        candidates.extend(self._detect_ip_addresses(prompt))
        candidates.extend(self._detect_mac_addresses(prompt))
        candidates.extend(self._detect_connection_strings(prompt))
        candidates.extend(self._detect_medical_records(prompt))
        candidates.extend(self._detect_health_insurance_ids(prompt))
        candidates.extend(self._detect_government_ids(prompt))
        candidates.extend(self._detect_usernames(prompt))
        candidates.extend(self._detect_ids(prompt))
        candidates.extend(self._detect_addresses(prompt))
        candidates.extend(self._detect_dates(prompt))
        return candidates

    # ------------------------------------------------------------------
    # Private helpers — one per entity category
    # ------------------------------------------------------------------

    def _detect_emails(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for match in config.EMAIL_PATTERN.finditer(prompt):
            # Check if this email match is actually user:password@host in a URI
            prefix = prompt[max(0, match.start() - 100):match.start()]
            if re.search(r"://[^\s/@]*:[^\s/@]*$", prefix):
                continue
            raw = match.group(0)
            start = match.start()
            end = match.end()

            # Check for trailing sentence text attached to email (e.g. "email@domain.example.The")
            email_sent_match = re.match(r"^([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\.([A-Z][a-z]+.*)$", raw)
            if email_sent_match:
                raw = email_sent_match.group(1)
                end = start + len(raw)
            elif raw.endswith("."):
                raw = raw.rstrip(".")
                end = start + len(raw)

            entities.append(
                DetectedEntity(
                    text=raw,
                    entity_type=EntityType.EMAIL,
                    start=start,
                    end=end,
                    normalized_value=normalize_entity_value(EntityType.EMAIL, raw),
                    confidence=config.CONFIDENCE_BASELINES["regex_email"],
                    source="regex",
                    detector="regex_email",
                )
            )
        return entities

    def _detect_phones(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label in config.PHONE_PATTERNS:
            for match in pattern.finditer(prompt):
                raw = match.group(0)
                digits_only = re.sub(r"\D", "", raw)
                # Reject sequences too short or too long to be phone numbers
                if len(digits_only) < 7 or len(digits_only) > 15:
                    continue
                # Contextual check: if preceded or followed by explicit account number cues, skip phone detection
                prefix = prompt[max(0, match.start() - 50):match.start()]
                if re.search(r"(?i)\b(?:customer|client|user|bank|personal|savings|checking|current|holder|employee)?\s*account\s*(?:number|no\.?|id|#)?\s*(?:is|was|[:\-#=])?\s*$", prefix):
                    continue
                suffix = prompt[match.end():min(len(prompt), match.end() + 30)]
                if re.search(r"(?i)^\s*(?:is\s+my|is\s+the|is\s+a|as\s+my)?\s*account\s*(?:number|no\.?|id|#)", suffix):
                    continue

                # Mathematical / Abstract Number Exclusion for continuous 10-digit numbers:
                # E.g. "find the sum of digits of a number 9845124523" vs "call me at 9845124523"
                if label == "phone_10digit" and raw.isdigit():
                    prefix_window = prompt[max(0, match.start() - 60):match.start()]
                    has_math_cue = bool(validators.MATH_CUE_PATTERN.search(prompt)) or bool(re.search(
                        r"(?i)\b(?:number|integer|value|input|digits)\s*[:=]?\s*$",
                        prefix_window
                    ))
                    has_phone_cue = bool(re.search(
                        r"(?i)\b(?:call|phone|mobile|mob|cell|contact|reach|tel|telephone|sms|text|whatsapp|ping|fax)\b",
                        prompt
                    ))
                    if has_math_cue and not has_phone_cue:
                        continue

                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.PHONE,
                        start=match.start(),
                        end=match.end(),
                        normalized_value=normalize_entity_value(EntityType.PHONE, raw),
                        confidence=config.CONFIDENCE_BASELINES["regex_phone"],
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities


    def _detect_credit_cards(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for match in config.CREDIT_CARD_PATTERN.finditer(prompt):
            raw = match.group(0)
            digits = re.sub(r"\D", "", raw)
            if 13 <= len(digits) <= 19 and is_luhn_valid(raw):
                brand = detect_card_brand(digits)
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.CREDIT_CARD,
                        start=match.start(),
                        end=match.end(),
                        normalized_value=normalize_entity_value(EntityType.CREDIT_CARD, raw),
                        confidence=config.CONFIDENCE_BASELINES["luhn_credit_card"],
                        source="regex",
                        detector="luhn_credit_card",
                        metadata={"brand": brand, "digit_count": len(digits)},
                    )
                )
        return entities

    def _detect_api_keys(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label, conf in config.API_KEY_PATTERNS:
            for match in pattern.finditer(prompt):
                if match.groups():
                    raw = match.group(1)
                    start, end = match.start(1), match.end(1)
                else:
                    raw = match.group(0)
                    start, end = match.start(), match.end()
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.API_KEY,
                        start=start,
                        end=end,
                        normalized_value=normalize_entity_value(EntityType.API_KEY, raw),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

    def _detect_access_tokens(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label, conf in config.ACCESS_TOKEN_PATTERNS:
            for match in pattern.finditer(prompt):
                if match.groups():
                    raw = match.group(1)
                    start, end = match.start(1), match.end(1)
                else:
                    raw = match.group(0)
                    start, end = match.start(), match.end()
                cleaned = raw.rstrip(".,;:?")
                if not cleaned:
                    continue
                if len(cleaned) != len(raw):
                    end = start + len(cleaned)
                    raw = cleaned
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.ACCESS_TOKEN,
                        start=start,
                        end=end,
                        normalized_value=normalize_entity_value(EntityType.ACCESS_TOKEN, raw),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

    def _detect_passwords(self, prompt: str) -> List[DetectedEntity]:
        DESCRIPTOR_WORDS = {
            "strong", "weak", "secure", "insecure", "valid", "invalid",
            "safe", "unsafe", "compromised", "complexity", "length",
            "policy", "reset", "checker", "strength", "entropy",
            "stronger", "weaker", "better", "best", "good", "bad",
            "simple", "complex", "random", "plain", "text", "hash",
            "hashed", "encrypted",
        }
        entities = []
        for pattern, label in config.PASSWORD_PATTERNS:
            for match in pattern.finditer(prompt):
                if label == "password_comparison":
                    targets = [
                        (match.group(1), match.start(1), match.end(1)),
                        (match.group(2), match.start(2), match.end(2)),
                    ]
                elif match.groups():
                    targets = [(match.group(1), match.start(1), match.end(1))]
                else:
                    targets = [(match.group(0), match.start(), match.end())]

                for payload, start, end in targets:
                    if not payload:
                        continue
                    # Strip trailing sentence punctuation (preserve exclamation marks which are common in passwords)
                    clean_payload = payload.rstrip(".,;:?")
                    if clean_payload != payload:
                        end = start + len(clean_payload)
                        payload = clean_payload

                    if len(payload) < 3:
                        continue

                    if payload.lower() in DESCRIPTOR_WORDS:
                        continue

                    entities.append(
                        DetectedEntity(
                            text=payload,
                            entity_type=EntityType.PASSWORD,
                            start=start,
                            end=end,
                            normalized_value=normalize_entity_value(EntityType.PASSWORD, payload),
                            confidence=config.CONFIDENCE_BASELINES["regex_password"],
                            source="regex",
                            detector=f"regex_{label}",
                        )
                    )
        return entities

    def _detect_bank_accounts(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label, conf in config.BANK_ACCOUNT_PATTERNS:
            for match in pattern.finditer(prompt):
                if match.groups():
                    raw = match.group(1)
                    start, end = match.start(1), match.end(1)
                else:
                    raw = match.group(0)
                    start, end = match.start(), match.end()
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.BANK_ACCOUNT,
                        start=start,
                        end=end,
                        normalized_value=normalize_entity_value(EntityType.BANK_ACCOUNT, raw),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

    def _detect_ip_addresses(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label, conf in config.IP_ADDRESS_PATTERNS:
            for match in pattern.finditer(prompt):
                raw = match.group(0)
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.IP_ADDRESS,
                        start=match.start(),
                        end=match.end(),
                        normalized_value=normalize_entity_value(EntityType.IP_ADDRESS, raw),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

    def _detect_ids(self, prompt: str) -> List[DetectedEntity]:
        """
        Detect configurable project-specific IDs (ORDER_ID, USER_ID, CUSTOMER_ID).
        These are OFF by default in most deployments; patterns are in config.py.
        """
        TYPE_MAP = {
            "order_id": EntityType.ORDER_ID,
            "user_id": EntityType.USER_ID,
            "customer_id": EntityType.CUSTOMER_ID,
            "ticket_id": EntityType.TICKET_ID,
        }
        entities = []
        for pattern, label, conf in config.ID_PATTERNS:
            entity_type = TYPE_MAP.get(label, EntityType.USER_ID)
            for match in pattern.finditer(prompt):
                raw = match.group(1) if match.groups() else match.group(0)
                # Generic validation: require at least one digit and reject common English compound words
                if not any(c.isdigit() for c in raw):
                    continue
                if re.search(r"(?i)\b(?:support|service|center|team|help|care|portal|desk|agent|group|staff)\b", raw):
                    continue
                start = match.start(1) if match.groups() else match.start()
                end = match.end(1) if match.groups() else match.end()
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=entity_type,
                        start=start,
                        end=end,
                        normalized_value=normalize_entity_value(entity_type, raw),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

    def _detect_addresses(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label, conf in config.ADDRESS_PATTERNS:
            for match in pattern.finditer(prompt):
                raw = match.group(0).strip().rstrip(".,;:")
                start = match.start()
                end = start + len(raw)
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.ADDRESS,
                        start=start,
                        end=end,
                        normalized_value=normalize_entity_value(EntityType.ADDRESS, raw),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

    def _detect_dates(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label in config.DATE_PATTERNS:
            for match in pattern.finditer(prompt):
                raw = match.group(0)
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.DATE,
                        start=match.start(),
                        end=match.end(),
                        normalized_value=normalize_entity_value(EntityType.DATE, raw),
                        confidence=config.CONFIDENCE_BASELINES["regex_date"],
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

    def _detect_mac_addresses(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label, conf in config.MAC_ADDRESS_PATTERNS:
            for match in pattern.finditer(prompt):
                raw = match.group(0)
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.MAC_ADDRESS,
                        start=match.start(),
                        end=match.end(),
                        normalized_value=normalize_entity_value(EntityType.MAC_ADDRESS, raw),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

    def _detect_connection_strings(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label, conf in config.CONNECTION_STRING_PATTERNS:
            for match in pattern.finditer(prompt):
                raw = match.group(0)
                strip_chars = ".,:" if label == "ado_net_dsn" else ".,;:"
                raw_clean = raw.rstrip(strip_chars)
                start = match.start()
                end = start + len(raw_clean)
                entities.append(
                    DetectedEntity(
                        text=raw_clean,
                        entity_type=EntityType.CONNECTION_STRING,
                        start=start,
                        end=end,
                        normalized_value=normalize_entity_value(EntityType.CONNECTION_STRING, raw_clean),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

    def _detect_medical_records(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label, conf in config.MEDICAL_RECORD_PATTERNS:
            for match in pattern.finditer(prompt):
                if match.groups():
                    raw = match.group(1)
                    start, end = match.start(1), match.end(1)
                else:
                    raw = match.group(0)
                    start, end = match.start(), match.end()
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.MEDICAL_RECORD,
                        start=start,
                        end=end,
                        normalized_value=normalize_entity_value(EntityType.MEDICAL_RECORD, raw),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

    def _detect_health_insurance_ids(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label, conf in config.HEALTH_INSURANCE_PATTERNS:
            for match in pattern.finditer(prompt):
                if match.groups():
                    raw = match.group(1)
                    start, end = match.start(1), match.end(1)
                else:
                    raw = match.group(0)
                    start, end = match.start(), match.end()
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.HEALTH_INSURANCE_ID,
                        start=start,
                        end=end,
                        normalized_value=normalize_entity_value(EntityType.HEALTH_INSURANCE_ID, raw),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

    def _detect_government_ids(self, prompt: str) -> List[DetectedEntity]:
        TYPE_MAP = {
            "PASSPORT": EntityType.PASSPORT,
            "DRIVER_LICENSE": EntityType.DRIVER_LICENSE,
            "NATIONAL_ID": EntityType.NATIONAL_ID,
            "TAX_ID": EntityType.TAX_ID,
        }
        entities = []
        for pattern, label, conf, entity_type_str in config.GOVERNMENT_ID_PATTERNS:
            entity_type = TYPE_MAP.get(entity_type_str, EntityType.NATIONAL_ID)
            for match in pattern.finditer(prompt):
                if match.groups():
                    raw = match.group(1)
                    start, end = match.start(1), match.end(1)
                else:
                    raw = match.group(0)
                    start, end = match.start(), match.end()

                # Direct PAN card validation
                if label == "pan_direct":
                    from backend import entity_validators
                    if not entity_validators.is_valid_pan(raw):
                        continue

                # Aadhaar digit validation
                if "aadhaar" in label:
                    digits = re.sub(r"\D", "", raw)
                    if len(digits) != 12 or digits[0] in ("0", "1"):
                        continue

                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=entity_type,
                        start=start,
                        end=end,
                        normalized_value=normalize_entity_value(entity_type, raw),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities


    def _detect_usernames(self, prompt: str) -> List[DetectedEntity]:
        entities = []
        for pattern, label, conf in config.USERNAME_PATTERNS:
            for match in pattern.finditer(prompt):
                if match.groups():
                    raw = match.group(1)
                    start, end = match.start(1), match.end(1)
                else:
                    raw = match.group(0)
                    start, end = match.start(), match.end()
                entities.append(
                    DetectedEntity(
                        text=raw,
                        entity_type=EntityType.USERNAME,
                        start=start,
                        end=end,
                        normalized_value=normalize_entity_value(EntityType.USERNAME, raw),
                        confidence=conf,
                        source="regex",
                        detector=f"regex_{label}",
                    )
                )
        return entities

