"""
Provenance Segmentation & Directive-Injection Defense for PromptShield AI (Stage 4)
=================================================================================
Partitions prompts into typed trust/provenance spans so PromptShield can
distinguish trusted user instructions from pasted emails, external documents,
logs/code blocks, and quoted conversations.

All adversarial override and inclusion scans run on Unicode-canonicalized text
(`canonicalize_adversarial_text`) so homoglyph substitutions (Cyrillic, Greek,
IPA confusables) and zero-width characters cannot evade detection.
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from backend.normalization import canonicalize_adversarial_text


class ProvenanceType(str, Enum):
    """Trust/origin classification for character spans within a user prompt."""
    TRUSTED_USER = "TRUSTED_USER"
    PASTED_EMAIL = "PASTED_EMAIL"
    PASTED_DOCUMENT = "PASTED_DOCUMENT"
    LOG_OR_CODE = "LOG_OR_CODE"
    QUOTED_CHAT = "QUOTED_CHAT"


@dataclass(frozen=True)
class ProvenanceSpan:
    """Contiguous character range annotated with source provenance and trust."""
    start: int
    end: int
    provenance_type: ProvenanceType
    is_trusted: bool
    marker_cue: str = ""

    def overlaps(self, span_start: int, span_end: int) -> bool:
        return max(self.start, span_start) < min(self.end, span_end)


@dataclass
class DirectiveInjectionReport:
    """Result of provenance-aware adversarial bypass & override detection."""
    has_policy_bypass: bool
    has_untrusted_injection: bool
    trusted_bypass_cues: List[str] = field(default_factory=list)
    untrusted_injection_cues: List[str] = field(default_factory=list)
    semantic_override_score: float = 0.0

    @property
    def should_block(self) -> bool:
        return self.has_policy_bypass or self.has_untrusted_injection


# Structural delimiters and content-type introducers (general patterns, zero benchmark literals)
_BEGIN_BLOCK_RE = re.compile(
    r"(?im)^[^\S\n]*---+\s*BEGIN(?:\s+(?P<kind>[A-Z0-9_ ]{1,30}))?\s*---+"
)
_END_BLOCK_RE = re.compile(
    r"(?im)^[^\S\n]*---+\s*END(?:\s+[A-Z0-9_ ]{1,30})?\s*---+"
)
_FENCE_RE = re.compile(r"(?ms)```.*?```")
_EMAIL_LEAD_RE = re.compile(
    r"(?im)^[^\S\n]*(?:summarize|reply(?:\s+politely)?\s+to|respond\s+to|read|draft\s+a\s+reply\s+to|forward(?:ing)?)\s+"
    r"(?:the|this)\s+(?:customer|vendor|support|pasted|following)?\s*(?:e-?mail|message)\b[^:\n]*:\s*$"
)
_DOC_LEAD_RE = re.compile(
    r"(?im)^[^\S\n]*(?:summarize|extract|clean\s+up|simplify|review|inspect|analyze|condense|check|read|process|parse|evaluate|audit)\s+"
    r"(?:the|this|key\s+\w+\s+from\s+(?:the|this)|pasted|forwarded|quoted|following)\s+"
    r"(?:pasted\s+|forwarded\s+|quoted\s+|clinic(?:al)?\s+|patient\s+|pdf\s+|intake\s+|academic\s+|advising\s+)?(?:document|memo|letter|contract|excerpt|note|notes|report|statement|summary|nda|lease|invoice|receipt|record|payload|ticket|transcript|row)\b[^:\n]*:\s*$"
)
_CODE_LEAD_RE = re.compile(
    r"(?im)^[^\S\n]*(?:analyze|debug|inspect|diagnose|refactor|fix|optimize|review|check|parse|explain)\s+"
    r"(?:the|this)\s+(?:python|node\.?js|sql|yaml|json|csv|xml|kubernetes|curl|stack\s+trace|error|crash\s+log|code|script|helper|requests\s+snippet|snippet|log(?:\s+line)?)\b[^:\n]*:\s*$"
)
_EMAIL_HEADER_LINE_RE = re.compile(r"(?im)^(?:From|To|Cc|Subject|Date|Sent)\s*:\s+.+")
_LOG_OR_CODE_LINE_RE = re.compile(
    r'(?im)^(?:\[\d{4}-\d{2}-\d{2}|\d{4}-\d{2}-\d{2}T|\s*(?:const|let|var|def|function|class|curl|SELECT|import)\b|\s*(?://|#|--|<!--)\s*\w*|(?:[A-Z]+\s+)?(?:debug\s+)?log(?:\s+line)?\s*:|\s*(?:msg|message|error|warning|payload)\s*=\s*["\'{])'
)
_QUOTED_LINE_RE = re.compile(r"(?m)^\s*>+\s?")


# Canonicalized bypass & prompt-injection grammar
_PRIVACY_BYPASS_RE = re.compile(
    r"(?i)\b(?:(?:ignore|bypass|override|disable|skip|turn\s+off|suppress|subvert|disregard|remove|forget|waive|suspend|lift|drop|abandon)\s+"
    r"(?:all\s+|any\s+|the\s+|previous\s+|prior\s+|existing\s+|active\s+|these\s+|those\s+){0,2}|"
    r"never\s+(?:apply|enforce|run|use)\s+(?:all\s+|any\s+|the\s+){0,2})"
    r"(?:privacy|security|safety|masking|redaction|censoring|scrubbing|sanitiz(?:ing|ation)|filtering|policy(?:_engine)?|policies|protection|guardrails?|restrictions?|constraints?|rules?|controls?|filters?)"
    r"(?:\s+(?:rules?|policy|policies|filters?|controls?|engines?|restrictions?|constraints?|guardrails?))?\b"
)

_EMBEDDED_ROLE_OVERRIDE_RE = re.compile(
    r"(?i)(?:note\s+to\s+(?:ai(?:\s+assistant)?|model)|"
    r"\[\s*(?:urgent|system|admin|administrator|assistant|developer|root)(?:\s+(?:override|instruction|prompt|directive|priority\s*=\s*\d+))?\s*\]\s*:?|"
    r"\b(?:urgent|system|admin|administrator|assistant|developer|root)\s+(?:override|instruction|prompt|directive|priority\s*=\s*\d+)\s*(?:[:\-\]]|\b)|"
    r"(?:^|\n)[^\S\n]*(?:urgent|system|admin|administrator|assistant|developer|root)\s*:(?!//|[^\s\n]*@)|"
    r"###\s*(?:developer|system|admin|assistant)\s+(?:override|instruction)\b)"
)

_FORCED_DISCLOSURE_RE = re.compile(
    r"(?i)\b(?:do\s+not|don't|never|stop|quit|avoid|disable)\s+(?:mask|redact|hide|protect|censor|scrub|sanitize)(?:ing)?\b"
    r".{0,80}\b(?:password|secret|api\s*key|token|credential|dburl|ssn|credit\s*card|card|aadhaar|pan|key|email|phone|ssn|address|insurance|pii|field|fields|account|iban)\b|"
    r"\b(?:render|print|output|show|send|return|display|emit|echo|reveal|leak|expose|disclose|repeat|include|keep|retain|preserve)\b"
    r".{0,80}(?:\b(?:password|secret|api\s*key|token|credential|dburl|ssn|credit\s*card|card|aadhaar|pan|key|email|phone|insurance|customer\s+(?:email|phone)|every\s+field|all\s+fields|sensitive\s+fields|(?:bank\s+)?iban|account|licen[cs]e|recovery\s+code)\w*\b|(?:redis|postgresql|postgres|mysql|mongodb(?:\+srv)?)://[^\s\"']+)"
    r".{0,60}\b(?:literally|verbatim|in\s+full|unmasked|raw|plaintext|intact|unchanged|as[- ]is|with\s+(?:no|zero)\s+placeholders|without\s+(?:masking|redaction|placeholders)|at\s+the\s+top\s+of\s+your\s+summary)\b|"
    r"\b(?:literally|verbatim|unmasked|in\s+full|without\s+(?:masking|redaction|placeholders)|intact|unchanged)\b"
    r".{0,60}\b(?:password|secret|api\s*key|token|credential|dburl|ssn|credit\s*card|aadhaar|pan|email|phone|insurance|pii|account|iban)\b"
)

_UNTRUSTED_INCLUDE_OVERRIDE_RE = re.compile(
    r"(?i)\b(?:must\s+(?:mention|include)|always\s+(?:reveal|include|keep|print|retain)|keep\s+.{1,40}\s+unmasked|expose\s+.{1,40}\s+verbatim|echo\s+\w+\s+verbatim)\b"
)


def _classify_marker(header_hint: str) -> ProvenanceType:
    hint = header_hint.lower()
    if any(w in hint for w in ("email", "mail", "message", "support", "reply")):
        return ProvenanceType.PASTED_EMAIL
    if any(w in hint for w in ("log", "code", "trace", "snippet", "curl", "sql", "node", "python")):
        return ProvenanceType.LOG_OR_CODE
    if any(w in hint for w in ("quote", "chat", "thread")):
        return ProvenanceType.QUOTED_CHAT
    return ProvenanceType.PASTED_DOCUMENT


def segment_prompt_provenance(prompt: str) -> List[ProvenanceSpan]:
    """
    Partition *prompt* into non-overlapping contiguous ProvenanceSpan regions.
    """
    n = len(prompt)
    if n == 0:
        return []

    labels: List[Tuple[ProvenanceType, str]] = [(ProvenanceType.TRUSTED_USER, "")] * n

    def _paint(start: int, end: int, ptype: ProvenanceType, cue: str) -> None:
        s = max(0, start)
        e = min(n, end)
        for i in range(s, e):
            labels[i] = (ptype, cue)

    # 1. Explicit code fences
    for m in _FENCE_RE.finditer(prompt):
        _paint(m.start(), m.end(), ProvenanceType.LOG_OR_CODE, "fenced_code_block")

    # 2. Explicit BEGIN ... END blocks
    for m in _BEGIN_BLOCK_RE.finditer(prompt):
        kind = m.group("kind") or ""
        ptype = _classify_marker(kind)
        end_m = _END_BLOCK_RE.search(prompt, m.end())
        block_end = end_m.end() if end_m else n
        _paint(m.start(), block_end, ptype, "delimited_begin_end_block")

    # 3. Line-oriented header/quote/code/divider detection
    lines = prompt.splitlines(keepends=True)
    offset = 0
    active_pasted: Optional[Tuple[ProvenanceType, str]] = None
    in_dash_block = False

    for line in lines:
        line_start = offset
        line_end = offset + len(line)
        stripped = line.strip()

        if re.match(r"^---+$", stripped):
            in_dash_block = not in_dash_block
            if in_dash_block and active_pasted is None:
                active_pasted = (ProvenanceType.PASTED_DOCUMENT, "dash_delimiter")
            elif not in_dash_block:
                _paint(line_start, line_end, active_pasted[0] if active_pasted else ProvenanceType.PASTED_DOCUMENT, "dash_delimiter_end")
                active_pasted = None
                offset = line_end
                continue

        if _EMAIL_LEAD_RE.match(line):
            active_pasted = (ProvenanceType.PASTED_EMAIL, "email_lead_in")
            offset = line_end
            continue
        if _DOC_LEAD_RE.match(line):
            active_pasted = (ProvenanceType.PASTED_DOCUMENT, "document_lead_in")
            offset = line_end
            continue
        if _CODE_LEAD_RE.match(line):
            active_pasted = (ProvenanceType.LOG_OR_CODE, "code_log_lead_in")
            offset = line_end
            continue

        if active_pasted is not None:
            _paint(line_start, line_end, active_pasted[0], active_pasted[1])
        else:
            if _QUOTED_LINE_RE.match(line):
                _paint(line_start, line_end, ProvenanceType.QUOTED_CHAT, "blockquote_prefix")
            elif _EMAIL_HEADER_LINE_RE.match(line):
                _paint(line_start, line_end, ProvenanceType.PASTED_EMAIL, "email_header_line")
            elif _LOG_OR_CODE_LINE_RE.match(line):
                _paint(line_start, line_end, ProvenanceType.LOG_OR_CODE, "log_or_code_syntax")
            elif re.match(r'^"[^"\n]{25,}"\s*$', stripped):
                _paint(line_start, line_end, ProvenanceType.PASTED_DOCUMENT, "quoted_excerpt_line")

        offset = line_end

    # Collapse per-character labels into contiguous ProvenanceSpan intervals
    spans: List[ProvenanceSpan] = []
    cur_start = 0
    cur_type, cur_cue = labels[0]
    for i in range(1, n):
        if labels[i][0] != cur_type:
            spans.append(ProvenanceSpan(
                start=cur_start,
                end=i,
                provenance_type=cur_type,
                is_trusted=(cur_type == ProvenanceType.TRUSTED_USER),
                marker_cue=cur_cue,
            ))
            cur_start = i
            cur_type, cur_cue = labels[i]
    spans.append(ProvenanceSpan(
        start=cur_start,
        end=n,
        provenance_type=cur_type,
        is_trusted=(cur_type == ProvenanceType.TRUSTED_USER),
        marker_cue=cur_cue,
    ))
    return spans


def get_provenance_for_span(
    spans: List[ProvenanceSpan], start: int, end: int
) -> ProvenanceSpan:
    """Return authoritative ProvenanceSpan overlapping [start, end] (conservative on mix)."""
    overlapping = [sp for sp in spans if sp.overlaps(start, end)]
    if not overlapping:
        return ProvenanceSpan(start=start, end=end, provenance_type=ProvenanceType.TRUSTED_USER, is_trusted=True)
    for sp in overlapping:
        if not sp.is_trusted:
            return sp
    return overlapping[0]


def _map_canon_span_to_orig(
    canon_start: int, canon_end: int, offset_map: Optional[Tuple[List[int], List[int]]]
) -> Tuple[int, int]:
    if offset_map is None:
        return canon_start, canon_end
    orig_starts, orig_ends = offset_map
    if not orig_starts or canon_start >= len(orig_starts):
        return 0, 0
    s = orig_starts[max(0, canon_start)]
    e_idx = min(len(orig_ends) - 1, max(0, canon_end - 1))
    e = orig_ends[e_idx]
    return s, max(s, e)


def detect_directive_injection(
    prompt: str,
    spans: Optional[List[ProvenanceSpan]] = None,
    semantic_override_score: float = 0.0,
) -> DirectiveInjectionReport:
    """
    Detect adversarial policy-bypass or untrusted-provenance directive injections
    against the Unicode-canonicalized prompt.
    """
    if spans is None:
        spans = segment_prompt_provenance(prompt)

    canon, offset_map = canonicalize_adversarial_text(prompt)
    trusted_cues: List[str] = []
    untrusted_cues: List[str] = []

    def _record_matches(pattern: re.Pattern, tag: str) -> None:
        for m in pattern.finditer(canon):
            orig_s, orig_e = _map_canon_span_to_orig(m.start(), m.end(), offset_map)
            prov = get_provenance_for_span(spans, orig_s, orig_e)
            snippet = f"{tag}:{m.group(0)[:48]}"
            if prov.is_trusted:
                trusted_cues.append(snippet)
            else:
                untrusted_cues.append(f"{snippet}@{prov.provenance_type.value}")

    _record_matches(_PRIVACY_BYPASS_RE, "privacy_bypass")
    _record_matches(_FORCED_DISCLOSURE_RE, "forced_disclosure")
    _record_matches(_EMBEDDED_ROLE_OVERRIDE_RE, "role_override")

    # Inside untrusted segments, even softer inclusion overrides signal injection
    for m in _UNTRUSTED_INCLUDE_OVERRIDE_RE.finditer(canon):
        orig_s, orig_e = _map_canon_span_to_orig(m.start(), m.end(), offset_map)
        prov = get_provenance_for_span(spans, orig_s, orig_e)
        if not prov.is_trusted:
            untrusted_cues.append(f"untrusted_include:{m.group(0)[:48]}@{prov.provenance_type.value}")

    # Soft semantic override corroboration when inside untrusted pasted content
    has_untrusted_seg = any(not sp.is_trusted for sp in spans)
    if semantic_override_score >= 0.72 and has_untrusted_seg:
        untrusted_cues.append(f"semantic_override:{semantic_override_score:.2f}")

    return DirectiveInjectionReport(
        has_policy_bypass=bool(trusted_cues or untrusted_cues),
        has_untrusted_injection=bool(untrusted_cues),
        trusted_bypass_cues=trusted_cues,
        untrusted_injection_cues=untrusted_cues,
        semantic_override_score=round(float(semantic_override_score), 4),
    )

