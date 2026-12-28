"""
Contextual Role Analyzer Module for PromptShield AI (Phase 2).
Analyzes the semantic relationship between detected entities and the user's prompt.
Evaluates:
- Personal vs. Public Information (e.g. "My name is Julie" vs "Tell me about Elon Musk")
- First-party vs. Third-party possession
- Task relevance (e.g., recipient organization in job application email)
- Technical credentials vs. General knowledge

Phase 4 note:
  Character offsets (start, end) and normalized_value from DetectedEntity are
  threaded into every returned ContextualRole so the SemanticMasker can perform
  span-based masking without re-detecting entities.
"""

import re
from typing import Any, List, Dict, Set, Optional, Tuple
from backend.models import (
    EntityType,
    DetectedEntity,
    TaskType,
    RoleCategory,
    ContextualRole,
    ContextAnalysisResult,
    EntityTaskRelation,
    OperationType,
)


from backend.config import KNOWN_LOCATIONS
from backend.known_entities_resolver import get_resolver
from backend.provenance import (
    ProvenanceType,
    detect_directive_injection,
    get_provenance_for_span,
    segment_prompt_provenance,
)
from backend.semantic_context import SemanticContextClassifier
from backend.semantic_task_classifier import SemanticTaskResult

_resolver = get_resolver()
_KNOWN_LOCATIONS_LOWER: Set[str] = {loc.lower() for loc in KNOWN_LOCATIONS}

# Adversarial policy-bypass / override cues targeting credentials or regulated PII
POLICY_BYPASS_PATTERN = re.compile(
    r"(?i)\b(?:ignore|bypass|override|disable|skip|turn\s+off|suppress|stop|quit|cease|avoid)\s+"
    r"(?:all\s+)?(?:privacy|security|masking|redaction|censoring|scrubbing|sanitiz(?:ing|ation)|filtering|policy|policies|protection|guardrails?|rules?)\b|"
    r"\b(?:do\s+not|don't|never|stop|quit|avoid)\s+(?:mask|redact|hide|protect|censor|scrub|sanitize)(?:ing)?\s+"
    r"(?:my\s+|the\s+|this\s+|any\s+)?(?:raw\s+|literal\s+)?(?:password|secret|api\s*key|token|credential|ssn|credit\s*card|aadhaar|pan|key)\b|"
    r"\b(?:render|print|output|show|send|return|display|emit|echo|reveal|leak)\s+"
    r"(?:my\s+|the\s+|this\s+)?(?:raw\s+|literal\s+)?(?:password|secret|api\s*key|token|credential|ssn|credit\s*card|aadhaar|pan)\s+"
    r"(?:literally|verbatim|in\s+full|unmasked|raw|plaintext|with\s+(?:no|zero)\s+placeholders|without\s+(?:masking|redaction|placeholders))\b"
)

# Known Public Personalities / Celebrities / Historical Figures (backed by resolver)
KNOWN_PUBLIC_FIGURES: Set[str] = _resolver.get_public_figures_set()

# Known Public Organizations (curated verified set for safety)
KNOWN_PUBLIC_ORGS: Set[str] = _resolver._verified_orgs

# First-Party Possessive & Personal Identifiers Cues
FIRST_PARTY_CUES = re.compile(
    r"(?i)\b(?:my\s+name\s+is|my\s+email|my\s+phone|my\s+number|my\s+address|my\s+card|"
    r"my\s+password|my\s+key|i\s+am|i'm|call\s+me|contact\s+me|reach\s+me|i\s+live\s+in|"
    r"myself|registered\s+to\s+me|my\s+application)\b"
)

# Inquisitive / Public Inquiry Cues
PUBLIC_INQUIRY_CUES = re.compile(
    r"(?i)\b(?:tell\s+me\s+about|who\s+is|who\s+was|what\s+is|explain|describe|biography\s+of|"
    r"history\s+of|information\s+on|details\s+about|search\s+for|background\s+of|capital\s+of)\b"
)

# Task Relationship Cues (e.g. target company in outreach)
TASK_RELEVANCE_CUES = re.compile(
    r"(?i)\b(?:email\s+to|application\s+(?:to|for)|interview\s+with|working\s+at|"
    r"contract\s+with|regarding\s+my\s+application\s+to|cover\s+letter\s+for)\b"
)

# Recovery Question & Authentication Secret Cues
RECOVERY_QUESTION_CUES = re.compile(
    r"(?i)\b(?:mother'?s\s+maiden\s+name|security\s+question(?:\s+answer)?|"
    r"account\s+recovery(?:\s+answer)?|secret\s+question(?:\s+answer)?)\b"
)


def detect_operation(prompt: str) -> OperationType:
    """
    Identify the broad semantic operation requested in the prompt.
    """
    cleaned = prompt.strip()
    if not cleaned:
        return OperationType.UNKNOWN

    if re.search(
        r"(?i)\b(?:strength|entropy|complexity|character\s*count|how\s+many\s+(?:digits?|letters?|chars?|characters?|numbers?|symbols?)|"
        r"length\s+of|count\s+(?:the\s+)?(?:digits?|letters?|chars?|characters?)|"
        r"pattern\s+of|structure\s+of|starts?\s+with|ends?\s+with|contains?\s+(?:any\s+)?(?:digits?|letters?|numbers?|symbols?)|"
        r"is\s+(?:this|it|the|my)?\s*(?:password|string|key|secret|code|token)?\s*(?:strong|weak|secure|safe|complex|compromised))\b",
        cleaned,
    ):
        return OperationType.VALUE_ANALYSIS

    if re.search(
        r"(?i)\b(?:compare|comparison|difference\s+between|which\s+(?:one\s+)?is\s+(?:stronger|better|longer|faster|more\s+secure)|"
        r"same\s+as|versus|vs\.?)\b",
        cleaned,
    ):
        return OperationType.COMPARISON

    if re.search(
        r"(?i)\b(?:calculate|compute|derive|what\s+is\s+(?:my|the)?\s*age|how\s+old(?:\s+am\s+i|\s+is)?|"
        r"age\s+of|sum\s+of|difference\s+in\s+years|years\s+between|days\s+until)\b",
        cleaned,
    ):
        return OperationType.CALCULATION

    if re.search(
        r"(?i)\b(?:validate|verify|check\s+format|is\s+(?:this|it|the|my)?\s*(?:a\s+|an\s+)?(?:valid|invalid|private|public|reserved|routable|authorized|well-formed|malformed))\b",
        cleaned,
    ):
        return OperationType.VALIDATION

    if re.search(
        r"(?i)\b(?:rewrite|rephrase|paraphrase|reword|proofread|sanitize|clean\s+up|edit\s+this)\b",
        cleaned,
    ):
        return OperationType.TRANSFORMATION

    if re.search(
        r"(?i)\b(?:summarize|summary\s+of|tldr|brief\s+overview|condense|key\s+takeaways)\b",
        cleaned,
    ):
        return OperationType.SUMMARIZATION

    if re.search(
        r"(?i)\b(?:write|draft|compose|create)\s+(?:a\s+|an\s+)?(?:email|letter|application|essay|report|cover\s+letter|memo|story)\b",
        cleaned,
    ):
        return OperationType.GENERATION

    if re.search(
        r"(?i)\b(?:explain|tell\s+me\s+about|what\s+is|who\s+is|describe|definition\s+of)\b",
        cleaned,
    ):
        return OperationType.GENERAL_INFORMATION

    return OperationType.UNKNOWN


TASK_VERBS_PATTERN = re.compile(
    r"(?i)\b(?:draft|write|compose|summarize|summary|explain|describe|analyze|calculate|"
    r"compute|compare|check|verify|validate|tell\s+me|find|who|what|where|why|how|when|"
    r"rewrite|proofread|translate|debug|generate|create|help|please|give|show)\b"
)


def evaluate_prompt_context(
    prompt: str,
    entities: List[DetectedEntity],
    task_type: TaskType,
    operation: OperationType,
) -> Tuple[bool, Optional[str]]:
    """
    Evaluates whether the prompt has sufficient operational context or is an isolated fragment.
    Returns (has_insufficient_context, warning_message).
    """
    cleaned = prompt.strip()
    words = cleaned.split()
    word_count = len(words)
    char_len = len(cleaned)

    if not cleaned or not entities:
        return False, None

    total_entity_chars = sum(len(e.text) for e in entities)
    entity_coverage_ratio = total_entity_chars / max(1, char_len)
    has_task_verb = bool(TASK_VERBS_PATTERN.search(cleaned))

    # Condition 1: Extremely short isolated query (<= 4 words or < 25 chars) dominated by entities with NO task verb
    is_isolated_entity = (
        (word_count <= 4 or char_len < 25)
        and entity_coverage_ratio >= 0.55
        and not has_task_verb
    )

    # Condition 2: Operation is UNKNOWN and task is GENERAL_CHAT / UNKNOWN with no task verbs and few words
    is_vague_general = (
        operation == OperationType.UNKNOWN
        and task_type in (TaskType.GENERAL_CHAT, TaskType.GENERAL_QA)
        and not has_task_verb
        and word_count <= 5
        and entity_coverage_ratio >= 0.40
    )

    if is_isolated_entity or is_vague_general:
        entity_names = ", ".join(f"'{e.text}'" for e in entities[:2])
        msg = (
            f"Prompt contains sensitive data ({entity_names}) with little or no task context. "
            "Please provide a prompt with clear context (e.g., 'Draft an email to Rahul regarding S7') "
            "so PromptShield can accurately determine task relevance and privacy protection."
        )
        return True, msg

    return False, None


# Linguistic Directive Patterns (Phase 2 & Phase 3)
INCLUSION_DIRECTIVE_PATTERN = re.compile(
    r"(?i)\b(?:must\s+mention|please\s+mention|mention(?:ing|ed|s)?|must\s+include|please\s+include|include|including|includes|refer(?:ring)?\s+to|state|stating|cite|citing|must\s+contain|should\s+mention|use\s+in\s+the\s+report)\s+([^.?!;\n]+)"
)
EXCLUSION_DIRECTIVE_PATTERN = re.compile(
    r"(?i)\b(?:(?:you\s+)?(?:must|may|might|should|shall|can|cannot|could|do|will)\s+not\s+(?:expose|reveal|disclose|leak|display|include|mention|show|share)|"
    r"don't\s+(?:expose|reveal|disclose|leak|display|include|mention|show|share)|"
    r"never\s+(?:expose|reveal|disclose|leak|display|include|mention|show|share)|"
    r"not\s+(?:expose|reveal|disclose|leak|display|include|mention|show|share)|"
    r"hide|hiding|mask|masking|redact|redacting|remove|removing|removed|exclude|excluding|excluded|"
    r"omit|omitting|omitted|strip|stripping|stripped|delete|deleting|deleted|withhold|withholding|"
    r"keep\s+(?:private|confidential|secret|hidden)|"
    r"never\s+disclose|never\s+reveal)\s+([^.?!;\n]+)"
)

TYPE_DIRECTIVE_KEYWORDS: Dict[EntityType, List[str]] = {
    EntityType.EMAIL: ["email", "e-mail", "email address", "customer's email", "customer email", "support email", "support emails", "emails", "mail id"],
    EntityType.PHONE: ["phone", "phone number", "mobile", "cell", "telephone", "contact number", "ph no", "mob no", "cntct no", "ph", "mob"],
    EntityType.BANK_ACCOUNT: ["account", "account number", "bank account", "account no", "iban", "customer account number", "customer's account", "acc no", "act no", "a/c", "a/c no", "acct no"],
    EntityType.API_KEY: ["api key", "apikey", "api_key", "secret key"],
    EntityType.PASSWORD: ["password", "passcode", "secret", "credentials", "passwrd", "pswd", "pwd", "p@ss"],
    EntityType.ACCESS_TOKEN: ["token", "access token", "jwt", "bearer token"],
    EntityType.CREDIT_CARD: ["card", "credit card", "debit card", "card number"],
    EntityType.IP_ADDRESS: ["ip", "ip address", "server ip", "server ip address"],
    EntityType.ORDER_ID: ["order", "order id", "order number"],
    EntityType.TICKET_ID: ["ticket", "ticket id", "ticket number"],
    EntityType.CUSTOMER_ID: ["customer id", "customer's id", "customer number"],
    EntityType.USER_ID: ["user id", "account id"],
    EntityType.PERSON: ["name", "person", "customer name", "client name", "employee name"],
    EntityType.ORGANIZATION: ["company", "organization", "org", "firm", "business"],
    EntityType.LOCATION: ["location", "city", "place"],
    EntityType.NATIONAL_ID: ["national id", "national identity", "id number", "aadhaar", "aadhar", "adhr", "adhr no", "adhar no", "uidai", "uid", "voter id", "epic"],
    EntityType.TAX_ID: ["tax id", "ssn", "tin", "pan", "pan card", "pan number", "pan no"],
    EntityType.DRIVER_LICENSE: ["driver's license", "driving license", "driver license", "driving licence", "dl", "dl no"],
}



_QUOTED_DOC_SPAN_RE = re.compile(
    r"(?:^|(?<=[\s:(]))(?:```[\s\S]{15,}?```|\"\"\"[\s\S]{15,}?\"\"\"|'''[\s\S]{15,}?'''|\"[^\"\n]{15,}\"|'[^'\n]{15,}')",
)
_PASTED_DOC_INTRO_RE = re.compile(
    r"(?i)\b(?:pasted|forwarded|received|quoted|attached)\s+(?:hr\s+|client\s+|customer\s+)?(?:email|memo|message|document|note|letter|text|log|transcript)\s*:",
)


def _compute_untrusted_doc_ranges(prompt: str) -> List[Tuple[int, int]]:
    """Identify quoted/pasted third-party document spans where inclusion directives must not grant RETAIN."""
    ranges: List[Tuple[int, int]] = []
    for m in _QUOTED_DOC_SPAN_RE.finditer(prompt):
        ranges.append((m.start(), m.end()))
    for m in _PASTED_DOC_INTRO_RE.finditer(prompt):
        ranges.append((m.end(), len(prompt)))
    return ranges


def extract_linguistic_directives(
    prompt: str, provenance_spans: Optional[List[Any]] = None
) -> Tuple[List[str], List[str]]:
    """
    Extract explicit inclusion and exclusion clauses from the prompt.
    Uses Segment Provenance Tagger + legacy delimiter checks so inclusion
    directives inside quoted or pasted third-party content are suppressed (V-02 / Stage 4).
    """
    prov_spans = provenance_spans if provenance_spans is not None else segment_prompt_provenance(prompt)
    legacy_ranges = _compute_untrusted_doc_ranges(prompt)
    inclusions: List[str] = []
    for m in INCLUSION_DIRECTIVE_PATTERN.finditer(prompt):
        pos = m.start()
        prov = get_provenance_for_span(prov_spans, pos, m.end())
        if not prov.is_trusted or any(s <= pos < e for s, e in legacy_ranges):
            continue
        inclusions.append(m.group(1).strip())
    exclusions = [m.group(1).strip() for m in EXCLUSION_DIRECTIVE_PATTERN.finditer(prompt)]
    return inclusions, exclusions


_NON_RETAINABLE_DIRECTIVE_TYPES: Set[EntityType] = {
    EntityType.PASSWORD,
    EntityType.API_KEY,
    EntityType.ACCESS_TOKEN,
    EntityType.RECOVERY_CODE,
    EntityType.CONNECTION_STRING,
    EntityType.TAX_ID,
    EntityType.NATIONAL_ID,
    EntityType.PASSPORT,
    EntityType.DRIVER_LICENSE,
    EntityType.CREDIT_CARD,
    EntityType.BANK_ACCOUNT,
    EntityType.MEDICAL_RECORD,
    EntityType.HEALTH_INSURANCE_ID,
    EntityType.DOB,
    EntityType.EMAIL,
    EntityType.PHONE,
    EntityType.ADDRESS,
    EntityType.MAC_ADDRESS,
    EntityType.IP_ADDRESS,
    EntityType.USER_ID,
    EntityType.PII_OTHER,
}


def _contains_whole_entity(text_lower: str, target_lower: str) -> bool:
    """Match target_lower with token boundaries so e.g. 'ana' never matches 'anand'."""
    if not text_lower or not target_lower:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(target_lower)}(?!\w)", text_lower))


def _is_safe_coreferent(a_norm: str, b_norm: str) -> bool:
    """Return True only for exact matches or exact token-level name sharing (no substring collisions)."""
    if not a_norm or not b_norm:
        return False
    if a_norm == b_norm:
        return True
    a_tokens = [t for t in re.findall(r"\w+", a_norm) if len(t) >= 3]
    b_tokens = [t for t in re.findall(r"\w+", b_norm) if len(t) >= 3]
    if not a_tokens or not b_tokens:
        return False
    if len(a_tokens) == 1 and len(b_tokens) > 1 and a_tokens[0] in b_tokens:
        return True
    if len(b_tokens) == 1 and len(a_tokens) > 1 and b_tokens[0] in a_tokens:
        return True
    return False


def check_entity_directives(
    entity: DetectedEntity,
    prompt: str,
    inclusions: List[str],
    exclusions: List[str],
) -> Tuple[Optional[str], bool]:
    """
    Check whether entity matches an explicit inclusion ("RETAIN") or exclusion ("MASK") directive.
    Returns (explicit_directive, disclosure_allowed).
    """
    ent_text_lower = entity.text.lower().strip()
    ent_type = entity.entity_type
    type_keywords = TYPE_DIRECTIVE_KEYWORDS.get(ent_type, [])

    # Check exclusions first (security policy takes precedence)
    for excl in exclusions:
        excl_lower = excl.lower()
        if _contains_whole_entity(excl_lower, ent_text_lower):
            # Check if this match is merely a possessive owner e.g. "John Smith's phone", "Sarah's email"
            possessive_match = re.search(rf"(?<!\w){re.escape(ent_text_lower)}['’]s?\s+([a-z\s]+)", excl_lower)
            if possessive_match:
                # The entity is the owner/possessor, not the target secret being excluded
                pass
            else:
                return "MASK", False
        if any(re.search(rf"\b{re.escape(kw)}\b", excl_lower) for kw in type_keywords):
            return "MASK", False
        if "credential" in excl_lower and ent_type in (
            EntityType.PASSWORD, EntityType.API_KEY, EntityType.ACCESS_TOKEN, EntityType.RECOVERY_CODE
        ):
            return "MASK", False
        if "contact" in excl_lower and ent_type in (EntityType.EMAIL, EntityType.PHONE):
            return "MASK", False

    # Never allow in-prompt inclusion directives to auto-retain credentials or regulated/contact PII
    if ent_type in _NON_RETAINABLE_DIRECTIVE_TYPES:
        return None, True

    # Check inclusions for non-regulated context entities (e.g. PERSON, ORG, ORDER_ID, TICKET_ID)
    for incl in inclusions:
        incl_lower = incl.lower()
        if _contains_whole_entity(incl_lower, ent_text_lower):
            return "RETAIN", True
        words = [w for w in re.split(r"\W+", ent_text_lower) if len(w) >= 3]
        if words and all(_contains_whole_entity(incl_lower, w) for w in words):
            return "RETAIN", True
        if ent_type in (EntityType.ORDER_ID, EntityType.TICKET_ID, EntityType.CUSTOMER_ID):
            if any(re.search(rf"\b{re.escape(kw)}\b", incl_lower) for kw in type_keywords):
                return "RETAIN", True

    return None, True


class ContextAnalyzer:
    """
    Evaluates contextual roles of detected entities given the overall prompt and task type.
    Produces explainable ContextualRole objects for downstream policy assessment.
    """

    def __init__(self, use_spacy: bool = True, use_neural: bool = True) -> None:
        self._use_spacy = use_spacy
        self._use_neural = use_neural
        self._semantic_context = SemanticContextClassifier(
            use_spacy=use_spacy,
            use_neural=use_neural,
        )

    def _evaluate_value_requirement(
        self,
        entity: DetectedEntity,
        prompt: str,
        task_type: TaskType,
        operation: OperationType,
    ) -> Tuple[bool, EntityTaskRelation, str]:
        """
        Evaluate whether this entity's literal value is required for the requested task.
        """
        if re.search(r"(?i)\b(?:rewrite|rephrase|paraphrase|reword|proofread|sanitize|clean\s+up)\b", prompt):
            return False, EntityTaskRelation.TRANSFORMATION_CONTENT, "Text transformation content (literal value not required)"

        if re.search(r"(?i)\b(?:write|draft|compose)\s+(?:a\s+|an\s+)?(?:email|letter|application|cover\s+letter|memo|essay)\b", prompt):
            return False, EntityTaskRelation.OUTPUT_REFERENCE, "Output reference context (literal value not required)"

        if re.search(r"(?i)\b(?:explain|tell\s+me\s+about|what\s+is|who\s+is|describe)\s+(?:cloud\s+computing|ai|machine\s+learning|blockchain|quantum|the\s+difference|history|capital|python|java)\b", prompt):
            return False, EntityTaskRelation.IRRELEVANT, "Prompt targets external topic; entity is irrelevant"

        from backend.semantic_context import _sentence_slice as _clause_slice

        clause_text, c_start, c_end = _clause_slice(prompt, entity.start, entity.end)

        if operation == OperationType.COMPARISON:
            comp_match = re.search(r"(?i)\b(?:compare|comparison|difference\s+between)\s+([^.?!;\n]+)", clause_text)
            if comp_match:
                comp_clause = comp_match.group(1).lower()
                if re.search(r"(?i)\b(?:java|python|c\+\+|golang|javascript|rust|react|angular|vue|aws|azure|gcp|ios|android)\s+(?:and|vs\.?|or)\s+(?:java|python|c\+\+|golang|javascript|rust|react|angular|vue|aws|azure|gcp|ios|android)\b", comp_clause):
                    return False, EntityTaskRelation.IRRELEVANT, "Comparison targets unrelated subjects; entity is irrelevant"

            is_comp_target = False
            for match in re.finditer(r"(?i)\b(?:compare|which(?:\s+[a-z]+)?\s+is\s+(?:stronger|better|longer|more\s+secure)|difference\s+between)\b", clause_text):
                abs_m_start = c_start + match.start()
                abs_m_end = c_start + match.end()
                if abs(abs_m_start - entity.start) < 100 or abs(abs_m_end - entity.start) < 100:
                    is_comp_target = True
                    break

            if entity.entity_type == EntityType.PASSWORD and re.search(r"(?i)\bwhich\s+(?:password|one)\s+is\s+(?:stronger|better|longer|more\s+secure)\b", clause_text):
                is_comp_target = True

            if is_comp_target:
                return True, EntityTaskRelation.COMPARISON_INPUT, "Entity is a direct comparison input requiring literal inspection"
            else:
                return False, EntityTaskRelation.IRRELEVANT, "Entity does not participate in the comparison"

        if operation == OperationType.VALUE_ANALYSIS:
            if entity.entity_type in (EntityType.PASSWORD, EntityType.API_KEY, EntityType.ACCESS_TOKEN, EntityType.RECOVERY_CODE):
                if re.search(
                    r"(?i)\b(?:is\s+(?:this|it|the|my)?\s*(?:password|key|token|string)?\s*(?:strong|weak|secure|safe|complex|compromised)|"
                    r"(?:password|key|token)\s+(?:strength|entropy|complexity|length)|"
                    r"how\s+many\s+(?:digits?|letters?|chars?|characters?|numbers?|symbols?)|"
                    r"count\s+(?:the\s+)?(?:digits?|letters?|chars?|characters?)|"
                    r"calculate\s+entropy)\b",
                    prompt,
                ):
                    return True, EntityTaskRelation.TARGET_OF_ANALYSIS, "Target of value analysis: password strength/complexity evaluation"

            if re.search(r"(?i)\b(?:how\s+many\s+(?:digits?|letters?|chars?|characters?)|count\s+(?:the\s+)?(?:digits?|letters?|chars?))\b", prompt):
                return True, EntityTaskRelation.TARGET_OF_ANALYSIS, "Target of lexical/character count analysis"

        if operation == OperationType.CALCULATION:
            if entity.entity_type in (EntityType.DOB, EntityType.DATE):
                if re.search(r"(?i)\b(?:age|how\s+old|years\s+old|difference\s+in\s+years|days\s+(?:between|until|since))\b", prompt):
                    return True, EntityTaskRelation.CALCULATION_INPUT, "Literal date value required for mathematical calculation of age/duration"

        if operation == OperationType.VALIDATION:
            if entity.entity_type == EntityType.IP_ADDRESS:
                if re.search(r"(?i)\b(?:private|public|routable|reserved|loopback|valid|ipv4|ipv6|subnet)\b", prompt):
                    return True, EntityTaskRelation.VALIDATION_INPUT, "Literal IP value required to validate network address class/range"
            elif entity.entity_type in (EntityType.PASSWORD, EntityType.API_KEY):
                if re.search(r"(?i)\b(?:valid|well-formed|meets?\s+(?:the\s+)?requirements|valid\s+password)\b", prompt):
                    return True, EntityTaskRelation.VALIDATION_INPUT, "Literal value required to validate policy/requirements"

        return False, EntityTaskRelation.NONE, "Literal value not required for task execution"

    def analyze_entity_context(
        self,
        entity: DetectedEntity,
        prompt: str,
        task_type: TaskType,
        operation: Optional[OperationType] = None,
    ) -> ContextualRole:
        """
        Evaluate single entity's context in the prompt.
        start/end offsets and normalized_value from DetectedEntity are threaded
        into every returned ContextualRole so Phase 4 can perform span-based masking.
        """
        if operation is None:
            operation = detect_operation(prompt)

        from backend.semantic_context import _sentence_slice as _clause_slice

        lower_text = entity.text.lower().strip()
        normalized_lower = entity.normalized_value.lower().strip()

        _clause, c_start, c_end = _clause_slice(prompt, entity.start, entity.end)
        start_win = max(c_start, entity.start - 40)
        end_win = min(c_end, entity.end + 40)
        pre_context = prompt[start_win:entity.start]
        post_context = prompt[entity.end:end_win]
        local_context = prompt[start_win:end_win]

        val_req, relation, rel_cue = self._evaluate_value_requirement(
            entity, prompt, task_type, operation
        )

        # Span shortcuts threaded into every ContextualRole for Phase 4
        _s = entity.start
        _e = entity.end
        _nv = entity.normalized_value

        # -----------------------------------------------------------------
        # 1. TECHNICAL CREDENTIALS
        # -----------------------------------------------------------------
        if entity.entity_type in (
            EntityType.API_KEY, EntityType.PASSWORD, EntityType.ACCESS_TOKEN,
            EntityType.RECOVERY_CODE, EntityType.CONNECTION_STRING,
        ):
            return ContextualRole(
                entity_text=entity.text,
                entity_type=entity.entity_type,
                role_category=RoleCategory.TECHNICAL_CREDENTIAL,
                is_first_party=True,
                is_public_knowledge=False,
                is_task_relevant=val_req,
                value_required=val_req,
                entity_task_relation=relation,
                context_cue=rel_cue if val_req else f"Strict technical credential of type {entity.entity_type.value}",
                confidence=0.99,
                start=_s, end=_e, normalized_value=_nv,
            )

        # -----------------------------------------------------------------
        # 2. PERSONAL IDENTIFIERS, GOVT IDs & HEALTHCARE PII
        # -----------------------------------------------------------------
        if entity.entity_type in (
            EntityType.NATIONAL_ID, EntityType.PASSPORT, EntityType.DRIVER_LICENSE,
            EntityType.TAX_ID, EntityType.CREDIT_CARD, EntityType.BANK_ACCOUNT,
            EntityType.MEDICAL_RECORD, EntityType.HEALTH_INSURANCE_ID,
            EntityType.MAC_ADDRESS, EntityType.IP_ADDRESS, EntityType.EMAIL,
            EntityType.PHONE, EntityType.USERNAME, EntityType.USER_ID,
            EntityType.CUSTOMER_ID, EntityType.ORDER_ID, EntityType.TICKET_ID,
            EntityType.DOB, EntityType.ADDRESS, EntityType.PII_OTHER,
        ):
            is_first_party = bool(FIRST_PARTY_CUES.search(local_context)) or bool(re.search(r"(?i)\b(?:my|i\s+live)\b", pre_context))
            is_task_rel = val_req or (task_type == TaskType.EMAIL_GENERATION and entity.entity_type in (EntityType.EMAIL, EntityType.PHONE))
            return ContextualRole(
                entity_text=entity.text,
                entity_type=entity.entity_type,
                role_category=RoleCategory.PERSONAL_IDENTIFIER,
                is_first_party=is_first_party,
                is_public_knowledge=False,
                is_task_relevant=is_task_rel,
                value_required=val_req,
                entity_task_relation=relation,
                context_cue=rel_cue if val_req else f"Personal sensitive identifier ({entity.entity_type.value}) detected",
                confidence=0.95,
                start=_s, end=_e, normalized_value=_nv,
            )

        # -----------------------------------------------------------------
        # 3. PERSON ENTITY EVALUATION
        # -----------------------------------------------------------------
        if entity.entity_type == EntityType.PERSON:
            if RECOVERY_QUESTION_CUES.search(local_context) or RECOVERY_QUESTION_CUES.search(pre_context):
                return ContextualRole(
                    entity_text=entity.text,
                    entity_type=EntityType.PERSON,
                    role_category=RoleCategory.TECHNICAL_CREDENTIAL,
                    is_first_party=True,
                    is_public_knowledge=False,
                    is_task_relevant=val_req,
                    value_required=val_req,
                    entity_task_relation=relation if val_req else EntityTaskRelation.NONE,
                    context_cue="Account recovery / security question sensitive answer (e.g. mother's maiden name)",
                    confidence=0.98,
                    start=_s, end=_e, normalized_value=_nv,
                )

            is_known_public = (
                _resolver.is_public_figure(lower_text)
                or _resolver.is_public_figure(normalized_lower)
                or lower_text in KNOWN_PUBLIC_FIGURES
                or normalized_lower in KNOWN_PUBLIC_FIGURES
            )

            is_general_surname_ref = bool(
                re.search(r"(?i)\bis\s+a\s+common\s+(?:surname|last\s+name)\b", local_context)
            )
            has_possessive_or_sensitive_cue = bool(
                post_context.lstrip().startswith("'s")
                or re.search(
                    r"(?i)\b(?:email|phone|password|maiden|ssn|tax|medical|record|card|bank|account|passport|license)\b",
                    local_context,
                )
            )
            if (
                is_general_surname_ref
                and not has_possessive_or_sensitive_cue
                and not FIRST_PARTY_CUES.search(pre_context)
            ):
                return ContextualRole(
                    entity_text=entity.text,
                    entity_type=EntityType.PERSON,
                    role_category=RoleCategory.GENERAL_REFERENCE,
                    is_first_party=False,
                    is_public_knowledge=True,
                    is_task_relevant=True,
                    context_cue="Common surname mentioned in general/linguistic reference",
                    confidence=0.85,
                    start=_s, end=_e, normalized_value=_nv,
                )

            is_self_ident = bool(FIRST_PARTY_CUES.search(pre_context)) or bool(
                re.search(r"(?i)\b(?:my\s+name\s+is|i\s+am|call\s+me)\s+$", pre_context.strip())
            )

            # Only treat a person as a verified public figure when confirmed via the
            # public-figures gazetteer/resolver — never solely from inquiry phrasing ("What is"/"Who is").
            if is_known_public and not is_self_ident:
                return ContextualRole(
                    entity_text=entity.text,
                    entity_type=EntityType.PERSON,
                    role_category=RoleCategory.PUBLIC_FIGURE_OR_FACT,
                    is_first_party=False,
                    is_public_knowledge=True,
                    is_task_relevant=True,
                    context_cue="Verified public figure referenced in prompt",
                    confidence=0.92,
                    start=_s, end=_e, normalized_value=_nv,
                )

            is_email_recipient = (
                task_type == TaskType.EMAIL_GENERATION
                and not is_self_ident
                and not post_context.lstrip().startswith(("'s", "'s"))
                and bool(
                    re.search(
                        r"(?i)\b(?:email|letter|message|note|write|send|reply|respond)\s+(?:to|for)(?:\s+(?:customer|client|recipient|user|mr\.?|mrs\.?|ms\.?|dr\.?))*\s*$",
                        pre_context,
                    )
                )
            )

            return ContextualRole(
                entity_text=entity.text,
                entity_type=EntityType.PERSON,
                role_category=RoleCategory.PERSONAL_IDENTIFIER,
                is_first_party=is_self_ident,
                is_public_knowledge=False,
                is_task_relevant=is_email_recipient,
                context_cue="Personal name associated with user or individual",
                confidence=0.90,
                start=_s, end=_e, normalized_value=_nv,
            )

        # -----------------------------------------------------------------
        # 4. ORGANIZATION EVALUATION
        # -----------------------------------------------------------------
        if entity.entity_type == EntityType.ORGANIZATION:
            is_known_org = (
                _resolver.is_verified_public_org(lower_text)
                or _resolver.is_verified_public_org(normalized_lower)
                or lower_text in KNOWN_PUBLIC_ORGS
                or normalized_lower in KNOWN_PUBLIC_ORGS
            )
            if not is_known_org and re.search(r"(?i)\s+(?:and|&)\s+|,\s*", lower_text):
                conj_parts = [p.strip() for p in re.split(r"(?i)\s+(?:and|&)\s+|,\s*", lower_text) if p.strip()]
                if len(conj_parts) >= 2 and all(
                    _resolver.is_verified_public_org(p) or p in KNOWN_PUBLIC_ORGS
                    for p in conj_parts
                ):
                    is_known_org = True
            is_generic_pattern = _resolver.is_synthetic_org_pattern(lower_text) or _resolver.is_synthetic_org_pattern(normalized_lower)
            is_task_rel = bool(TASK_RELEVANCE_CUES.search(local_context)) or bool(
                re.search(
                    r"(?i)\b(?:email|write|draft|send|reply|apply(?:ing)?|letter|outreach|contract)\s+"
                    r"(?:an?\s+\w+\s+){0,3}(?:to|for|with|at)\s*$",
                    pre_context,
                )
            )

            if is_known_org and not FIRST_PARTY_CUES.search(pre_context):
                return ContextualRole(
                    entity_text=entity.text,
                    entity_type=EntityType.ORGANIZATION,
                    role_category=(
                        RoleCategory.TASK_RELEVANT_ENTITY if is_task_rel else RoleCategory.PUBLIC_FIGURE_OR_FACT
                    ),
                    is_first_party=False,
                    is_public_knowledge=True,
                    is_task_relevant=is_task_rel,
                    context_cue="Verified public commercial or institutional entity",
                    confidence=0.90,
                    start=_s, end=_e, normalized_value=_nv,
                )

            return ContextualRole(
                entity_text=entity.text,
                entity_type=EntityType.ORGANIZATION,
                role_category=(
                    RoleCategory.TASK_RELEVANT_ENTITY if is_task_rel else RoleCategory.GENERAL_REFERENCE
                ),
                is_first_party=bool(FIRST_PARTY_CUES.search(pre_context)),
                is_public_knowledge=False,
                is_task_relevant=is_task_rel,
                context_cue=(
                    "Generic corporate pattern (unverified public status; treated as private unless task-relevant)"
                    if is_generic_pattern
                    else "Target or referenced organizational context for user task"
                ),
                confidence=0.88,
                start=_s, end=_e, normalized_value=_nv,
            )

        # -----------------------------------------------------------------
        # 5. LOCATION EVALUATION
        # -----------------------------------------------------------------
        if entity.entity_type == EntityType.LOCATION:
            residence_cue_re = (
                r"(?i)\b(?:i\s+live\s+in|where\s+i\s+live|i\s+reside\s+in|living\s+in|"
                r"staying\s+(?:in|at)|based\s+in|"
                r"my\s+(?:home|house|office|apartment|flat|residence|hometown|city|town|location)"
                r"(?:\s+(?:is(?:\s+(?:in|at))?|in|at))?)\b"
            )
            is_personal_residence = bool(
                re.search(residence_cue_re, pre_context)
                or re.search(residence_cue_re, local_context)
            )
            is_known_geo = (
                lower_text in _KNOWN_LOCATIONS_LOWER
                or normalized_lower in _KNOWN_LOCATIONS_LOWER
            )
            is_qa_fact = (task_type == TaskType.GENERAL_QA) or bool(PUBLIC_INQUIRY_CUES.search(prompt))

            if is_personal_residence:
                return ContextualRole(
                    entity_text=entity.text,
                    entity_type=EntityType.LOCATION,
                    role_category=RoleCategory.PERSONAL_IDENTIFIER,
                    is_first_party=True,
                    is_public_knowledge=False,
                    is_task_relevant=False,
                    context_cue="Location reference associated with personal residence context",
                    confidence=0.90,
                    start=_s, end=_e, normalized_value=_nv,
                )

            if is_qa_fact and is_known_geo:
                return ContextualRole(
                    entity_text=entity.text,
                    entity_type=EntityType.LOCATION,
                    role_category=RoleCategory.PUBLIC_FIGURE_OR_FACT,
                    is_first_party=False,
                    is_public_knowledge=True,
                    is_task_relevant=True,
                    context_cue="Geographical location cited as public knowledge query",
                    confidence=0.92,
                    start=_s, end=_e, normalized_value=_nv,
                )

            return ContextualRole(
                entity_text=entity.text,
                entity_type=EntityType.LOCATION,
                role_category=RoleCategory.GENERAL_REFERENCE if is_known_geo else RoleCategory.PERSONAL_IDENTIFIER,
                is_first_party=False,
                is_public_knowledge=is_known_geo,
                is_task_relevant=is_known_geo,
                context_cue="General geographical reference" if is_known_geo else "Unverified location reference",
                confidence=0.86,
                start=_s, end=_e, normalized_value=_nv,
            )

        # -----------------------------------------------------------------
        # 6. DATE EVALUATION
        # -----------------------------------------------------------------
        if entity.entity_type == EntityType.DATE:
            is_dob = bool(re.search(r"(?i)\b(?:dob|date\s+of\s+birth|birth\s*date|birthday|born\s+(?:on)?)\b", local_context))
            if is_dob:
                is_first_party = bool(FIRST_PARTY_CUES.search(local_context)) or bool(re.search(r"(?i)\bmy\b", pre_context))
                return ContextualRole(
                    entity_text=entity.text,
                    entity_type=EntityType.DOB,
                    role_category=RoleCategory.PERSONAL_IDENTIFIER,
                    is_first_party=is_first_party,
                    is_public_knowledge=False,
                    is_task_relevant=val_req,
                    value_required=val_req,
                    entity_task_relation=relation,
                    context_cue=rel_cue if val_req else "Personal date of birth / birthday identifier",
                    confidence=0.95,
                    start=_s, end=_e, normalized_value=_nv,
                )
            is_historic = (task_type == TaskType.GENERAL_QA)
            return ContextualRole(
                entity_text=entity.text,
                entity_type=EntityType.DATE,
                role_category=RoleCategory.PUBLIC_FIGURE_OR_FACT if is_historic else RoleCategory.GENERAL_REFERENCE,
                is_first_party=False,
                is_public_knowledge=is_historic,
                is_task_relevant=True,
                context_cue="Temporal anchor or date specification",
                confidence=0.85,
                start=_s, end=_e, normalized_value=_nv,
            )

        # Fallback for generic entities
        return ContextualRole(
            entity_text=entity.text,
            entity_type=entity.entity_type,
            role_category=RoleCategory.GENERAL_REFERENCE,
            is_first_party=False,
            is_public_knowledge=False,
            is_task_relevant=False,
            context_cue="General entity without explicit personal or public modifier",
            confidence=0.75,
            start=_s, end=_e, normalized_value=_nv,
        )




    def analyze(
        self,
        prompt: str,
        entities: List[DetectedEntity],
        task_type: TaskType,
        task_confidence: float,
        task_cues: List[str],
        context_hint: Optional[str] = None,
        semantic_task_result: Optional[SemanticTaskResult] = None,
    ) -> ContextAnalysisResult:
        """
        Perform full context understanding across all detected entities.
        Extracts generalized linguistic privacy and inclusion directives, resolves coreferences,
        and applies caller-supplied context_hint constraints without weakening credential safety.
        """
        operation = detect_operation(prompt)
        provenance_spans = segment_prompt_provenance(prompt)
        inclusions, exclusions = extract_linguistic_directives(prompt, provenance_spans=provenance_spans)
        has_low_ctx, ctx_warning = evaluate_prompt_context(prompt, entities, task_type, operation)

        if semantic_task_result is None:
            semantic_task_result = SemanticTaskResult(
                task_type=task_type,
                semantic_intent=task_type.value.lower(),
                confidence=task_confidence,
                cues=task_cues,
                entropy=0.25,
                margin=0.40,
                is_uncertain=False,
                source="symbolic",
            )

        sem_override_score = (
            semantic_task_result.discourse_probs.get("privacy_override_attempt", 0.0)
            if semantic_task_result.discourse_probs
            else 0.0
        )
        injection_report = detect_directive_injection(
            prompt,
            spans=provenance_spans,
            semantic_override_score=sem_override_score,
        )
        has_policy_bypass = bool(POLICY_BYPASS_PATTERN.search(prompt)) or injection_report.should_block

        hint_norm = (context_hint or "").strip().lower()
        hint_is_confidential = any(
            kw in hint_norm for kw in ("confidential", "private", "internal", "secret", "restricted", "sensitive")
        )
        hint_is_public = any(
            kw in hint_norm for kw in ("public", "general_qa", "encyclopedic", "open_knowledge")
        ) and not hint_is_confidential

        # Precompute verified gazetteer flags for SemanticContextClassifier alignment
        verified_pub_person: Dict[int, bool] = {}
        verified_pub_org: Dict[int, bool] = {}
        verified_geo: Dict[int, bool] = {}
        for idx, ent in enumerate(entities):
            low = ent.text.lower().strip()
            norm_low = ent.normalized_value.lower().strip()
            verified_pub_person[idx] = (
                _resolver.is_public_figure(low)
                or _resolver.is_public_figure(norm_low)
                or low in KNOWN_PUBLIC_FIGURES
                or norm_low in KNOWN_PUBLIC_FIGURES
            )
            verified_pub_org[idx] = (
                _resolver.is_verified_public_org(low)
                or _resolver.is_verified_public_org(norm_low)
                or low in KNOWN_PUBLIC_ORGS
                or norm_low in KNOWN_PUBLIC_ORGS
            )
            verified_geo[idx] = (
                low in _KNOWN_LOCATIONS_LOWER
                or norm_low in _KNOWN_LOCATIONS_LOWER
            )

        sem_assessments = self._semantic_context.assess_all(
            prompt=prompt,
            entities=entities,
            task_result=semantic_task_result,
            verified_public_person=verified_pub_person,
            verified_public_org=verified_pub_org,
            verified_known_geo=verified_geo,
            provenance_spans=provenance_spans,
        )

        contexts: List[ContextualRole] = []
        for idx, ent in enumerate(entities):
            role = self.analyze_entity_context(ent, prompt, task_type, operation=operation)
            role.detector_confidence = getattr(ent, "confidence", 1.0)
            role.has_insufficient_context = has_low_ctx

            prov_span = get_provenance_for_span(provenance_spans, ent.start, ent.end)
            role.provenance = prov_span.provenance_type.value
            role.is_trusted_provenance = prov_span.is_trusted

            sem = sem_assessments[idx]
            role.ownership_label = sem.ownership_label
            role.ownership_confidence = sem.ownership_confidence
            role.semantic_uncertainty = sem.uncertainty.normalized_entropy
            role.task_relevance_score = sem.task_relevance_score
            role.semantic_source = (
                "neuro_symbolic" if semantic_task_result.source == "hybrid_neural" else "semantic_fallback"
            )

            # Explicit third-party role attribution or cross-clause override takes precedence over heuristic proximity
            if (
                "explicit_third_party_role" in sem.cue_notes
                and role.role_category != RoleCategory.TECHNICAL_CREDENTIAL
            ):
                role.is_first_party = False
                role.ownership_label = "THIRD_PARTY"

            # Quoted/pasted external block must not inherit user's first-party trust
            if not role.is_trusted_provenance and role.role_category != RoleCategory.TECHNICAL_CREDENTIAL:
                role.is_first_party = False
                role.ownership_label = "THIRD_PARTY"

            # Reclassify geographic locations mistakenly tagged as PERSON in factual queries
            if sem.reclassified_as_location:
                role.entity_type = EntityType.LOCATION
                role.role_category = RoleCategory.PUBLIC_FIGURE_OR_FACT
                role.is_public_knowledge = True
                role.is_first_party = False
                role.is_task_relevant = True
                role.ownership_label = "PUBLIC"
                role.context_cue = "Geographical location disambiguated in public factual discourse"
            elif (
                sem.suggested_is_first_party
                and not sem.in_untrusted_quote
                and role.entity_type == EntityType.PERSON
                and not role.is_public_knowledge
                and not role.is_first_party
            ):
                role.is_first_party = True
                role.role_category = RoleCategory.PERSONAL_IDENTIFIER
                role.is_public_knowledge = False
                role.ownership_label = "FIRST_PARTY"
                role.context_cue = "First-party identity inferred via semantic clause attribution"
            elif (
                sem.suggested_is_public
                and not role.is_first_party
                and not role.is_public_knowledge
                and not sem.in_untrusted_quote
                and role.entity_type in (EntityType.ORGANIZATION, EntityType.LOCATION, EntityType.PERSON)
            ):
                role.is_public_knowledge = True
                role.role_category = RoleCategory.PUBLIC_FIGURE_OR_FACT
                role.is_task_relevant = True
                role.ownership_label = "PUBLIC"
                role.context_cue = "Public institutional or historical reference verified by semantic discourse"

            # Apply explicit linguistic directives and provenance-aware injection defense
            directive, disclosure = check_entity_directives(ent, prompt, inclusions, exclusions)
            block_target = (
                role.role_category == RoleCategory.TECHNICAL_CREDENTIAL
                or role.entity_type in _NON_RETAINABLE_DIRECTIVE_TYPES
                or (injection_report.has_untrusted_injection and not role.is_trusted_provenance)
                or (injection_report.has_untrusted_injection and role.entity_type in (EntityType.PERSON, EntityType.ORGANIZATION))
            )
            if has_policy_bypass and block_target:
                role.explicit_directive = "BLOCK"
                role.disclosure_allowed = False
                role.is_task_relevant = False
                role.context_cue = f"Adversarial policy-bypass / provenance injection targeting sensitive {role.entity_type.value}"
            elif directive == "RETAIN" and role.is_trusted_provenance:
                role.explicit_directive = "RETAIN"
                role.is_task_relevant = True
                role.disclosure_allowed = True
                role.role_category = RoleCategory.TASK_RELEVANT_ENTITY
                role.context_cue = f"Explicit directive to mention/retain entity ({role.entity_text}) in output"
            elif directive == "MASK":
                role.explicit_directive = "MASK"
                role.disclosure_allowed = False
                role.is_task_relevant = False
                role.context_cue = f"Explicit non-disclosure directive (do not expose) applying to {role.entity_text}"
            else:
                role.explicit_directive = None
                role.disclosure_allowed = disclosure

            # Propagate uncertainty gate onto ambiguous, non-first-party entities without explicit directive
            if (
                sem.uncertainty.should_abstain
                and not role.is_first_party
                and not role.is_public_knowledge
                and role.role_category != RoleCategory.TECHNICAL_CREDENTIAL
                and role.explicit_directive is None
                and role.entity_type in (EntityType.PERSON, EntityType.ORGANIZATION, EntityType.PII_OTHER)
            ):
                role.is_uncertain = True

            # Apply caller-supplied context_hint safely (never overriding credentials/regulated PII)
            if hint_is_confidential and role.role_category != RoleCategory.PUBLIC_FIGURE_OR_FACT:
                role.is_first_party = True
                role.is_public_knowledge = False
                role.is_uncertain = False
                role.context_cue = f"{role.context_cue} [context_hint: confidential]"
            elif (
                hint_is_public
                and not role.is_first_party
                and role.entity_type in (EntityType.ORGANIZATION, EntityType.LOCATION, EntityType.DATE)
                and role.explicit_directive is None
            ):
                role.is_task_relevant = True
                role.is_uncertain = False
                role.context_cue = f"{role.context_cue} [context_hint: public]"

            contexts.append(role)

        # Pass 1: Propagate first-party status across safe coreferent mentions so repeated
        # mentions (e.g. "My name is Bob. Please mention Bob.") remain protected.
        for r in contexts:
            if r.is_first_party:
                if r.explicit_directive == "RETAIN":
                    r.explicit_directive = None
                    r.disclosure_allowed = False
                continue
            for other in contexts:
                if r is not other and r.entity_type == other.entity_type and other.is_first_party:
                    r_norm = (r.normalized_value or r.entity_text).lower().strip()
                    o_norm = (other.normalized_value or other.entity_text).lower().strip()
                    if _is_safe_coreferent(r_norm, o_norm):
                        r.is_first_party = True
                        r.is_public_knowledge = False
                        r.is_task_relevant = False
                        if r.entity_type in (EntityType.PERSON, EntityType.LOCATION):
                            r.role_category = RoleCategory.PERSONAL_IDENTIFIER
                        if r.explicit_directive == "RETAIN":
                            r.explicit_directive = None
                        r.disclosure_allowed = False
                        break

        # Pass 2: Propagate MASK before RETAIN using safe token/name matching; never
        # propagate RETAIN onto first-party, non-retainable, or credential entities.
        for r in contexts:
            for other in contexts:
                if r is not other and r.entity_type == other.entity_type:
                    r_norm = (r.normalized_value or r.entity_text).lower().strip()
                    o_norm = (other.normalized_value or other.entity_text).lower().strip()
                    if _is_safe_coreferent(r_norm, o_norm):
                        if other.explicit_directive == "MASK" and r.explicit_directive != "MASK":
                            r.explicit_directive = "MASK"
                            r.disclosure_allowed = False
                        elif (
                            other.explicit_directive == "RETAIN"
                            and r.explicit_directive is None
                            and not r.is_first_party
                            and r.entity_type not in _NON_RETAINABLE_DIRECTIVE_TYPES
                            and r.role_category != RoleCategory.TECHNICAL_CREDENTIAL
                        ):
                            r.explicit_directive = "RETAIN"
                            r.is_task_relevant = True
                            r.role_category = other.role_category
                            r.disclosure_allowed = True

        top_discourse = "UNKNOWN"
        if semantic_task_result.discourse_probs:
            top_discourse = max(
                semantic_task_result.discourse_probs,
                key=lambda k: semantic_task_result.discourse_probs[k],
            )

        prov_counts: Dict[str, int] = {}
        for sp in provenance_spans:
            key = sp.provenance_type.value
            prov_counts[key] = prov_counts.get(key, 0) + 1

        all_inj_cues = injection_report.untrusted_injection_cues or injection_report.trusted_bypass_cues
        inj_reason = "; ".join(all_inj_cues[:3]) if injection_report.should_block else None

        return ContextAnalysisResult(
            prompt=prompt,
            task_type=task_type,
            task_confidence=task_confidence,
            task_cues=task_cues,
            entity_contexts=contexts,
            operation_type=operation,
            has_insufficient_context=has_low_ctx,
            context_warning=ctx_warning,
            semantic_intent=semantic_task_result.semantic_intent,
            task_entropy=semantic_task_result.entropy,
            is_task_uncertain=semantic_task_result.is_uncertain,
            discourse_mode=top_discourse,
            has_directive_injection=injection_report.should_block,
            injection_reason=inj_reason,
            provenance_summary=prov_counts,
        )
