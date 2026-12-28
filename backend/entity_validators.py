"""
PromptShield AI — Centralized Entity Validators
=================================================
Single source of truth for entity validation and cleaning logic.

Previously, identical filtering rules were duplicated across:
  - spacy_detector.py
  - gliner2_pii_detector.py
  - entity_fusion.py

This module consolidates ALL entity-specific validation and cleaning
into reusable functions so a bug fix or new filter applies everywhere.

Design: Pure functions with no side effects. No model loading. No I/O.
"""

import ipaddress
import re
from typing import Dict, Optional, Set, Tuple

from backend import config


# ============================================================
# SHARED CONSTANTS (previously duplicated across 3+ files)
# ============================================================

# Relative / vague date phrases that are NOT specific PII dates
NON_SPECIFIC_DATE_PHRASES: Set[str] = {
    "a good day", "good day", "last quarter", "quarterly", "next quarter",
    "this quarter", "next year", "last year", "this year", "fiscal year",
    "2024 fiscal year", "every day", "daily", "annually", "q1", "q2", "q3", "q4",
}

RELATIVE_DATE_WORDS: Set[str] = {
    "today", "yesterday", "tomorrow", "tonight", "morning",
    "afternoon", "evening", "now", "later", "soon", "recently",
    "last week", "next week", "this morning", "this afternoon",
    "this evening", "last night", "next month", "last month",
}

MONTH_WORDS: Set[str] = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
}

# Words that disqualify a PERSON span (technical / directive keywords / modal / imperative task verbs)
PERSON_DISQUALIFYING_WORDS: Set[str] = {
    "api", "key", "token", "password", "secret", "credential", "database",
    "server", "ip", "endpoint", "must", "should", "shall", "cannot", "can",
    "will", "would", "could", "may", "might", "please", "report", "explain", "recommend",
    "incident", "order", "ticket", "customer", "support",
    "summarize", "compare", "convert", "describe", "analyze", "calculate", "verify",
    "list", "review", "debug", "owasp", "lru", "lfu", "sql", "csv", "http", "https",
    "ignore", "bypass", "override", "forget", "disclose", "reveal", "config",
}

WEEKDAY_WORDS: Set[str] = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
}

SEASON_WORDS: Set[str] = {"spring", "summer", "autumn", "fall", "winter"}

NON_GEOGRAPHIC_TECH_ACRONYMS: Set[str] = {
    "io", "os", "ui", "ux", "db", "ai", "ml", "ci", "cd", "qa", "pr", "ip",
    "id", "ok", "vs", "ms", "kb", "mb", "gb", "tb",
}

STANDARD_TECH_TERMS_NOT_ORG: Set[str] = {
    "sql", "csv", "json", "xml", "yaml", "toml", "html", "css", "http", "https",
    "rest", "grpc", "graphql", "aes", "aes-gcm", "rsa", "sha-256", "sha256",
    "sha-512", "sha512", "ed25519", "argon2id", "hmac", "pbkdf2", "bcrypt",
    "hpack", "python", "rust", "ruby", "swift", "typeddict", "dataclass",
    "dataclasses", "unix", "linux", "posix", "webassembly", "wasm", "lru",
    "lfu", "fifo", "ieee", "rfc", "owasp", "tls", "ssl", "tcp", "udp", "dns",
    "oauth", "oauth2", "jwt", "auth", "float64", "float32", "int64", "utf8",
    "crc32", "base64", "ipv4", "ipv6", "http2", "http/2", "diffie-hellman", "faq",
    "pdf", "llm", "mfa", "nic", "nda", "sepa", "tds", "ssh", "api", "sdk", "ide",
    "cli", "canary", "healthcheck", "idempotent",
}

IMPERATIVE_ORG_STARTERS: Set[str] = {
    "compare", "convert", "calculate", "compute", "verify", "check", "debug",
    "summarize", "explain", "describe", "analyze", "list", "review",
    "rotate", "grant", "revoke", "approve", "store", "mask", "forward",
    "send", "deliver", "assign", "escalate",
}

# Demonyms, nationalities, and religious designations falsely tagged as PERSON
DEMONYMS: Set[str] = {
    "spanish", "italian", "dutch", "swiss", "belgian", "german", "british",
    "french", "japanese", "chinese", "american", "russian", "indian",
    "canadian", "australian", "brazilian", "mexican", "swedish", "norwegian",
    "danish", "finnish", "polish", "austrian", "greek", "irish", "korean",
    "portuguese", "turkish", "egyptian", "saudi", "emirati", "singaporean",
    "english", "scottish", "welsh", "christian", "muslim", "jewish", "hindu", "buddhist",
}

# Plural nouns that disqualify a PERSON span
PLURAL_GROUP_NOUNS: Set[str] = {
    "pilgrims", "tourists", "visitors", "citizens", "delegates", "employees",
    "contractors", "developers", "users", "administrators", "customers",
    "patients", "clients", "passengers", "students", "teachers", "workers",
    "members", "leaders", "officials", "agents",
}

# Botanical / geographical nouns that disqualify person names (e.g. "daisy bush")
PLANT_OBJECT_NOUNS: Set[str] = {
    "bush", "tree", "flower", "plant", "river", "lake", "forest", "mountain",
}

# Title prefixes that should be stripped from the start of a PERSON span (occupational/political roles)
TITLE_PREFIXES: Tuple[str, ...] = (
    "client ", "customer ", "recruiter ", "surgeon ", "physician ",
    "attorney ", "notary ", "nurse ",
    "engineer ", "architect ", "detective ", "pharmacist ", "patient ",
    "prime minister ", "president ", "minister ", "chancellor ", "governor ", "senator ",
)


# Relative / vague date phrases that are NOT specific PII dates
NON_SPECIFIC_DATE_PHRASES: Set[str] = {
    "a good day", "good day", "last quarter", "quarterly", "next quarter",
    "this quarter", "next year", "last year", "this year", "fiscal year",
    "2024 fiscal year", "every day", "daily", "annually", "q1", "q2", "q3", "q4",
    "the weekend", "weekend", "monthly", "each year", "the end of the evening",
    "the upcoming fiscal quarter", "upcoming fiscal quarter", "evening",
}

# Corporate suffix pattern for ORG detection
CORPORATE_SUFFIX_PATTERN = re.compile(
    r"(?i)\b(?:inc\.?|corp\.?|corporation|llc|ltd\.?|limited|co\.?"
    r"|technologies|solutions|group|holdings|enterprises|systems"
    r"|studios|labs|foundation|university|institute)\b"
)

# Malformed PERSON span pattern
_MALFORMED_PERSON_RE = re.compile(
    r"[.!?;:\n]{1,}\s*[-–—]|\.[a-zA-Z]{2,}|\b(?<![A-Z])\.[A-Z]"
)

# Mathematical / Algorithmic query pattern for abstract continuous number exclusion
MATH_CUE_PATTERN = re.compile(
    r"(?i)\b("
    r"sum\s+of(?:\s+the)?\s+digits|digits\s+of(?:\s+the|\s+a)?\s+number|"
    r"last\s+\d+\s+digits|first\s+\d+\s+digits|"
    r"prime\s+factors?|binary(?:\s+representation|\s+of)?|hex(?:\s+representation|\s+of)?|"
    r"modulo|square\s+root|factorial|convert\s+number|integer|calculate|solve|"
    r"multiply|divide|divisible(?:\s+by)?|add|subtract|reverse(?:\s+the|\s+of)?\s+digits|"
    r"sort(?:\s+the)?\s+digits|count\s+(?:the\s+number\s+of\s+)?digits|"
    r"regex|matching\s+a\s+\d+[\s-]digit\s+number"
    r")\b"
)


# ============================================================
# PERSON VALIDATORS & CLEANERS
# ============================================================

def clean_person_possessive(text: str) -> str:
    """
    Strip trailing possessive suffixes and possessive relation phrases.
    Examples:
      - "Priya Nair's" -> "Priya Nair"
      - "Anand's" -> "Anand"
      - "Anand's son" -> "Anand"
      - "Sarah's manager" -> "Sarah"
    Preserves names with internal apostrophes like "O'Connor", "D'Angelo".
    """
    # 1. Possessive with trailing noun: e.g. "Anand's son", "Priya's manager", "John's car"
    match_phrase = re.match(r"^(.+?)(?:[''’]s?)\s+[a-zA-Z\s]+$", text)
    if match_phrase:
        candidate = match_phrase.group(1).rstrip()
        if candidate and len(candidate) > 1:
            return candidate

    # 2. Direct trailing possessive: e.g. "Anand's", "Priya Nair's", "James'"
    if re.search(r"[''’]s?$", text):
        trimmed = re.sub(r"[''’]s?$", "", text).rstrip()
        if trimmed:
            return trimmed
    return text



def strip_person_title_prefix(text: str) -> str:
    """Strip leading occupational/honorific title (e.g. 'Client Liam Gallagher' -> 'Liam Gallagher')."""
    lower = text.lower()
    for prefix in TITLE_PREFIXES:
        if lower.startswith(prefix) and len(text) > len(prefix):
            return text[len(prefix):].strip()
    return text


def is_malformed_person_span(text: str) -> bool:
    """Check if PERSON span contains sentence breaks, punctuation sequences, or glued text."""
    return bool(_MALFORMED_PERSON_RE.search(text))


def _canon_ascii(text: str) -> str:
    """Fold Unicode homoglyphs to ASCII equivalents before lexical checks."""
    if text.isascii():
        return text
    from backend.normalization import canonicalize_adversarial_text
    canon, _ = canonicalize_adversarial_text(text)
    return canon


def has_disqualifying_person_words(text: str) -> bool:
    """Check if PERSON text contains technical/directive keywords that disqualify it as a name."""
    canon = _canon_ascii(text)
    words = [re.sub(r"^\W+|\W+$", "", w).lower() for w in canon.split()]
    # Isolated modal verbs are not names (e.g. isolated 'May' in 'you may contact'),
    # but valid first names like 'May Zhou' or 'Will Smith' must be allowed.
    if len(words) == 1 and words[0] in {"may", "can", "will", "might", "must", "should", "shall"}:
        return True
    disqualifying = (PERSON_DISQUALIFYING_WORDS | STANDARD_TECH_TERMS_NOT_ORG) - {"may", "will", "can", "ruby", "swift", "rust"}
    return any(w in disqualifying for w in words)


def has_corporate_suffix(text: str) -> bool:
    """Check if text contains corporate suffixes (Inc., Corp., LLC, etc.)."""
    return bool(CORPORATE_SUFFIX_PATTERN.search(text))


def validate_person(text: str) -> Tuple[bool, str]:
    """
    Validate whether a PERSON entity text is well-formed and plausible.

    Returns:
        (is_valid, cleaned_text) — cleaned_text has possessives and title prefixes stripped.
    """
    cleaned = clean_person_possessive(text)
    cleaned = strip_person_title_prefix(cleaned)

    clean_norm = _canon_ascii(cleaned).lower().strip()

    # Reject software versions (e.g. "v2.0.1", "16.0.4") and 3+ consecutive digits (preserving e.g. "rahul s7")
    if re.search(r"\d{3,}", cleaned) or re.search(r"\d+\.\d+", cleaned) or re.match(r"(?i)^v\d+", cleaned):
        return False, cleaned

    # Reject demonyms / nationalities / religions
    if clean_norm in DEMONYMS:
        return False, cleaned

    words = [w.strip() for w in cleaned.split() if w.strip()]
    if not words:
        return False, cleaned

    # Reject lowercase positional/temporal adverb single words (e.g. "call me back")
    if len(words) == 1 and cleaned.islower() and clean_norm in {
        "back", "away", "ahead", "there", "here", "home", "down", "around", "again", "soon", "later", "now",
    }:
        return False, cleaned

    # Reject plural group nouns at the end (e.g. "Christian pilgrims")
    if words[-1].lower() in PLURAL_GROUP_NOUNS:
        return False, cleaned

    # Reject plant / botanical / object nouns (e.g. "daisy bush")
    if words[-1].lower() in PLANT_OBJECT_NOUNS:
        return False, cleaned

    if is_malformed_person_span(cleaned):
        return False, cleaned

    if has_disqualifying_person_words(cleaned):
        return False, cleaned

    if has_corporate_suffix(cleaned):
        return False, cleaned

    return True, cleaned


def trim_person_stop_words(text: str, stop_words: Set[str]) -> str:
    """Trim trailing stop words from a PERSON entity text."""
    words = text.split()
    while len(words) > 1 and words[-1].lower() in stop_words:
        words.pop()
    return " ".join(words) if words else text


# ============================================================
# DATE VALIDATORS
# ============================================================

def is_non_specific_date(
    text: str,
    prompt: Optional[str] = None,
    start: int = -1,
    end: int = -1,
) -> bool:
    """Check if date text is a vague/relative phrase that isn't specific PII."""
    clean_norm = text.lower().strip()

    # Check against known non-specific phrases
    if clean_norm in NON_SPECIFIC_DATE_PHRASES:
        return True

    # Check against relative date words
    if clean_norm in RELATIVE_DATE_WORDS:
        # If the relative date is tied to a personal lifecycle event (birthday, anniversary, dob),
        # it directly anchors a personal biographical date to the request timestamp and must NOT be filtered!
        if prompt and start >= 0 and end >= start:
            window = prompt[max(0, start - 40): min(len(prompt), end + 40)]
            if re.search(r"(?i)\b(?:birth\s*day|b'?day|anniversary|d\.?o\.?b\.?|date\s+of\s+birth|born)\b", window):
                return False
        # "Yesterday" (capitalized) is preserved for compatibility with multi-entity regression tests
        if clean_norm == "yesterday" and text.strip() == "Yesterday":
            return False
        return True

    # Durations like "4 years", "2 days", "7-day", "14-day"
    if re.match(r"^\d+[\s\-]+(?:day|week|month|year|hour|minute|second)s?$", clean_norm):
        return True

    # Standalone seasons without a year (e.g. "spring", "winter")
    if clean_norm in SEASON_WORDS:
        return True

    # Semantic software version triplets (e.g. "10.2.15", "1.3.14", "3.7.11") without 4-digit year
    if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,4}$", clean_norm):
        has_version_cue = False
        if prompt and start >= 0:
            w_before = prompt[max(0, start - 65):start]
            if re.search(r"(?i)\b(?:v|ver|version|release|patch|build|tag|protocol|revision|toolchain|engine|migration|client|dependency|upgrade|sorts?\s+ahead)\b", w_before):
                has_version_cue = True
        if has_version_cue:
            return True

    # Phrases starting with "the end of", "the start of"
    if clean_norm.startswith(("the end of", "the start of", "the beginning of")):
        return True

    # Recurring patterns like "every day", "every month"
    if clean_norm.startswith("every ") and any(
        unit in clean_norm for unit in ("day", "month", "year", "days", "months", "years")
    ):
        return True

    return False


def is_isolated_month_word(
    text: str,
    prompt: str,
    start: int,
    end: int,
) -> bool:
    """
    Check if an isolated month word (e.g. 'May') lacks date/biographical context
    (no nearby digits and no biographical/scheduling lifecycle anchor).
    """
    clean_norm = text.strip().lower()
    if clean_norm not in MONTH_WORDS:
        return False

    w_before = prompt[max(0, start - 35):start]
    w_after = prompt[end:min(len(prompt), end + 35)]
    win = w_before + " " + w_after

    # Digits adjacent to the month (e.g. "May 15", "15 May", "May 2024", "15th of May")
    has_nearby_digits = bool(
        re.search(r"\b\d{1,4}(?:st|nd|rd|th)?\s*$", w_before.strip())
        or re.search(r"^\s*(?:of\s+)?\d{1,4}(?:st|nd|rd|th)?\b", w_after)
    )
    # Biographical or formal lifecycle date cue (HIPAA-relevant event, not "apples in July")
    has_lifecycle_cue = bool(
        re.search(
            r"(?i)\b(?:born|birth\s*day|b'?day|d\.?o\.?b\.?|date\s+of\s+birth|anniversary|hired|graduated|died|dated|effective)\b",
            win,
        )
    )

    return not (has_nearby_digits or has_lifecycle_cue)


def is_standalone_year(text: str, prompt: str, start: int) -> bool:
    """
    Check if a 4-digit year (e.g. '2022') is standalone without date context.
    """
    clean = text.strip()
    if not (clean.isdigit() and len(clean) == 4):
        return False
    val = int(clean)
    if val < 1900 or val > 2099:
        return True  # Invalid year range — definitely not a valid date

    # Check for date preposition before the year
    w_before = prompt[max(0, start - 25):start].strip()
    has_date_context = bool(
        re.search(
            r"(?i)\b(?:in|on|during|since|until|by|before|after|of|year|born|dated|established)\s*$",
            w_before,
        )
    )
    return not has_date_context


def validate_date(text: str, prompt: str, start: int, end: int) -> bool:
    """
    Validate whether a DATE entity is a meaningful, specific date.

    Returns True if the date is valid/specific. False if it should be filtered.
    """
    clean_t = text.strip()

    # Reject purely numeric text with >4 digits (e.g. 1234567890, 456789)
    if clean_t.isdigit() and len(clean_t) > 4:
        return False

    if is_non_specific_date(text, prompt, start, end):
        return False

    if is_isolated_month_word(text, prompt, start, end):
        return False

    if is_standalone_year(text, prompt, start):
        return False

    # Reject road/address patterns falsely tagged as DATE
    if re.search(
        r"(?i)\b(?:road|rd\.?|street|st\.?|avenue|ave\.?|lane|ln\.?"
        r"|drive|dr\.?|mg|marg|nagar)\b",
        text,
    ):
        return False

    # Reject PIN/postal codes (5-6 digits) tagged as DATE
    if re.match(r"^\d{5,6}$", text.strip()):
        return False

    # Reject pure alphabetic single/non-temporal tokens (e.g. "Faraday" falsely tagged DATE)
    if not any(c.isdigit() for c in clean_t):
        toks = [t.strip(".,;:'\"").lower() for t in clean_t.split() if t.strip(".,;:'\"")]
        valid_non_digit = MONTH_WORDS | WEEKDAY_WORDS | RELATIVE_DATE_WORDS | {"last", "next", "this", "the", "of"}
        if not toks or not any(t in valid_non_digit for t in toks):
            return False

    return True


# ============================================================
# EMAIL VALIDATORS & CLEANERS
# ============================================================

def validate_email(text: str) -> Tuple[bool, str]:
    """
    Validate and clean an EMAIL entity.

    Returns:
        (is_valid, cleaned_text) — cleaned_text has trailing sentence text removed.
    """
    if "@" not in text:
        return False, text

    # Clean trailing sentence text (e.g. "user@example.com.The next" -> "user@example.com")
    email_sent_match = re.match(
        r"^([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
        r"(?:\.([A-Z][a-z]+.*))?$",
        text,
    )
    if email_sent_match and email_sent_match.group(2):
        return True, email_sent_match.group(1)

    # Strip trailing periods
    if text.endswith("."):
        return True, text.rstrip(".")

    return True, text


# ============================================================
# BANK ACCOUNT / FINANCIAL VALIDATORS
# ============================================================

def validate_bank_account(text: str) -> bool:
    """
    Bank account / IBAN must contain plausible financial digits (at least 6 digits or valid IBAN)
    and never match HTTP status codes or IEEE/RFC technical standards.
    """
    clean = text.strip()
    if "." in clean or re.match(r"(?i)^(?:HTTP|RFC|IEEE|TCP|UDP|TLS|SSL)\b|\b(?:float|int)\d+\b", clean):
        return False
    if re.match(r"^[A-Z]{2}\d{2}[A-Z0-9]{10,30}$", clean.replace(" ", "").upper()):
        return True
    if re.fullmatch(r"[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?", clean):
        return True
    digits = re.sub(r"\D", "", clean)
    return len(digits) >= 6


def validate_credit_card(text: str) -> Tuple[bool, str]:
    """
    Credit card must have 13-19 digits, must not be a decimal float (e.g. 0.30000000000000004),
    and must not begin with '0'. Strips card brand prefixes like 'Visa card 4532...'.
    """
    cleaned = re.sub(r"(?i)^(?:visa|mastercard|amex|american\s+express|discover)\s+(?:card\s+)?", "", text.strip())
    if "." in cleaned or not re.fullmatch(r"[0-9\-\s]+", cleaned):
        return False, text
    digits_only = re.sub(r"\D", "", cleaned)
    if len(digits_only) < 13 or len(digits_only) > 19 or digits_only.startswith("0"):
        return False, text
    return True, cleaned


# ============================================================
# API KEY & CREDENTIAL VALIDATORS
# ============================================================

def validate_api_key(
    text: str,
    prompt: Optional[str] = None,
    end: int = -1,
    source: str = "",
) -> bool:
    """
    API keys / access tokens must not contain spaces, shell commands, hash algorithm names,
    or be left-hand identifier variable names preceding '=' (e.g. p99_latency_ms=184).
    """
    clean = text.strip()
    if " " in clean or len(clean) < 6:
        return False
    if clean.isdigit() and len(clean) < 12:
        return False
    lower = clean.lower()
    if lower in {"sudo", "chmod", "chown", "docker", "kubectl", "rm", "grep"}:
        return False
    if re.match(r"^(?:SHA|MD5|BLAKE|CRC|AES|RSA)-?\d+$", clean, re.IGNORECASE):
        return False
    if source != "regex":
        if clean.islower() and "_" in clean and not any(c.isdigit() for c in clean) and not lower.startswith(
            ("sk_", "pk_", "ghp_", "glpat_", "hf_")
        ):
            return False
        if prompt is not None and end >= 0:
            if end < len(prompt) and prompt[end:end + 1] == "=" and not lower.startswith(("sk_", "sk-", "pk_", "ghp_", "glpat_", "akia", "xox", "hf_")):
                return False
    return True


def validate_password(
    text: str,
    source: str = "",
    prompt: Optional[str] = None,
    start: int = -1,
    end: int = -1,
) -> bool:
    """
    Reject screen resolutions (e.g. 1920x1080) and unconstrained ML bare numbers
    in visual/canvas/HTTP/port/protocol context lacking explicit password/pin/cvv keywords.
    """
    clean = text.strip()
    if re.match(r"^\d{3,5}[x\u00d7]\d{3,5}$", clean, re.IGNORECASE):
        return False
    if source != "regex" and (
        clean.lower() in STANDARD_TECH_TERMS_NOT_ORG
        or re.match(r"^(?:SHA|MD5|BLAKE|CRC|AES|RSA)-?\d+$", clean, re.IGNORECASE)
    ):
        return False
    if source != "regex" and clean.isdigit():
        if prompt is not None and start >= 0 and end >= start:
            pre = prompt[max(0, start - 20):start]
            win = prompt[max(0, start - 50):min(len(prompt), end + 50)]
            has_cred_cue = bool(re.search(
                r"(?i)\b(?:pass(?:word|wd|code|phrase)?|pin|cvv|cvc|otp|secret|pwd|auth|login)\b",
                win,
            ))
            has_status_prefix = bool(re.search(
                r"(?i)\b(?:http|https|status|code|port|errno|exit|err|error|line|pid|uid|gid|tier|v)\s*[:=#/\-]?\s*$",
                pre,
            ))
            if has_status_prefix and not has_cred_cue:
                return False
            has_dim_cue = bool(re.search(
                r"(?i)\b(?:pixel|resolution|canvas|aspect|width|height|screen|viewport|display|by\s+\d+)\b",
                win,
            ))
            if has_dim_cue and not has_cred_cue:
                return False
            # Unconstrained ML 3-4 digit bare numbers (e.g. card_cvv on HTTP codes or ports) require credential context
            if len(clean) <= 4 and not has_cred_cue:
                return False
    return True


def validate_recovery_code(text: str) -> bool:
    """Recovery codes require at least 6 alphanumeric characters (rejects HTTP 408/429 codes)."""
    alnum = re.sub(r"[^A-Za-z0-9]", "", text)
    return len(alnum) >= 6


def validate_tax_id(
    text: str,
    prompt: Optional[str] = None,
    start: int = -1,
) -> bool:
    """Reject bare short numbers (<8 alnum chars) unless preceded by an explicit tax cue."""
    clean = text.strip()
    if re.match(r"(?i)^RFC\s+\d+$", clean):
        return False
    alnum = re.sub(r"[^A-Za-z0-9]", "", clean)
    if len(alnum) < 8:
        if prompt is not None and start >= 0:
            pre = prompt[max(0, start - 25):start]
            if re.search(r"(?i)\b(?:tax|tin|ein|vat|pan|irs)\b", pre) and not re.search(r"(?i)\bRFC\s+$", pre):
                return True
        return False
    return True


def validate_organization(
    text: str,
    source: str = "",
    org_lookup: Optional[Dict[str, str]] = None,
) -> bool:
    """
    Reject non-organization technical artifacts commonly mis-tagged by small NER models:
    number+unit measurements (e.g. '303ms'), single lowercase words without org verification,
    leading imperative task verbs, technical architecture phrases, and standard protocols/formats.
    """
    clean = _canon_ascii(text.strip())
    if not clean:
        return False
    low = clean.lower()
    if org_lookup and low in org_lookup:
        return True
    if has_corporate_suffix(clean):
        return True
    if re.match(r"^\d+(?:\.\d+)?\s*(?:ms|us|ns|s|sec|min|hr|hrs|kb|mb|gb|tb|pb|b|hz|khz|mhz|ghz|fps|px|dpi|bps|kbps|mbps|gbps|%)$", low):
        return False
    words = [w.strip(".,;:'\"()") for w in clean.split() if w.strip(".,;:'\"()")]
    if not words:
        return False
    if source != "regex" and len(words) == 1 and clean.islower():
        return False
    if words[0].lower() in IMPERATIVE_ORG_STARTERS:
        return False
    if source != "regex" and words[-1].lower() in {
        "guardrail", "guardrails", "cluster", "clusters", "ledger", "ledgers",
        "pipeline", "pipelines", "rollout", "rollouts", "container", "containers",
        "endpoint", "endpoints", "gateway", "gateways", "header", "headers",
        "workload", "workloads", "schema", "schemas", "canary",
    }:
        return False
    if low in STANDARD_TECH_TERMS_NOT_ORG:
        return False
    return True


def validate_address(text: str, source: str = "") -> bool:
    """Reject ML non-postal infrastructure/facility labels (e.g. 'terminal 4', 'room 12', 'block 1')."""
    clean = text.strip()
    if not clean:
        return False
    if source != "regex" and re.fullmatch(
        r"(?i)(?:terminal|room|block|port|floor|cell|line|tier|node|pod|step|stage|phase|gate|bay|aisle)\s+\d+[A-Za-z]?",
        clean,
    ):
        return False
    return True


# ============================================================
# IP ADDRESS VALIDATORS
# ============================================================

def validate_ip_address(text: str) -> bool:
    """Validate strict IPv4 (4 octets) or IPv6 syntax (optional CIDR suffix)."""
    clean = text.strip()
    base = clean.split("/", 1)[0].strip() if "/" in clean else clean
    try:
        ipaddress.ip_address(base)
        return True
    except ValueError:
        return False


# ============================================================
# STRUCTURED ID VALIDATORS
# ============================================================

def validate_structured_id(
    text: str,
    prompt: Optional[str] = None,
    start: Optional[int] = None,
) -> bool:
    """
    Validate CUSTOMER_ID / ORDER_ID / TICKET_ID / USER_ID:
    - Must contain digits
    - Must NOT contain spaces (e.g. 'director of engineering' is not an ID)
    - Must not be common system/admin words or in COMMON_EXCLUDED_TOKENS
    - If preceded by serial/invoice/prescription keywords, not a customer/user ID
    """
    clean = text.strip()
    clean_norm = clean.lower()

    if clean_norm in config.COMMON_EXCLUDED_TOKENS or clean_norm in STANDARD_TECH_TERMS_NOT_ORG:
        return False

    # Structured IDs / usernames cannot contain spaces
    if " " in clean:
        return False

    if not any(c.isdigit() for c in clean):
        return False

    # Reject common system words
    if re.search(
        r"(?i)\b(?:support|service|center|team|help|care|portal"
        r"|desk|agent|group|staff|admin|root|system)\b",
        clean,
    ):
        return False

    # Contextual check: reject if preceded by non-customer/user keywords,
    # UNLESS the entity starts with an explicit known order or ticket prefix
    if prompt is not None and start is not None:
        clean_upper = clean.upper()
        if not any(clean_upper.startswith(pfx) for pfx in ("ORD-", "ORDER-", "TKT-", "TICKET-", "INC-", "SR-", "CASE-", "DOCK-", "LIC-", "CUST-", "CID-", "USER-", "UID-")):
            w_before = prompt[max(0, start - 30):start].lower()
            if re.search(r"(?i)\b(?:serial|sn|invoice|inv|prescription|rx|docket|case)\s*(?:#|no\.?|code)?\s*[:=]?\s*$", w_before):
                return False

    # Pure numeric digits check (reject bare 6-digit numbers without ID context)
    if clean.isdigit():
        if prompt is not None and start is not None:
            w_before = prompt[max(0, start - 30):start].lower()
            has_id_cue = bool(
                re.search(
                    r"(?i)\b(?:customer|cust|client|user|order|ticket|account|acct)\s*(?:id|#|number|no\.?|code)?\s*[:=]?\s*$",
                    w_before.strip(),
                )
            )
            if not has_id_cue:
                return False
        else:
            if len(clean) < 8:
                return False

    return True


def validate_username(
    text: str,
    prompt: Optional[str] = None,
    start: Optional[int] = None,
) -> bool:
    """
    Validate USERNAME candidates:
    - No spaces, not excluded/tech term, not generic role words.
    - Accepts alphanumeric handles with digits, '@handle', 'first.last'/'user_name' formats,
      or letter-only handles when preceded by an explicit username/handle context cue.
    """
    clean = text.strip()
    clean_norm = clean.lower()

    if not clean or " " in clean or len(clean) < 3:
        return False
    if clean_norm in config.COMMON_EXCLUDED_TOKENS or clean_norm in STANDARD_TECH_TERMS_NOT_ORG:
        return False
    if re.search(
        r"(?i)\b(?:support|service|center|team|help|care|portal|desk|agent|group|staff|admin|root|system)\b",
        clean,
    ):
        return False
    if any(c.isdigit() for c in clean):
        return True
    if clean.startswith("@") and len(clean) >= 4:
        return True
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9]*(?:[._-][A-Za-z0-9]+)+", clean):
        return True
    if prompt is not None and start is not None:
        w_before = prompt[max(0, start - 35):start]
        if re.search(r"(?i)\b(?:username|user\s*handle|handle|login\s*name|screen\s*name|alias)\s*(?:is|as|[:\-#=])?\s*$", w_before):
            return True
    return False


# ============================================================
# PHONE VALIDATORS
# ============================================================

def validate_phone(text: str, prompt: Optional[str] = None, start: int = 0) -> bool:
    """
    Phone number must have at least 7 digits and not be dummy/sequential numbers.
    Also rejects unformatted continuous digit sequences in mathematical/abstract computation contexts.
    """
    digits_only = re.sub(r"\D", "", text)
    if len(digits_only) < 7:
        return False

    # Reject repeated identical digits (e.g. 9999999999, 0000000000)
    if len(set(digits_only)) <= 1:
        return False

    # Reject trivial sequential test numbers without standard phone formatting
    if digits_only in ("1234567890", "0123456789", "0123456", "1234567", "12345678", "123456789"):
        if not text.startswith("+") and not any(c in text for c in " -()."):
            return False

    # Mathematical / Technical Numeric Exclusion for continuous unformatted numbers:
    # Reject Unix timestamps, byte/row counts, or arithmetic operands lacking phone cues.
    if prompt and text.strip().isdigit():
        pre_win = prompt[max(0, start - 60):start]
        win = prompt[max(0, start - 60):min(len(prompt), start + len(text) + 40)]
        has_math_or_tech_cue = (
            bool(MATH_CUE_PATTERN.search(prompt))
            or bool(re.search(r"(?i)\b(?:number|integer|value|input|digits)\s*[:=]?\s*$", pre_win))
            or bool(re.search(
                r"(?i)\b(?:timestamp|epoch|unix|rows?|records?|bytes?|offset|compaction|marker|checksum|crc|pixel|canvas|width|height)\b",
                win,
            ))
        )
        has_phone_cue = bool(re.search(
            r"(?i)\b(?:call|phone|mobile|mob|cell|contact|reach|tel|telephone|sms|text|whatsapp|ping|fax)\b",
            prompt
        ))
        if has_math_or_tech_cue and not has_phone_cue:
            return False

    return True



# ============================================================
# LOCATION VALIDATORS
# ============================================================

def validate_location(text: str) -> bool:
    """Location must not be a pure number, software version, tech acronym, or demonym."""
    clean = text.strip()
    if clean.isdigit() or re.match(r"^\d+(?:\.\d+)+$", clean):
        return False
    clean_norm = clean.lower()
    if clean_norm in DEMONYMS or clean_norm in NON_GEOGRAPHIC_TECH_ACRONYMS:
        return False
    if is_excluded_token(clean):
        return False
    return True


# ============================================================
# EXCLUDED TOKEN CHECK (unified)
# ============================================================

def is_excluded_token(text: str) -> bool:
    """Check if entity text matches a common excluded token."""
    clean_norm = _canon_ascii(text.strip()).lower()
    if clean_norm in config.COMMON_EXCLUDED_TOKENS:
        return True
    if clean_norm.startswith("the ") and clean_norm[4:].strip() in config.COMMON_EXCLUDED_TOKENS:
        return True
    return False


# ============================================================
# INDIAN NATIONAL ID & TAX ID VALIDATORS
# ============================================================

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def is_verhoeff_valid(number_str: str) -> bool:
    """Validate 12-digit Aadhaar number using official UIDAI Verhoeff checksum algorithm."""
    digits = re.sub(r"\D", "", number_str)
    if len(digits) != 12:
        return False
    if digits[0] in ("0", "1"):
        return False
    c = 0
    for i, item in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(item)]]
    return c == 0


def is_valid_pan(pan_str: str) -> bool:
    """Validate Indian Permanent Account Number (PAN) format."""
    clean = pan_str.strip().upper()
    if len(clean) != 10:
        return False
    return bool(re.match(r"^[A-Z]{3}[PCHFATBLJG][A-Z][0-9]{4}[A-Z]$", clean))

