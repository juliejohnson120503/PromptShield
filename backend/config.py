"""
PromptShield AI — Central Detection Configuration (Phase 1).

This module is the single source of truth for:
  - All compiled regex patterns for structured sensitive data.
  - Presidio entity type → PromptShield EntityType normalization map.
  - spaCy label → PromptShield EntityType normalization map.
  - Entity type conflict-resolution priority order.
  - Confidence baselines for each detector source.

Design rationale
----------------
Keeping every pattern, mapping, and threshold here (instead of scattered
through individual detector modules) makes them:
  • Readable at a glance
  • Testable in isolation
  • Easy to extend without touching detector logic
  • Auditable for review / academic presentation
"""

import re
from typing import Dict, List, Tuple, Set, Optional


# ============================================================
# COMMON EXCLUDED TOKENS (Keywords falsely tagged as entities)
# ============================================================
COMMON_EXCLUDED_TOKENS: Set[str] = {
    # Credentials, technical protocols & field labels
    "password", "psswrd", "pswrd", "pswd", "pwd", "pass", "pin", "passcode",
    "email", "mail", "phone", "username", "user", "name", "id", "card",
    "pan", "aadhaar", "adhar", "adhr", "uidai", "ssn", "tin",
    "letter", "note", "message", "text", "prompt", "code", "token", "key",

    "ip", "ip address", "ipv4", "ipv6", "url", "uri", "http", "https", "ftp", "dns", "tcp", "udp",
    "vpn", "api", "api keys", "ai", "ml", "os", "ssh", "ssl", "tls", "customer", "order", "ticket",
    "ci", "cd", "pii", "bearer", "lts", "ubuntu", "ubuntu 22.04 lts", "nginx", "docker", "git",
    # Admin / system terms falsely tagged as CUSTOMER_ID or PERSON
    "admin", "admin_root", "root", "superuser", "sysadmin", "administrator",
    "localhost", "default", "system", "guest", "public", "private",
    "service", "daemon", "cron", "worker", "manager", "handler",
    # Pronouns & function words falsely tagged as PERSON
    "i", "me", "my", "myself", "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
    # Generic collective nouns, roles, and meeting concepts (not named organizations)
    "team", "the team", "network team", "the network team", "support team", "the support team",
    "project", "database", "server", "meeting", "architecture", "report",
    "organization", "organizations", "company", "companies", "department", "departments",
    "model", "models", "dataset", "datasets", "pattern", "patterns", "task", "tasks",
    "package", "replacement", "bank", "computer science", "vp", "devops",
    # Currency codes & common domain nouns falsely tagged as NER entities
    "algorithm", "algorithms", "eur", "usd", "inr", "gbp", "alpha", "indian",
    "oauth", "claude",
    # Imperative verbs, abbreviations and PII labels falsely detected as entities
    "kyc", "p@ssword", "pan card", "contact", "reach", "call", "compute", "software",
}


# ============================================================
# KNOWN ORGANIZATIONS & LOCATIONS GAZETTEER
# ============================================================
KNOWN_ORGANIZATIONS: Set[str] = {
    "Google", "Microsoft", "Apple", "Apple Inc.", "Amazon", "Meta", "Facebook", "Netflix",
    "OpenAI", "Anthropic", "IBM", "Intel", "Cisco", "Oracle", "Nvidia",
    "TCS", "Infosys", "Wipro", "Accenture", "Cognizant", "Capgemini",
    "ABC Technologies", "XYZ Corp", "Acme Corp", "Tech Solutions",
    "Harvard University", "MIT", "Stanford University", "Oxford University",
    "Barclays", "Klarna", "Ericsson", "SpaceX", "Flutterwave", "Telefonica",
    "Temasek", "Element AI", "Visa", "Mastercard", "American Express", "Amex", "AWS",
    # Added: commonly encountered orgs that caused FNs
    "Stripe", "SendGrid", "Redis", "Palantir", "Snowflake", "Databricks", "Deloitte", "PwC", "KPMG",
    "McKinsey", "Salesforce", "Adobe", "SAP", "Tesla", "Boeing", "Airbus",
    "JPMorgan", "Goldman Sachs", "Morgan Stanley", "HSBC", "Deutsche Bank",
    "Toyota", "Samsung", "Sony", "Huawei", "Xiaomi", "Zoom", "Slack",
    "Uber", "Airbnb", "Shopify", "Twitter", "LinkedIn", "Reddit", "Discord",
    "Spotify", "Pinterest", "PayPal", "Coinbase", "Robinhood",
    "Pfizer", "Moderna", "Johnson & Johnson", "Roche", "Novartis",
    "Walmart", "Costco", "Nike", "Adidas", "Starbucks",
    "Disney", "Warner Bros", "BBC", "CNN", "Reuters", "Bloomberg",
    "United Nations", "WHO", "NASA", "UNICEF", "UNESCO",
    "IIT Bombay", "IIT Delhi", "IIT Madras", "BITS Pilani",
    "Zoho", "Freshworks", "Razorpay", "Flipkart", "Swiggy", "Zomato",
    "HCL Technologies", "Tech Mahindra", "L&T Infotech", "Mphasis",
    "NVIDIA", "Jenkins",
}

KNOWN_LOCATIONS: Set[str] = {
    "India", "United States", "USA", "UK", "United Kingdom", "Canada",
    "Australia", "Germany", "France", "Japan", "China", "Singapore",
    "New York", "London", "San Francisco", "Paris", "Tokyo", "Berlin",
    "Sydney", "Toronto", "Delhi", "New Delhi", "Mumbai", "Bangalore",
    "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Pune", "Kochi",
    "California", "Texas", "Washington", "Frankfurt", "Accra", "Zurich",
    "Geneva", "Amsterdam", "Dublin", "Madrid", "Rome",
    # Added: more global cities and regions
    "Boston", "Seattle", "Los Angeles", "Chicago", "Houston", "Miami",
    "Philadelphia", "Atlanta", "Denver", "Austin", "Portland",
    "Vancouver", "Montreal", "Melbourne", "Brisbane", "Perth",
    "Shanghai", "Beijing", "Shenzhen", "Hong Kong", "Seoul",
    "Bangkok", "Jakarta", "Kuala Lumpur", "Manila", "Hanoi",
    "Dubai", "Abu Dhabi", "Riyadh", "Doha", "Istanbul",
    "Moscow", "Saint Petersburg", "Warsaw", "Prague", "Vienna",
    "Brussels", "Stockholm", "Copenhagen", "Oslo", "Helsinki",
    "Lisbon", "Barcelona", "Milan", "Munich", "Hamburg",
    "Cairo", "Lagos", "Nairobi", "Cape Town", "Johannesburg",
    "Sao Paulo", "Buenos Aires", "Mexico City", "Lima", "Bogota",
    "Ahmedabad", "Jaipur", "Lucknow", "Chandigarh", "Thiruvananthapuram",
    "Coimbatore", "Nagpur", "Indore", "Bhopal", "Visakhapatnam",
    "Noida", "Gurgaon", "Gurugram", "Goa", "Mysore", "Mysuru",
    "Kerala", "Tamil Nadu", "Karnataka", "Maharashtra", "Gujarat",
    "Rajasthan", "West Bengal", "Uttar Pradesh", "Madhya Pradesh",
    "UAE", "United Arab Emirates",
}


# ============================================================
# EMAIL
# ============================================================
EMAIL_PATTERN: re.Pattern = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# ============================================================
# PHONE
# ============================================================
# Each pattern is (compiled_regex, detector_label)
PHONE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    # International with leading + code: e.g. +91 98765 43210, +1 (555) 234-5678, +44 20 7946 0958, +7 495 123-45-67, +91 9876543210
    (
        re.compile(
            r"\+\d{1,3}[\s-]?(?:\(\d{1,4}\)[\s.-]?)?\d{2,5}(?:[\s.-]?\d{2,5}){1,4}\b"
        ),
        "phone_international",
    ),
    # North American Numbering Plan: (202) 555-0199, 202-555-0199, 202.555.0199, 1-800-555-0199
    (
        re.compile(
            r"\b(?:1[-. ]?)?(?:\([2-9]\d{2}\)|[2-9]\d{2})[-. ][2-9]\d{2}[-. ]\d{4}\b"
        ),
        "phone_nanp",
    ),
    # UK National phone numbers: 020 7946 0958, 07911 123456, 01632 960001
    (
        re.compile(
            r"\b0[12378]\d{1,3}[\s.-]?\d{3,4}[\s.-]?\d{3,4}\b"
        ),
        "phone_uk_national",
    ),
    # Australian National numbers: 0412 345 678, 02 9876 5432
    (
        re.compile(
            r"\b0[23478]\d{1}[\s.-]?\d{4}[\s.-]?\d{4}\b"
        ),
        "phone_australia",
    ),
    # European National (France, Germany, Spain): 01 42 68 55 55, 06 12 34 56 78
    (
        re.compile(
            r"\b0[1-9](?:[\s.-]?\d{2}){4}\b"
        ),
        "phone_europe_national",
    ),
    # Middle East mobile (UAE, Saudi, Qatar): 050 123 4567, 055 123 4567
    (
        re.compile(
            r"\b05[0-9][\s.-]?\d{3}[\s.-]?\d{4}\b"
        ),
        "phone_middle_east",
    ),
    # Separated local/national phone numbers: (555) 234-5678, 98765-43210, 98765 43210
    (
        re.compile(
            r"(?:\(\d{2,4}\)[\s.-]?\d{3,4}[\s.-]?\d{3,5}|\b[6-9]\d{4}[\s.-]\d{5}\b|\b\d{4,5}[\s.-]\d{5,6}\b)\b"
        ),
        "phone_separated",
    ),
    # Standard 10-digit Indian / US without punctuation: 9876543210, 8005551234
    (
        re.compile(r"\b(?:[6-9]\d{9}|[2-9]\d{2}[2-9]\d{6})\b"),
        "phone_10digit",
    ),
]


# ============================================================
# CREDIT CARD  (candidates – must be Luhn-validated downstream)
# ============================================================
CREDIT_CARD_PATTERN: re.Pattern = re.compile(
    r"\b(?:\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{1,4}"
    r"|\d{4}[ -]?\d{6}[ -]?\d{4,5}"
    r"|\d{13,19})\b"
)

# ============================================================
# API KEY / ACCESS TOKEN
# ============================================================
# Each entry: (compiled_regex, detector_label, confidence)
API_KEY_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    # OpenAI API keys: sk-..., sk_..., sk-proj-..., sk-live-..., sk-test-..., sk_test_...
    (
        re.compile(r"\b(?:sk[_-](?:proj[_-]|live[_-]|test[_-])?[A-Za-z0-9_\-]{8,})\b"),
        "openai_api_key",
        0.99,
    ),
    # Google API Key: AIza... (typically 39 characters total)
    (
        re.compile(r"\bAIza[0-9A-Za-z_\-]{30,45}\b"),
        "google_api_key",
        0.99,
    ),
    # GitHub Tokens: ghp_..., github_pat_...
    (
        re.compile(r"\b(?:ghp_[0-9a-zA-Z]{36}|github_pat_[0-9a-zA-Z_]{22,})\b"),
        "github_pat",
        0.99,
    ),
    # AWS Access Key ID: AKIA...
    (
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "aws_access_key",
        0.98,
    ),
    # Generic Key/Secret assignment: api_key = "...", secret_token: '...'
    (
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret[_-]?key|secret[_-]?token|client[_-]?secret)"
            r"\s*[:=]\s*['\"]?([A-Za-z0-9_\-\.]{16,})['\"]?"
        ),
        "generic_key_assignment",
        0.95,
    ),
    # SendGrid API key: SG.xxx.yyy
    (
        re.compile(r"\bSG\.[A-Za-z0-9_\-]{22}\.[A-Za-z0-9_\-]{30,50}\b"),
        "sendgrid_api_key",
        0.99,
    ),
    # Anthropic API key: sk-ant-...
    (
        re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b"),
        "anthropic_api_key",
        0.99,
    ),
]

# JWT, OAuth, Bearer, Slack, and platform access tokens
ACCESS_TOKEN_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    (
        re.compile(
            r"\bey[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
        ),
        "jwt_token",
        0.97,
    ),
    # Slack tokens: xoxb-..., xoxp-...
    (
        re.compile(r"\bxox[baprs]-[A-Za-z0-9_\-]{10,}\b"),
        "slack_token",
        0.99,
    ),
    # GitLab / HuggingFace access tokens
    (
        re.compile(r"\bglpat-[A-Za-z0-9_\-]{16,}\b"),
        "gitlab_pat",
        0.99,
    ),
    (
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
        "hf_token",
        0.99,
    ),
    # Bearer tokens
    (
        re.compile(r"(?i)\bbearer\s+([A-Za-z0-9_\-\.=]{16,})\b"),
        "bearer_token",
        0.94,
    ),
    # Explicit access / auth / oauth / refresh token assignments
    (
        re.compile(
            r"(?i)\b(?:access[_-]?token|auth[_-]?token|oauth[_-]?token|refresh[_-]?token|session[_-]?token|id[_-]?token)"
            r"\s*[:=]\s*['\"]?([A-Za-z0-9_\-\.=]{14,})['\"]?"
        ),
        "access_token_assignment",
        0.95,
    ),
]

# ============================================================
# PASSWORD / CREDENTIAL
# ============================================================
PASSWORD_PATTERNS: List[Tuple[re.Pattern, str]] = [
    # password = "...", pwd: "...", psswrd: '...', pass: '...', passwrd: '...', p@ssword: '...'
    (
        re.compile(
            r"(?i)\b(?:pass(?:w(?:or)?d|wrd|code|phrase)?|p@ss(?:word)?|passwd|psswrd|pswrd|pswd|pass|pwd|userpass|pword)"
            r"\s*[:=]\s*['\"]?([^'\"\s\r\n,.;]{3,})['\"]?"
        ),
        "password_assignment",
    ),
    # "my password is ...", "psswrd is 98765432", "my psswrd is ...", "passwrd: ...", "secret was set to ..."
    (
        re.compile(
            r"(?i)\b(?:(?:my|the|user|acc|account|login|pipeline|build)\s+)?(?:login\s+)?(?:pass(?:w(?:or)?d|wrd|code|phrase)?|p@ss(?:word)?|passwd|psswrd|pswrd|pswd|pass|pwd|userpass|pword|secret)"
            r"\s+(?:(?:was\s+)?(?:set|configured|changed|reset)\s+(?:to|as)|\b(?:is|was|to)\b|[:=])\s*['\"]?"
            r"(?!(?:strong|weak|secure|insecure|valid|invalid|safe|unsafe|compromised|complexity|length|requirements|policy|rules|checker|hash|reset|change|generator|management|verification|rotation|strength|entropy|stronger|weaker|better|good|bad|token)\b)"
            r"([^'\"\s\r\n,.;]{3,})['\"]?"
        ),
        "password_natural_lang",
    ),
    # "pin is 1234", "pin: 1234", "my pin code is 4321", "pin for locker room is 9482"
    (
        re.compile(
            r"(?i)\b(?:(?:my|the|user|login|card|atm)\s+)?(?:pin(?:\s*code)?|passcode)"
            r"(?:\s+(?:for|to)\s+[^,;]+?)?\s*(?:is|was|=|:)\s*['\"]?([0-9]{4,8})['\"]?"
        ),
        "pin_natural_lang",
    ),
    # "credentials: username/password"
    (
        re.compile(
            r"(?i)\b(?:credentials?\s*[:=]\s*['\"]?([^'\"\s\r\n]+)['\"]?)"
        ),
        "credential_assignment",
    ),
    # password followed directly by secret value with space: "password RiverStone#9472", "password 1234", "credential token Jenk!nsBld#7719"
    (
        re.compile(
            r"(?i)\b(?:(?:my|the|user|acc|account|login)\s+)?(?:login\s+)?(?:pass(?:w(?:or)?d|wrd|code|phrase)?|p@ss(?:word)?|passwd|psswrd|pswrd|pswd|pass|pwd|userpass|pword|credential(?:\s+token)?)\s+"
            r"(?!(?:strong|weak|secure|insecure|valid|invalid|safe|unsafe|compromised|complexity|length|requirements|policy|rules|checker|hash|reset|change|generator|management|verification|rotation|strength|entropy|stronger|weaker|better|good|bad|should|must|will|would|can|could|is|was|are|were|has|have|had|and|or|not|with|for|from|that|this|which|to|in|at)\b)"
            r"([A-Za-z0-9!@#$%^&*()_+\-=\[\]{}|;:'\"/]{3,64})"
            r"(?=[.,;!?]?(?:\s|$))"
        ),
        "password_space_separated",
    ),
    # password comparison: "Compare Apple#123 and Mango#987 and tell me which password is stronger."
    (
        re.compile(
            r"(?i)\b(?:compare|check|between)(?:\s+passwords?)?\s+"
            r"([A-Za-z0-9!@#$%^&*()_+\-=\[\]{}|;:'\"/]{3,32})\s+"
            r"(?:and|or|vs|versus)\s+"
            r"([A-Za-z0-9!@#$%^&*()_+\-=\[\]{}|;:'\"/]{3,32})\s+"
            r".*?\b(?:which\s+(?:password|one)\s+is|passwords?\b)"
        ),
        "password_comparison",
    ),
]

# ============================================================
# BANK ACCOUNT / IBAN / SWIFT-BIC
# ============================================================
BANK_ACCOUNT_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    # IBAN: e.g. GB82 WEST 1234 5698 7654 32  (up to 34 alphanumeric + spaces)
    (
        re.compile(
            r"\b[A-Z]{2}\d{2}[\s-]?(?:[A-Z0-9]{4}[\s-]?){1,7}[A-Z0-9]{1,4}\b"
        ),
        "iban",
        0.90,
    ),
    # SWIFT / BIC: 8 or 11 alphanumeric characters (e.g. DEUTDEFF500)
    (
        re.compile(
            r"(?i)\b(?:swift(?:/bic)?|bic)\s*(?:is|was|[:\-#=])?\s*([A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)\b"
        ),
        "swift_bic",
        0.95,
    ),
    # Generic account number keyword trigger: customer account number is 1234567890, account no: 123456, acc no: 123456, act no: 123456, a/c no: 123456
    (
        re.compile(
            r"(?i)\b(?:"
            r"(?:(?:customer|client|user|bank|personal|savings|checking|current|holder|employee|my|his|her)?\s*)?"
            r"(?:account|accnt|acc)\s*(?:number|no\.?|num(?:ber)?|id|#)?\s*(?:is|was|[:\-#=])?\s*"
            r"|(?:(?:customer|client|user|bank|personal|savings|checking|current|holder|employee|my|his|her)?\s*)?"
            r"(?:a/c|act|ac)\s*(?:number|no\.?|num(?:ber)?|id|#)\s*(?:is|was|[:\-#=])?\s*"
            r"|(?:\b(?:bank\s+)?a/c\s*(?:is|was|[:\-#=])\s*)"
            r")(\d{6,20})\b"
        ),
        "account_number",
        0.95,
    ),
]

# ============================================================
# IP ADDRESS
# ============================================================
IP_ADDRESS_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    # IPv4
    (
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
        ),
        "ipv4",
        0.97,
    ),
    # IPv6 (canonical and compressed forms e.g. 2001:db8:85a3::8a2e:370:7334)
    (
        re.compile(
            r"(?i)\b(?:"
            r"(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}|"
            r"(?:[0-9a-fA-F]{1,4}:){1,6}:(?:[0-9a-fA-F]{1,4}:){0,5}[0-9a-fA-F]{1,4}|"
            r"(?:[0-9a-fA-F]{1,4}:){1,7}:|"
            r":(?::[0-9a-fA-F]{1,4}){1,7}|"
            r"::"
            r")\b"
        ),
        "ipv6",
        0.97,
    ),
]

# ============================================================
# MAC ADDRESS
# ============================================================
MAC_ADDRESS_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    # IEEE 802 MAC address: 6 pairs of hex digits separated by : or -
    (
        re.compile(
            r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b"
        ),
        "mac_address",
        0.99,
    ),
]

# ============================================================
# CONNECTION STRING / DATABASE CREDENTIAL URI
# ============================================================
CONNECTION_STRING_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    # RFC 3986 database / cache / broker URI (supports empty-username e.g. redis://:secret@host)
    (
        re.compile(
            r"\b(?:postgresql|postgres|mysql|mongodb|mongodb\+srv|redis|rediss|mssql|oracle|amqp|amqps|sqlite)://"
            r"(?:[^\s:@/]*:[^\s@/]+@)?[^\s/:]+(?::\d+)?(?:/[^\s?#]*)?(?:\?[^\s#]*)?",
            re.IGNORECASE,
        ),
        "connection_string",
        1.00,
    ),
    # ADO.NET / ODBC semicolon-delimited key-value DSN containing server/host and password
    (
        re.compile(
            r"(?i)\b(?:Server|Data\s+Source|Host)\s*=\s*[^\s;\n][^;\n]*;"
            r"(?:\s*[A-Za-z][A-Za-z0-9_ ]{0,24}=\s*[^;\n]*;)*"
            r"\s*(?:Password|Pwd)\s*=\s*[^\s;\n]+"
            r"(?:\s*;\s*[A-Za-z][A-Za-z0-9_ ]{0,24}=\s*[^;\n]+)*;?"
        ),
        "ado_net_dsn",
        0.99,
    ),
]

# ============================================================
# MEDICAL IDENTIFIERS (MRN, HEALTH INSURANCE ID)
# ============================================================
MEDICAL_RECORD_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    # Explicit prefix e.g. MRN-84729163, MRN_12345678, MED-381920
    (
        re.compile(r"\bMRN[-_ ][A-Za-z0-9]{6,16}(?:-[A-Za-z0-9]{1,8})?\b", re.IGNORECASE),
        "mrn_prefix",
        0.98,
    ),
    (
        re.compile(r"\bMED[-_](?=[A-Za-z0-9\-]{5,18}\b)(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b", re.IGNORECASE),
        "med_prefix",
        0.96,
    ),
    # Contextual introduction
    (
        re.compile(
            r"(?i)\b(?:medical\s+record\s+(?:number|no\.?|id|#)|mrn)\s*(?:is|as|[:\-#=])?\s*([A-Za-z0-9_\-]{6,20})\b"
        ),
        "mrn_contextual",
        0.95,
    ),
]

HEALTH_INSURANCE_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    # Explicit prefix e.g. HIN-72819456 or space-separated HIN 72819456
    (
        re.compile(r"\bHIN[-_ ][A-Za-z0-9]{6,16}(?:-[A-Za-z0-9]{1,8})?\b", re.IGNORECASE),
        "hin_prefix",
        0.98,
    ),
    # Hyphen/underscore health insurance prefixes requiring digits (supports suffix segments e.g. HIC-904821-B)
    (
        re.compile(r"\b(?:HIC|HI)[-_](?=[A-Za-z0-9\-]{4,18}\b)(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b", re.IGNORECASE),
        "hic_prefix",
        0.96,
    ),
    # Contextual introduction
    (
        re.compile(
            r"(?i)\b(?:(?:health|medical)\s+insurance(?:\s+(?:member|subscriber|policy))?\s*(?:id|number|no\.?|#)|insurance\s+(?:member|policy)\s*(?:id|number|no\.?|#))\s*(?:is|as|[:\-#=])?\s*([A-Za-z0-9_\-]*\d[A-Za-z0-9_\-]*)\b"
        ),
        "health_insurance_contextual",
        0.95,
    ),
]

# ============================================================
# GOVERNMENT ID PATTERNS (Passport, DL, National ID, Tax ID)
# ============================================================
GOVERNMENT_ID_PATTERNS: List[Tuple[re.Pattern, str, float, str]] = [
    # Passport contextual
    (
        re.compile(r"(?i)\bpassport(?:\s+(?:number|no\.?|#|id))?\s*(?:is|as|[:\-#=])?\s*([A-Za-z0-9\-]{7,15})\b"),
        "passport_contextual",
        0.98,
        "PASSPORT",
    ),
    # Driver license contextual
    (
        re.compile(r"(?i)\bdriver'?s?\s*licen[sc]e(?:\s+(?:number|no\.?|#))?\s*(?:is|as|[:\-#=])?\s*([A-Za-z0-9\-]{8,24})\b"),
        "driver_license_contextual",
        0.98,
        "DRIVER_LICENSE",
    ),
    # Indian Driving License: State code (DL, MH, KA, KL, TN, HR, etc.) + RTO/Year + digits
    (
        re.compile(
            r"(?i)\b(?:driving\s*licen[sc]e|dl(?:\s*no\.?)?)\s*(?:is|as|[:\-#=])?\s*([A-Za-z]{2}[-\s]?[0-9]{2}[-\s]?[0-9]{4}[-\s]?[0-9]{7})\b"
        ),
        "indian_dl_contextual",
        0.98,
        "DRIVER_LICENSE",
    ),
    # US SSN / National Insurance / Social Insurance contextual -> NATIONAL_ID
    (
        re.compile(
            r"(?i)\b(?:ssn|social\s+security(?:\s+(?:number|no\.?|#))?|national\s+insurance(?:\s+(?:number|no\.?|#))?|social\s+insurance(?:\s+(?:number|no\.?|#))?)\s*(?:is|as|[:\-#=])?\s*(\d{3}[-\s]?\d{2}[-\s]?\d{4}|(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9\-]{8,20})\b"
        ),
        "ssn_national_id_contextual",
        0.98,
        "NATIONAL_ID",
    ),
    # Aadhaar / National ID with aliases (adhr, adhar, aadhar, uidai, uid)
    (
        re.compile(
            r"(?i)\b(?:aad?ha?a?r|adhr|uidai|uid)(?:\s*(?:card|number|no\.?|id|#))?\s*(?:is|as|[:\-#=])?\s*([2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4})\b"
        ),
        "aadhaar_contextual",
        0.98,
        "NATIONAL_ID",
    ),
    # Spaced 12-digit Aadhaar format with explicit identity/ownership context (e.g. "my id: 4562 4562 7895", "identity card number 9876 5432 1098")
    (
        re.compile(
            r"(?i)\b(?:(?:my|his|her|client's|customer's|user's)\s+(?:id|identity|aadhaar|adhr|national\s+id)|(?:national\s+)?identity\s*card(?:\s*(?:number|no\.?|id|#))?|id\s*card(?:\s*(?:number|no\.?|id|#))?)\s*(?:is|as|[:\-#=])?\s*([2-9]\d{3}\s\d{4}\s\d{4})\b"
        ),
        "aadhaar_spaced_ownership",
        0.96,
        "NATIONAL_ID",
    ),
    # General National ID contextual
    (
        re.compile(r"(?i)\bnational\s*(?:identification|id)?(?:\s+(?:number|no\.?|#))?\s*(?:is|as|[:\-#=])?\s*([A-Za-z0-9\-]{8,24})\b"),
        "national_id_contextual",
        0.98,
        "NATIONAL_ID",
    ),
    # Voter ID / EPIC: 3 letters + 7 digits (e.g. WBD1234567, ABC1234567)
    (
        re.compile(
            r"(?i)\b(?:voter\s*id|epic(?:\s*card)?(?:\s*no\.?)?)\s*(?:is|as|[:\-#=])?\s*([A-Za-z]{3}[0-9]{7})\b"
        ),
        "voter_id_contextual",
        0.98,
        "NATIONAL_ID",
    ),
    # Indian PAN Card (Permanent Account Number): 5 uppercase letters + 4 digits + 1 letter
    (
        re.compile(
            r"(?i)\b(?:pan(?:\s*(?:card|number|no\.?|#))?|permanent\s+account\s+number)\s*(?:is|as|[:\-#=])?\s*([A-Za-z]{5}[0-9]{4}[A-Za-z])\b"
        ),
        "pan_contextual",
        0.99,
        "TAX_ID",
    ),
    # Direct PAN Card format with valid 4th status letter [PCHFATBLJG]
    (
        re.compile(r"\b([A-Z]{3}[PCHFATBLJG][A-Z][0-9]{4}[A-Z])\b"),
        "pan_direct",
        0.96,
        "TAX_ID",
    ),
    # Tax ID / SSN contextual
    (
        re.compile(r"(?i)\btax\s*(?:identification\s*)?(?:number|no\.?|#|id)\s*(?:is|as|[:\-#=])?\s*(\d{3}-\d{2}-\d{4}|\d{2}-\d{7}|(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9\-]{8,20})\b"),
        "tax_id_contextual",
        0.98,
        "TAX_ID",
    ),
]

# ============================================================
# USERNAME PATTERNS
# ============================================================
USERNAME_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    (
        re.compile(r"(?i)\busername\s*(?:is|as|[:\-#=]|\s)\s*([A-Za-z0-9_.-]{3,30})\b"),
        "username_contextual",
        0.95,
    ),
]

# ============================================================
# CONFIGURABLE ID PATTERNS (project-specific)
# ============================================================
# ============================================================
# PROJECT-SPECIFIC / STRUCTURED IDs
# ============================================================
ID_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    # ORDER_ID: explicit prefix format (e.g. ORD-12345, ORD-78291, ORDER-55123)
    (
        re.compile(r"\b(?:ORD|ORDER)[-_](?=[A-Za-z0-9]{3,16}\b)[A-Za-z0-9]*\d[A-Za-z0-9]*\b", re.IGNORECASE),
        "order_id",
        0.95,
    ),
    # ORDER_ID: keyword context trigger (e.g. "order #ORD-123456", "order ORD-78291")
    (
        re.compile(r"(?i)\border(?:\s+id|\s+#|no\.?|number)?\s*(?:is|as|[:\-#=])?\s*(ORD[-\s]?[A-Za-z0-9]{4,12})\b"),
        "order_id",
        0.92,
    ),
    # CUSTOMER_ID: explicit prefix format (e.g. CUST-10458, CUST-90812, CID-44918, CUSTOMER-1234)
    # Requires digits so hyphenated English words like "customer-support" cannot match
    (
        re.compile(r"\b(?:CUST|CUSTOMER|CID)[-_](?=[A-Za-z0-9]{3,16}\b)[A-Za-z0-9]*\d[A-Za-z0-9]*\b", re.IGNORECASE),
        "customer_id",
        0.95,
    ),
    # CUSTOMER_ID: keyword context trigger (e.g. "customer id: CUST-10458", "customer ID as 10458")
    (
        re.compile(r"(?i)\bcustomer(?:\s+id|_id|\s*#|\s*no\.?|\s+number|\s+code)\s*(?:is|as|[:\-#=])?\s*([A-Za-z0-9_\-]*\d[A-Za-z0-9_\-]*)\b"),
        "customer_id",
        0.90,
    ),
    # TICKET_ID: explicit prefix format (e.g. TKT-99182, TICKET-1042, SR-9912, INC-8821, CASE-44019, DOCK-99214, LIC-99120, CLM-1042, JIRA-201, OPS-309)
    (
        re.compile(r"\b(?:TKT|TICKET|SR|INC|CASE|DOCK|LIC|CLM|JIRA|OPS)[-_](?=[A-Za-z0-9]{3,16}\b)[A-Za-z0-9]*\d[A-Za-z0-9]*\b", re.IGNORECASE),
        "ticket_id",
        0.95,
    ),
    # TICKET_ID: keyword context trigger (e.g. "ticket #99182", "ticket id: TKT-99182")
    (
        re.compile(r"(?i)\bticket(?:\s+id|_id|\s*#|\s*no\.?|\s+number)?\s*(?:is|as|[:\-#=])?\s*([A-Za-z0-9_\-]*\d[A-Za-z0-9_\-]*)\b"),
        "ticket_id",
        0.90,
    ),
    # USER_ID: explicit prefix format (e.g. USER-5582, UID-9912, USR-1024)
    (
        re.compile(r"\b(?:USER|UID|USR)[-_](?=[A-Za-z0-9]{3,16}\b)[A-Za-z0-9]*\d[A-Za-z0-9]*\b", re.IGNORECASE),
        "user_id",
        0.95,
    ),
    # USER_ID: keyword context trigger e.g. "user id: U12345", "user id as usr_998"
    (
        re.compile(r"(?i)\buser(?:\s+id|_id|\s*#|\s*no\.?|\s+number|\s+code)\s*(?:is|as|[:\-#=])?\s*([A-Za-z0-9_\-]*\d[A-Za-z0-9_\-]*)\b"),
        "user_id",
        0.85,
    ),
]

# ============================================================
# PHYSICAL / POSTAL ADDRESS
# ============================================================
ADDRESS_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    # Full postal address with street number, street designator (supports lowercase street names when postal code is present), optional localities, and 5-6 digit PIN/postal code
    # e.g., "24 MG Road, Kochi, Kerala 682016" or "1590 alder creek blvd, duluth, mn 55802"
    (
        re.compile(
            r"(?<![-A-Za-z0-9/])\b\d{1,5}(?:[/-]\d{1,5})?[A-Za-z]?\s+"
            r"(?!\s*(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?|percent|px|mb|gb|ms)\b)"
            r"(?:[A-Za-z0-9\'-]+\s+){1,4}"
            r"(?i:(?:Road|Rd\.?|Street|St\.?|Avenue|Ave\.?|Lane|Ln\.?|Drive|Dr\.?|Boulevard|Blvd\.?|Terrace|Ter\.?|Parkway|Pkwy\.?|Court|Ct\.?|Ridge|Crossing|Xing\.?|Hollow|Circle|Cir\.?|Trail|Trl\.?|Loop|Plaza|Plz\.?|Square|Sq\.?|Highway|Hwy\.?|Crescent|Cres\.?|Marg|Nagar|Colony|Sector|Bazaar|Cross|Main|Way|Place))\b"
            r"(?:,\s*[A-Za-z0-9\s\'-]+){0,4}(?:,\s*|\s+)\b\d{5,6}(?:-\d{4})?\b",
        ),
        "address_with_postal_code",
        0.96,
    ),
    # Street address without postal code (e.g., "24 MG Road", "221B Baker Street")
    (
        re.compile(
            r"(?<![-A-Za-z0-9/])\b\d{1,5}(?:[/-]\d{1,5})?[A-Za-z]?\s+"
            r"(?:(?:(?![a-z])[A-Za-z0-9\'-]+|\d+(?:st|nd|rd|th)?)\s+){1,4}"
            r"(?:Road|Rd\.?|Street|St\.?|Avenue|Ave\.?|Lane|Ln\.?|Drive|Dr\.?|Boulevard|Blvd\.?|Terrace|Ter\.?|Parkway|Pkwy\.?|Court|Ct\.?|Ridge|Crossing|Xing\.?|Circle|Cir\.?|Trail|Trl\.?|Plaza|Plz\.?|Highway|Hwy\.?|Marg|Nagar|Colony|Sector|Bazaar|Cross|Main|Way|Place)\b",
        ),
        "street_address",
        0.90,
    ),
]

# ============================================================
# DATE PATTERNS  (kept for regex_detector fallback)
# ============================================================
DATE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    # ISO-like YYYY-MM-DD or YYYY/MM/DD
    (
        re.compile(r"\b(?:19|20)\d{2}[-/](?:0[1-9]|1[0-2])[-/](?:0[1-9]|[12]\d|3[01])\b"),
        "date_iso",
    ),
    # DD-MM-YYYY or DD/MM/YYYY
    (
        re.compile(r"\b(?:0[1-9]|[12]\d|3[01])[-/.](?:0[1-9]|1[0-2])[-/.](?:19|20)\d{2}\b"),
        "date_dmy",
    ),
    # Month DD, YYYY  or  DD Month YYYY
    (
        re.compile(
            r"\b(?:January|February|March|April|May|June|July|August|September|"
            r"October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
            r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,)?\s+(?:19|20)\d{2}\b",
            re.IGNORECASE,
        ),
        "date_month_dd_yyyy",
    ),
    (
        re.compile(
            r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|"
            r"July|August|September|October|November|December|"
            r"Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(?:,)?\s+(?:19|20)\d{2}\b",
            re.IGNORECASE,
        ),
        "date_dd_month_yyyy",
    ),
]


# ============================================================
# PRESIDIO → PROMPTSHIELD ENTITY TYPE MAPPING
# ============================================================
# Maps Presidio's canonical entity type strings to PromptShield EntityType values.
# Any Presidio type NOT in this dict is silently ignored (not treated as an error).
PRESIDIO_ENTITY_MAPPING: Dict[str, str] = {
    "EMAIL_ADDRESS":    "EMAIL",
    "PHONE_NUMBER":     "PHONE",
    "CREDIT_CARD":      "CREDIT_CARD",
    "CRYPTO":           "API_KEY",           # Crypto wallet addresses → API_KEY category
    "IP_ADDRESS":       "IP_ADDRESS",
    "IBAN_CODE":        "BANK_ACCOUNT",
    "PERSON":           "PERSON",
    "LOCATION":         "LOCATION",
    "DATE_TIME":        "DATE",
    "NRP":              "PERSON",            # Nationality, religion, political group → broad PERSON
    "MEDICAL_LICENSE":  "MEDICAL_RECORD",    # Practitioner/DEA medical license → medical record identifier
    "US_SSN":           "NATIONAL_ID",
    "US_DRIVER_LICENSE": "DRIVER_LICENSE",
    "US_PASSPORT":      "PASSPORT",
    "US_BANK_NUMBER":   "BANK_ACCOUNT",
    "ORGANIZATION":     "ORGANIZATION",
    "CUSTOMER_ID":      "CUSTOMER_ID",
    "ORDER_ID":         "ORDER_ID",
    "TICKET_ID":        "TICKET_ID",
}

# Presidio entity strings to request from the analyzer engine
# Note: ORGANIZATION is excluded — Presidio 2.x does not ship an 'en' ORGANIZATION
# recognizer by default and emits a noisy warning; spaCy covers ORG via NER.
PRESIDIO_REQUESTED_ENTITIES: List[str] = [
    e for e in PRESIDIO_ENTITY_MAPPING.keys() if e != "ORGANIZATION"
]


# ============================================================
# SPACY LABEL → PROMPTSHIELD ENTITY TYPE MAPPING
# ============================================================
SPACY_ENTITY_MAPPING: Dict[str, Optional[str]] = {
    "PERSON":   "PERSON",
    "ORG":      "ORGANIZATION",
    "GPE":      "LOCATION",        # Geo-political entity (country, city, state)
    "LOC":      "LOCATION",        # Non-GPE locations (mountain, water, etc.)
    "DATE":     "DATE",
    "NORP":     None,              # Nationalities / religious groups are NOT personal identifiers
}


# ============================================================
# GLINER CONFIGURATION & ENTITY MAPPING (Deep Neural NER - GLiNER v1 / Research)
# ============================================================
GLINER_MODEL_NAME: str = "urchade/gliner_small-v2.1"
GLINER_DEFAULT_LABELS: List[str] = [
    "person",
    "organization",
    "location",
    "password",
    "username",
]
GLINER_ENTITY_MAPPING: Dict[str, str] = {
    "person":           "PERSON",
    "organization":     "ORGANIZATION",
    "company":          "ORGANIZATION",
    "location":         "LOCATION",
    "city":             "LOCATION",
    "country":          "LOCATION",
    "password":         "PASSWORD",
    "passcode":         "PASSWORD",
    "pin":              "PASSWORD",
    "username":         "USER_ID",
    "email":            "EMAIL",
    "phone number":     "PHONE",
    "credit card":      "CREDIT_CARD",
    "bank account":     "BANK_ACCOUNT",
    "date":             "DATE",
}


# ============================================================
# GLINER2 CONFIGURATION & ENTITY MAPPING (Production GLiNER2-PII)
# ============================================================
GLINER2_MODEL_NAME: str = "fastino/gliner2-privacy-filter-PII-multi"
GLINER2_DEFAULT_THRESHOLD: float = 0.50

# Full 42-label GLiNER2-PII taxonomy
GLINER2_PII_LABELS: List[str] = [
    # PERSON / NAMES & ORGANIZATIONS
    "person",
    "full_name",
    "first_name",
    "middle_name",
    "last_name",
    "date_of_birth",
    "organization",
    # CONTACT / ADDRESS
    "email",
    "phone_number",
    "address",
    "street_address",
    "city",
    "state_or_region",
    "postal_code",
    "country",
    # GOVERNMENT / TAX IDs
    "government_id",
    "national_id_number",
    "passport_number",
    "drivers_license_number",
    "license_number",
    "tax_id",
    "tax_number",
    # BANKING / PAYMENT
    "bank_account",
    "account_number",
    "routing_number",
    "iban",
    "payment_card",
    "card_number",
    "card_expiry",
    "card_cvv",
    # DIGITAL IDENTITY
    "username",
    "ip_address",
    "account_id",
    "sensitive_account_id",
    # SECRETS / CREDENTIALS
    "password",
    "secret",
    "api_key",
    "access_token",
    "recovery_code",
    # SENSITIVE DATES
    "sensitive_date",
    "document_date",
    "expiration_date",
    "transaction_date",
]

# Centralized canonical mapping: GLiNER2 native label → PromptShield canonical EntityType
GLINER2_ENTITY_MAPPING: Dict[str, str] = {
    # PERSON / NAMES
    "person":                   "PERSON",
    "full_name":                "PERSON",
    "first_name":               "PERSON",
    "middle_name":              "PERSON",
    "last_name":                "PERSON",
    "date_of_birth":            "DOB",
    "organization":             "ORGANIZATION",
    # CONTACT / ADDRESS
    "email":                    "EMAIL",
    "phone_number":             "PHONE",
    "address":                  "ADDRESS",
    "street_address":           "ADDRESS",
    "city":                     "LOCATION",
    "state_or_region":          "LOCATION",
    "postal_code":              "LOCATION",
    "country":                  "LOCATION",
    # GOVERNMENT / TAX IDs
    "government_id":            "NATIONAL_ID",
    "national_id_number":       "NATIONAL_ID",
    "passport_number":          "PASSPORT",
    "drivers_license_number":   "DRIVER_LICENSE",
    "license_number":           "DRIVER_LICENSE",
    "tax_id":                   "TAX_ID",
    "tax_number":               "TAX_ID",
    # BANKING / PAYMENT
    "bank_account":             "BANK_ACCOUNT",
    "account_number":           "BANK_ACCOUNT",
    "routing_number":           "BANK_ACCOUNT",
    "iban":                     "BANK_ACCOUNT",
    "payment_card":             "CREDIT_CARD",
    "card_number":              "CREDIT_CARD",
    "card_expiry":              "DATE",
    "card_cvv":                 "PASSWORD",
    # DIGITAL IDENTITY & NETWORK
    "username":                 "USERNAME",
    "ip_address":               "IP_ADDRESS",
    "mac_address":              "MAC_ADDRESS",
    "account_id":               "USER_ID",
    "sensitive_account_id":     "USER_ID",
    # SECRETS / CREDENTIALS
    "password":                 "PASSWORD",
    "secret":                   "API_KEY",
    "api_key":                  "API_KEY",
    "access_token":             "ACCESS_TOKEN",
    "recovery_code":            "RECOVERY_CODE",
    "connection_string":        "CONNECTION_STRING",
    "database_uri":             "CONNECTION_STRING",
    # MEDICAL & HEALTHCARE
    "medical_record":           "MEDICAL_RECORD",
    "medical_id":               "MEDICAL_RECORD",
    "health_insurance_id":      "HEALTH_INSURANCE_ID",
    "health_insurance":         "HEALTH_INSURANCE_ID",
    # SENSITIVE DATES
    "sensitive_date":           "DATE",
    "document_date":            "DATE",
    "expiration_date":          "DATE",
    "transaction_date":         "DATE",
}


# ============================================================
# CONFLICT RESOLUTION — ENTITY TYPE PRIORITY
# ============================================================
# Higher number = higher priority when resolving overlapping spans.
# Structured / credential detections beat generic NER.
ENTITY_TYPE_PRIORITY: Dict[str, int] = {
    "CONNECTION_STRING": 11, # Full credential URI subsumes nested emails/passwords/hosts
    "API_KEY":          10,
    "ACCESS_TOKEN":     10,
    "RECOVERY_CODE":    10,
    "PASSWORD":         10,  # Top-tier credential: deterministic regex password beats generic neural 'secret'
    "CREDIT_CARD":       9,
    "NATIONAL_ID":       8,
    "PASSPORT":          8,
    "DRIVER_LICENSE":    8,
    "TAX_ID":            8,
    "MEDICAL_RECORD":    8,
    "HEALTH_INSURANCE_ID": 8,
    "EMAIL":             7,
    "MAC_ADDRESS":       7,
    "PHONE":             6,
    "BANK_ACCOUNT":      6,
    "IP_ADDRESS":        6,
    "ORDER_ID":          6,
    "CUSTOMER_ID":       6,
    "TICKET_ID":         6,
    "USER_ID":           5,
    "USERNAME":          5,
    "DOB":               5,
    "ADDRESS":           5,  # Higher than individual LOCATION so full address subsumes nested city/state
    "PII_OTHER":         5,
    "DATE":              4,
    "PERSON":            3,
    "ORGANIZATION":      3,
    "LOCATION":          2,
}

# SOURCE priority when entity types are the same but sources differ.
# Higher = preferred on exact-span merging.
SOURCE_PRIORITY: Dict[str, int] = {
    "regex":            5,    # deterministic, explicit format pattern
    "luhn_credit_card": 5,
    "gliner2":          4,    # deep neural GLiNER2-PII privacy model
    "gliner2_pii":      4,    # synonym/alias for gliner2 source
    "presidio":         4,    # ML-backed, well-trained
    "gliner":           4,    # legacy GLiNER v1 (evaluation only)
    "spacy":            3,    # pretrained statistical NER
    "heuristic_ner":    2,    # built-in gazetteer / pattern fallback
}


# ============================================================
# CONFIDENCE BASELINES
# ============================================================
# Reference values — actual detector modules may override these.
CONFIDENCE_BASELINES: Dict[str, float] = {
    "regex_email":          0.98,
    "regex_phone":          0.92,
    "luhn_credit_card":     0.96,
    "regex_api_key":        0.99,  # varies by sub-pattern; see API_KEY_PATTERNS
    "regex_password":       0.92,
    "regex_connection_string": 0.99,
    "regex_mac":            0.98,
    "regex_medical_record": 0.95,
    "regex_health_insurance": 0.95,
    "regex_bank_account":   0.88,
    "regex_ip":             0.97,
    "regex_id":             0.90,
    "regex_ticket_id":      0.95,
    "regex_address":        0.95,
    "regex_date":           0.90,
    "presidio":             None,  # Presidio provides per-entity scores; use as-is
    "gliner2":              0.90,  # GLiNER2-PII baseline confidence
    "gliner2_pii":          0.90,
    "gliner":               0.88,  # GLiNER v1 legacy baseline
    "spacy_ner":            0.85,
    "heuristic_ner":        0.88,
}

