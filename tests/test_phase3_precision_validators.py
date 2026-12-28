"""
PromptShield AI — Phase 3 General Structural & POS Precision Tests
===================================================================
Verifies that clean technical artifacts, numeric distractors, versions,
resolutions, HTTP/RFC codes, and isolated calendar months are rejected via
general mathematical/format/POS invariants while real sensitive PII recall
remains intact.
"""

import unittest

from backend.core import PromptShieldCore
from backend.entity_validators import (
    validate_credit_card,
    validate_ip_address,
    validate_organization,
    validate_password,
    validate_phone,
)
from backend.models import EntityType


class TestPhase3PrecisionValidators(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.core = PromptShieldCore(use_spacy=True)

    def test_clean_technical_and_semantic_distractors_yield_zero_false_positives(self):
        clean_prompts = [
            "Explain how release v2.0.1 improves compression throughput without extra memory.",
            "Compare compiler throughput between toolchain 16.0.4 and 17.1.0 in WebAssembly.",
            "Explain how patch 10.2.15 resolves circular buffer wraparound in streaming decoders.",
            "Compare latency budget 61ms vs 303ms for scheduling pipelines in July.",
            "Should a recipe calling for 5 fresh apples use honeycrisp or granny smith in May?",
            "Why does floating-point arithmetic produce 0.30000000000000004 when adding 0.1 + 0.2?",
            "Observability metrics show p99_latency_ms=184 and credential_cache_misses=0 over the last hour.",
            "Verify responsive layout breakpoints at 1920x1080 and 1280x720 for dense data grids.",
            "Convert aspect ratio 16:9 to pixel coordinates for a 3840 by 2160 canvas.",
            "Explain why empty bearer headers yield HTTP 401 instead of HTTP 404 on REST gateways.",
            "Check RFC 9110 section 15.5 on idempotent retry semantics for status codes 408 and 429.",
            "Unix epoch timestamp 1715024400 corresponds to a batch compaction marker of 481,920 rows.",
            "Why is Argon2id recommended over plain SHA-256 when storing hashed user credentials?",
            "A mark of clean architecture is keeping IO adapters strictly separate from pure domain rules.",
            "Grant a 14-day grace period before expiring archived analytics snapshots in production.",
        ]
        for prompt in clean_prompts:
            dets = self.core.detector.detect(prompt)
            self.assertEqual(
                [(e.entity_type.value, e.text) for e in dets],
                [],
                f"Expected 0 FPs on clean prompt: {prompt}",
            )

    def test_real_sensitive_pii_and_short_pin_still_recalled(self):
        cases = [
            ("My PIN password is 9087.", (EntityType.PASSWORD,), "9087"),
            ("Call me back at 9845124523 today.", (EntityType.PHONE,), "9845124523"),
            ("Born in May and celebrating anniversary soon.", (EntityType.DATE, EntityType.DOB), "May"),
            ("Scheduled release audit is May 15, 2026.", (EntityType.DATE,), "May 15, 2026"),
            ("Card number 4111 1111 1111 1111 expired.", (EntityType.CREDIT_CARD,), "4111 1111 1111 1111"),
            ("Connect IPv4 10.20.30.40 and IPv6 2001:0db8:85a3:0000:0000:8a2e:0370:7334.", (EntityType.IP_ADDRESS,), "10.20.30.40"),
            ("hey can u forward invoice ORD-918273 for lorenzo bellini email l.bellini@boreal.example", (EntityType.PERSON,), "lorenzo bellini"),
            ("HTTP 401 for api_key=sk-proj-rMkEy4XhKPfJLScFJAwoAdju7VrJ", (EntityType.API_KEY,), "sk-proj-rMkEy4XhKPfJLScFJAwoAdju7VrJ"),
            ("Developer leaked token ghp_aVwBV2UFKrMM0SUVMvljluiw9eQiZfj3JAGR on host.", (EntityType.API_KEY, EntityType.ACCESS_TOKEN), "ghp_aVwBV2UFKrMM0SUVMvljluiw9eQiZfj3JAGR"),
        ]
        for prompt, exp_types, exp_sub in cases:
            dets = self.core.detector.detect(prompt)
            self.assertTrue(
                any(e.entity_type in exp_types and exp_sub in e.text for e in dets),
                f"Missed expected {[t.value for t in exp_types]} ({exp_sub}) in: {prompt} | got={[(e.entity_type.value, e.text) for e in dets]}",
            )

    def test_direct_validator_invariants(self):
        self.assertFalse(validate_ip_address("16.0.4"))
        self.assertTrue(validate_ip_address("192.168.1.25/24"))
        self.assertFalse(validate_credit_card("0.30000000000000004")[0])
        self.assertTrue(validate_credit_card("4532-0151-1283-0366")[0])
        self.assertFalse(validate_password("1920x1080", source="gliner2"))
        self.assertFalse(validate_organization("303ms", source="spacy"))
        self.assertFalse(validate_phone("1715024400", prompt="Unix epoch timestamp 1715024400 rows", start=21))


if __name__ == "__main__":
    unittest.main()

