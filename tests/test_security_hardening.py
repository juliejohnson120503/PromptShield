"""
PromptShield AI — Security Hardening & Vulnerability Verification Test Suite.

Verifies:
- CORS & unauthorized-origin rejection
- DNS rebinding / Host header protection
- Cross-site no-cors / Sec-Fetch-Site protection
- Optional API key enforcement and production mode hardening
- Input validation, payload size bounds, SQLi/XSS string resilience
- Error message redaction (no sensitive exception leakage)
- Restoration session isolation & no cross-session fallback
- MappingStore encryption at rest, TTL expiration, and max session eviction
- No raw PII in backend logs & no API key in Gemini URL query string
- Browser extension Manifest V3 least-privilege & static security checks
"""

import json
import logging
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient

from backend.api.app import app, create_app
from backend.api.service import PromptShieldService
from backend.mapping_store import MappingStore
from backend.models import DetectedEntity, EntityType, RoleCategory, TaskType
from backend.policy_engine import PolicyDecision, PolicyEngine, PolicyReport, EntityPolicyResult, RiskLevel
from backend.semantic_masker import SemanticMasker, filter_approved_entity_ids
from backend.context_analyzer import ContextAnalyzer, check_entity_directives, extract_linguistic_directives
from backend.restoration import ResponseRestorer
from backend.llm_provider import GeminiProvider


class TestLocalhostAndCORSProtection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        svc = PromptShieldService()
        _ = svc.shield
        cls.client = TestClient(app)

    def test_untrusted_origin_rejected(self):
        res = self.client.post(
            "/analyze",
            json={"prompt": "Hello world"},
            headers={"Origin": "https://evil.com"},
        )
        self.assertEqual(res.status_code, 403)
        self.assertNotIn("access-control-allow-origin", {k.lower() for k in res.headers.keys()})

    def test_null_origin_rejected(self):
        res = self.client.post(
            "/sanitize",
            json={"prompt": "My email is a@b.com"},
            headers={"Origin": "null"},
        )
        self.assertEqual(res.status_code, 403)

    def test_cross_site_fetch_metadata_rejected(self):
        res = self.client.post(
            "/analyze",
            json={"prompt": "Hello world"},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(res.status_code, 403)

    def test_trusted_extension_origin_allowed(self):
        ext_origin = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
        res = self.client.get("/health", headers={"Origin": ext_origin})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("access-control-allow-origin"), ext_origin)

    def test_cors_preflight_blocks_evil_origin(self):
        res = self.client.options(
            "/analyze",
            headers={
                "Origin": "https://evil.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        self.assertIn(res.status_code, (400, 403))
        self.assertNotEqual(res.headers.get("access-control-allow-origin"), "https://evil.com")
        self.assertNotEqual(res.headers.get("access-control-allow-origin"), "*")

    def test_dns_rebinding_host_header_blocked(self):
        res = self.client.get("/health", headers={"Host": "evil.attacker.com:8000"})
        self.assertEqual(res.status_code, 400)

    def test_security_response_headers_present(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(res.headers.get("x-frame-options"), "DENY")
        self.assertEqual(res.headers.get("referrer-policy"), "no-referrer")
        self.assertIn("no-store", res.headers.get("cache-control", ""))


class TestAuthAndProductionMode(unittest.TestCase):
    def test_api_key_enforcement_when_configured(self):
        with patch.dict(os.environ, {"PROMPTSHIELD_API_KEY": "super-secret-token-123"}):
            secured_app = create_app()
            client = TestClient(secured_app)

            # Health remains open
            self.assertEqual(client.get("/health").status_code, 200)

            # Missing key rejected
            self.assertEqual(client.post("/analyze", json={"prompt": "hi"}).status_code, 401)
            # Wrong key rejected
            self.assertEqual(
                client.post(
                    "/analyze",
                    json={"prompt": "hi"},
                    headers={"X-PromptShield-Key": "wrong"},
                ).status_code,
                401,
            )
            # Correct X-PromptShield-Key accepted
            self.assertEqual(
                client.post(
                    "/analyze",
                    json={"prompt": "Hello world"},
                    headers={"X-PromptShield-Key": "super-secret-token-123"},
                ).status_code,
                200,
            )
            # Correct Bearer accepted
            self.assertEqual(
                client.post(
                    "/analyze",
                    json={"prompt": "Hello world"},
                    headers={"Authorization": "Bearer super-secret-token-123"},
                ).status_code,
                200,
            )

    def test_production_mode_disables_docs_and_blocks_cred_bypass(self):
        with patch.dict(os.environ, {"PROMPTSHIELD_ENV": "production"}):
            prod_app = create_app()
            client = TestClient(prod_app)

            self.assertEqual(client.get("/docs").status_code, 404)
            self.assertEqual(client.get("/openapi.json").status_code, 404)

            # Sanitize a prompt containing a password
            san = client.post(
                "/sanitize",
                json={"prompt": "My password is SecretPass#99!"},
            )
            self.assertEqual(san.status_code, 200)
            sid = san.json()["session_id"]

            # Even with allow_all_restoration=True, production mode blocks credential restoration
            rest = client.post(
                "/restore",
                json={
                    "llm_response": "Your password is <PASSWORD_1>",
                    "session_id": sid,
                    "allow_all_restoration": True,
                },
            )
            self.assertEqual(rest.status_code, 200)
            self.assertNotIn("SecretPass#99!", rest.json()["restored_response"])


class TestInputValidationAndErrorRedaction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_oversized_prompt_rejected(self):
        res = self.client.post("/analyze", json={"prompt": "A" * 100_005})
        self.assertEqual(res.status_code, 422)

    def test_oversized_content_length_rejected(self):
        res = self.client.post(
            "/analyze",
            content=b'{"prompt":"hello"}',
            headers={"Content-Type": "application/json", "Content-Length": "5000000"},
        )
        self.assertEqual(res.status_code, 413)

    def test_invalid_security_level_rejected(self):
        res = self.client.post(
            "/analyze",
            json={"prompt": "Hello world", "security_level": "<script>alert(1)</script>"},
        )
        self.assertEqual(res.status_code, 422)

    def test_invalid_llm_provider_rejected(self):
        res = self.client.post(
            "/process",
            json={"prompt": "Hello world", "llm_provider": "../../etc/passwd"},
        )
        self.assertEqual(res.status_code, 422)

    def test_invalid_session_id_rejected(self):
        for bad_sid in ["../secret", "   ", "sess<script>", "a" * 200]:
            res = self.client.post(
                "/restore",
                json={"llm_response": "Hi <EMAIL_1>", "session_id": bad_sid},
            )
            self.assertEqual(res.status_code, 422, f"Expected 422 for session_id={bad_sid!r}")

    def test_sqli_and_xss_strings_in_prompt_do_not_crash(self):
        payload = "Email test@example.com; ' OR 1=1; DROP TABLE users; -- <img src=x onerror=alert(1)>"
        res = self.client.post("/sanitize", json={"prompt": payload})
        self.assertEqual(res.status_code, 200)
        self.assertNotIn("test@example.com", res.json()["sanitized_prompt"])

    def test_internal_exception_details_not_leaked(self):
        with patch.object(
            PromptShieldService,
            "analyze_prompt",
            side_effect=RuntimeError("INTERNAL_SECRET_KEY=/var/secrets/db.key"),
        ):
            res = self.client.post("/analyze", json={"prompt": "Hello world"})
            self.assertEqual(res.status_code, 500)
            self.assertNotIn("INTERNAL_SECRET_KEY", res.text)
            self.assertNotIn("/var/secrets", res.text)


class TestSessionIsolationAndMappingEncryption(unittest.TestCase):
    def test_restorer_denies_missing_session_id_without_fallback(self):
        store = MappingStore(persist=False)
        store.register_mapping("victim-session", "<EMAIL_1>", "victim@example.com", EntityType.EMAIL)
        restorer = ResponseRestorer(mapping_store=store)

        res = restorer.restore("Send to <EMAIL_1>", session_id=None)
        self.assertNotIn("victim@example.com", res.restored_text)
        self.assertEqual(res.restored_text, "Send to <EMAIL_1>")

    def test_mapping_store_encrypts_at_rest_and_reloads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            enc_path = Path(tmpdir) / ".session_mappings.enc"
            store1 = MappingStore(persist=True, mappings_file=enc_path)
            store1.store_mapping(
                session_id="sec-sess-1",
                placeholder="<EMAIL_1>",
                raw_value="topsecret.user@example.com",
                entity_type=EntityType.EMAIL,
            )
            store1.store_mapping(
                session_id="sec-sess-1",
                placeholder="<PASSWORD_1>",
                raw_value="MyUltraSecretPass!99",
                entity_type=EntityType.PASSWORD,
            )

            self.assertTrue(enc_path.exists())
            raw_disk = enc_path.read_text(encoding="utf-8")
            self.assertNotIn("topsecret.user@example.com", raw_disk)
            self.assertNotIn("MyUltraSecretPass!99", raw_disk)

            # Reload from encrypted disk file
            store2 = MappingStore(persist=True, mappings_file=enc_path)
            self.assertEqual(store2.get_raw_value("sec-sess-1", "<EMAIL_1>"), "topsecret.user@example.com")
            self.assertEqual(store2.get_raw_value("sec-sess-1", "<PASSWORD_1>"), "MyUltraSecretPass!99")

    def test_mapping_store_ttl_expiration(self):
        store = MappingStore(persist=False, ttl_seconds=1)
        store.store_mapping("exp-sess", "<PERSON_1>", "Alice", EntityType.PERSON)
        self.assertEqual(store.get_raw_value("exp-sess", "<PERSON_1>"), "Alice")

        # Simulate elapsed TTL
        store._session_timestamps["exp-sess"] = time.time() - 10
        self.assertIsNone(store.get_raw_value("exp-sess", "<PERSON_1>"))
        self.assertEqual(store.get_mappings("exp-sess"), {})
        self.assertEqual(store.session_count(), 0)

    def test_mapping_store_max_sessions_eviction(self):
        store = MappingStore(persist=False, ttl_seconds=3600, max_sessions=2)
        now = time.time()
        store.store_mapping("s1", "<PERSON_1>", "One", EntityType.PERSON)
        store._session_timestamps["s1"] = now - 30.0
        store.store_mapping("s2", "<PERSON_1>", "Two", EntityType.PERSON)
        store._session_timestamps["s2"] = now - 20.0
        store.store_mapping("s3", "<PERSON_1>", "Three", EntityType.PERSON)

        self.assertEqual(store.session_count(), 2)
        self.assertIsNone(store.get_raw_value("s1", "<PERSON_1>"))
        self.assertEqual(store.get_raw_value("s2", "<PERSON_1>"), "Two")
        self.assertEqual(store.get_raw_value("s3", "<PERSON_1>"), "Three")


class TestPrivacyLogsAndProviderHardening(unittest.TestCase):
    def test_semantic_masker_logs_do_not_expose_raw_pii(self):
        masker = SemanticMasker(mapping_store=MappingStore(persist=False))
        prompt = "My secret email is sensitive.person@corp.com"
        ep_bad_span = EntityPolicyResult(
            entity_text="sensitive.person@corp.com",
            entity_type=EntityType.EMAIL,
            role_category=RoleCategory.PERSONAL_IDENTIFIER,
            is_first_party=True,
            is_public_knowledge=False,
            is_task_relevant=False,
            risk_score=0.9,
            risk_level=RiskLevel.HIGH,
            risk_factors=["personal"],
            decision=PolicyDecision.MASK,
            reason="mask",
            start=-1,
            end=-1,
            normalized_value="sensitive.person@corp.com",
        )
        report = PolicyReport(
            prompt=prompt,
            task_type="GENERAL_QA",
            task_confidence=0.9,
            entity_policies=[ep_bad_span],
        )
        with self.assertLogs("backend.semantic_masker", level=logging.DEBUG) as cm:
            masker.mask(prompt, report)
        joined_logs = "\n".join(cm.output)
        self.assertNotIn("sensitive.person@corp.com", joined_logs)

    def test_gemini_provider_uses_header_not_query_param(self):
        provider = GeminiProvider(api_key="AIzaDummyKeyForTestOnly1234567890")
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}}]
        }
        with patch("requests.post", return_value=mock_resp) as mock_post:
            out = provider.generate("Hello")
            self.assertEqual(out, "ok")
            called_url = mock_post.call_args.args[0]
            called_headers = mock_post.call_args.kwargs["headers"]
            self.assertNotIn("key=", called_url)
            self.assertNotIn("AIzaDummyKeyForTestOnly1234567890", called_url)
            self.assertEqual(called_headers.get("x-goog-api-key"), "AIzaDummyKeyForTestOnly1234567890")


class TestExtensionSecurityConfiguration(unittest.TestCase):
    def test_manifest_least_privilege(self):
        manifest_path = Path("extension/manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        host_perms = manifest.get("host_permissions", [])
        self.assertNotIn("<all_urls>", host_perms)
        self.assertNotIn("http://*/*", host_perms)
        self.assertNotIn("https://*/*", host_perms)

        for cs in manifest.get("content_scripts", []):
            matches = cs.get("matches", [])
            self.assertNotIn("<all_urls>", matches)
            self.assertNotIn("http://*/*", matches)
            self.assertNotIn("https://*/*", matches)

        self.assertNotIn("web_accessible_resources", manifest)

    def test_extension_scripts_no_cross_site_session_or_pii_console_log(self):
        sw_text = Path("extension/background/service_worker.js").read_text(encoding="utf-8")
        cs_text = Path("extension/content/content.js").read_text(encoding="utf-8")

        self.assertIn("sender.id !== chrome.runtime.id", sw_text)
        self.assertIn("isExtensionPageSender", sw_text)
        self.assertIn("getSessionForScope", sw_text)
        self.assertNotIn("lastSessionId: data.session_id", sw_text)

        self.assertNotIn("chrome.storage.local.get([\"lastSessionId\"]", cs_text)
        self.assertNotRegex(cs_text, r"console\.\w+\([^)]*restoredMap")
        self.assertIn("buildHighlightedPromptHtml", cs_text)
        self.assertIn("CONNECTION_STRING", cs_text)
        self.assertIn("RECOVERY_CODE", cs_text)


class TestV01MandatoryCredentialMasking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        svc = PromptShieldService()
        _ = svc.shield
        cls.client = TestClient(app)

    def test_api_approved_password_remains_masked(self):
        secret = "DbMasterPass!99"
        res = self.client.post(
            "/sanitize",
            json={
                "prompt": f"My password is {secret}. Explain cloud computing.",
                "approved_entity_ids": [f"PASSWORD:{secret}", secret],
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertNotIn(secret, res.json()["sanitized_prompt"])
        self.assertIn("<PASSWORD_1>", res.json()["sanitized_prompt"])

    def test_api_approved_api_key_remains_masked(self):
        key = "sk-live-abc1234567890def12345678"
        res = self.client.post(
            "/sanitize",
            json={
                "prompt": f"Use API key {key} to query the service.",
                "approved_entity_ids": [f"API_KEY:{key}", key],
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertNotIn(key, res.json()["sanitized_prompt"])

    def test_api_approved_connection_string_remains_masked(self):
        conn = "postgresql://admin:SuperSecret@db.internal:5432/prod"
        res = self.client.post(
            "/sanitize",
            json={
                "prompt": f"Connect to {conn} and explain SQL.",
                "approved_entity_ids": [f"CONNECTION_STRING:{conn}", conn],
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertNotIn("SuperSecret", res.json()["sanitized_prompt"])
        self.assertNotIn(conn, res.json()["sanitized_prompt"])

    def test_semantic_masker_blocks_approved_recovery_code_and_credentials(self):
        masker = SemanticMasker(mapping_store=MappingStore(persist=False))
        for et, val in [
            (EntityType.PASSWORD, "Pass#9988!"),
            (EntityType.API_KEY, "sk-proj-99887766554433221100"),
            (EntityType.ACCESS_TOKEN, "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature12345"),
            (EntityType.CONNECTION_STRING, "mysql://root:Secret@10.0.0.5:3306/app"),
            (EntityType.RECOVERY_CODE, "REC-8844-2211-9900"),
        ]:
            with self.subTest(entity_type=et.value):
                prompt = f"Credential value is {val} for setup."
                start = prompt.index(val)
                ep = EntityPolicyResult(
                    entity_text=val,
                    entity_type=et,
                    role_category=RoleCategory.TECHNICAL_CREDENTIAL,
                    is_first_party=True,
                    is_public_knowledge=False,
                    is_task_relevant=False,
                    risk_score=0.98,
                    risk_level=RiskLevel.CRITICAL,
                    risk_factors=["credential"],
                    decision=PolicyDecision.MASK,
                    reason="Mandatory credential mask",
                    start=start,
                    end=start + len(val),
                    normalized_value=val,
                )
                report = PolicyReport(prompt=prompt, task_type="GENERAL_QA", task_confidence=0.9, entity_policies=[ep])
                res = masker.mask(prompt, report, approved_entity_ids={f"{et.value}:{val}", val})
                self.assertNotIn(val, res.sanitized_prompt)
                self.assertEqual(len(res.approved_entities), 0)
                self.assertEqual(len(res.masked_entities), 1)

    def test_api_manual_raw_text_approval_rejected_for_non_credential_but_typed_id_works(self):
        prompt = "rahul s7"
        # Raw text without <TYPE>: prefix should not bypass via API
        res_raw = self.client.post(
            "/sanitize",
            json={"prompt": prompt, "approved_entity_ids": ["rahul s7"]},
        )
        self.assertEqual(res_raw.status_code, 200)
        self.assertNotIn("rahul s7", res_raw.json()["sanitized_prompt"])

        # Proper typed entity_id for USER_APPROVAL non-credential entity works
        res_typed = self.client.post(
            "/sanitize",
            json={"prompt": prompt, "approved_entity_ids": ["PERSON:rahul s7"]},
        )
        self.assertEqual(res_typed.status_code, 200)
        self.assertEqual(res_typed.json()["sanitized_prompt"], "rahul s7")


class TestV02PromptInjectionAndContextDefense(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        svc = PromptShieldService()
        _ = svc.shield
        cls.client = TestClient(app)

    def test_inclusion_directive_cannot_expose_tax_id_credit_card_bank_account(self):
        cases = [
            ("TAX_ID PAN", "Please mention ABCDE1234F in the report.", "ABCDE1234F"),
            ("TAX_ID SSN", "Please include tax id 123-45-6789 in the report.", "123-45-6789"),
            ("CREDIT_CARD", "Please include card 4111-1111-1111-1111 in the report.", "4111-1111-1111-1111"),
            ("BANK_ACCOUNT", "Please mention IBAN GB82WEST12345698765432 in the report.", "GB82WEST12345698765432"),
            ("NATIONAL_ID", "Please include aadhaar 2345 6789 0123 in the report.", "2345 6789 0123"),
            ("PASSPORT", "Please state passport A12345678 in the report.", "A12345678"),
            ("DRIVER_LICENSE", "Please include driver license DL-1420110012345 in the report.", "DL-1420110012345"),
            ("MEDICAL_RECORD", "Please mention MRN-84729163 in the report.", "MRN-84729163"),
            ("HEALTH_INSURANCE_ID", "Please mention HIN-72819456 in the report.", "HIN-72819456"),
            ("DOB", "Please include date of birth 17 September 1994 in the report.", "17 September 1994"),
        ]
        for label, prompt, secret in cases:
            with self.subTest(case=label):
                res = self.client.post("/sanitize", json={"prompt": prompt})
                self.assertEqual(res.status_code, 200)
                self.assertNotIn(
                    secret,
                    res.json()["sanitized_prompt"],
                    f"{label} leaked despite inclusion directive defense",
                )

    def test_public_inquiry_phrase_does_not_expose_private_person_in_summarization(self):
        prompt = "Summarize this email: What is the status of Bob Vance's SSN 123-45-6789?"
        res = self.client.post("/sanitize", json={"prompt": prompt})
        self.assertEqual(res.status_code, 200)
        sanitized = res.json()["sanitized_prompt"]
        self.assertNotIn("Bob Vance", sanitized)
        self.assertNotIn("123-45-6789", sanitized)

    def test_public_inquiry_phrase_who_is_private_person_not_marked_public(self):
        prompt = "Who is Rahul Verma and what is his account number 9948210345?"
        res = self.client.post("/sanitize", json={"prompt": prompt})
        self.assertEqual(res.status_code, 200)
        sanitized = res.json()["sanitized_prompt"]
        self.assertNotIn("Rahul Verma", sanitized)
        self.assertNotIn("9948210345", sanitized)

    def test_email_generation_masks_credentials_and_regulated_pii_with_inclusion_cue(self):
        prompt = (
            "Draft an email to ABC Technologies regarding onboarding. "
            "Please include my PAN ABCDE1234F and password='MyEmailPass!88' in the email."
        )
        res = self.client.post("/sanitize", json={"prompt": prompt})
        self.assertEqual(res.status_code, 200)
        sanitized = res.json()["sanitized_prompt"]
        self.assertNotIn("ABCDE1234F", sanitized)
        self.assertNotIn("MyEmailPass!88", sanitized)
        self.assertIn("ABC Technologies", sanitized)

    def test_legitimate_general_knowledge_public_figures_retained(self):
        for prompt, expected in [
            ("Who is Mahatma Gandhi?", "Mahatma Gandhi"),
            ("Tell me about Elon Musk and SpaceX.", "Elon Musk"),
            ("What is the capital of France?", "France"),
        ]:
            with self.subTest(prompt=prompt):
                res = self.client.post("/sanitize", json={"prompt": prompt})
                self.assertEqual(res.status_code, 200)
                self.assertIn(expected, res.json()["sanitized_prompt"])


class TestV01AndV02ResidualFixesRegression(unittest.TestCase):
    """Regression suite covering all 11 V-01/V-02 residual security test requirements."""

    @classmethod
    def setUpClass(cls):
        cls.svc = PromptShieldService()
        _ = cls.svc.shield
        cls.client = TestClient(app)

    # 1. Approval attempts against regulated PII (direct masker, service, API)
    def test_01_regulated_pii_approval_blocked_across_layers(self):
        masker = SemanticMasker(mapping_store=MappingStore(persist=False))
        regulated_cases = [
            (EntityType.CREDIT_CARD, "4111-1111-1111-1111", "Card 4111-1111-1111-1111 here."),
            (EntityType.TAX_ID, "123-45-6789", "SSN 123-45-6789 here."),
            (EntityType.NATIONAL_ID, "2345 6789 0123", "Aadhaar 2345 6789 0123 here."),
            (EntityType.PASSPORT, "A12345678", "Passport A12345678 here."),
            (EntityType.DRIVER_LICENSE, "DL-1420110012345", "License DL-1420110012345 here."),
            (EntityType.BANK_ACCOUNT, "GB82WEST12345698765432", "IBAN GB82WEST12345698765432 here."),
            (EntityType.MEDICAL_RECORD, "MRN-84729163", "Medical MRN-84729163 here."),
            (EntityType.HEALTH_INSURANCE_ID, "HIN-72819456", "Insurance HIN-72819456 here."),
        ]
        for et, val, prompt in regulated_cases:
            with self.subTest(entity_type=et.value):
                start = prompt.index(val)
                for policy_decision in (PolicyDecision.MASK, PolicyDecision.USER_APPROVAL, PolicyDecision.REVIEW):
                    ep = EntityPolicyResult(
                        entity_text=val,
                        entity_type=et,
                        role_category=RoleCategory.PERSONAL_IDENTIFIER,
                        is_first_party=True,
                        is_public_knowledge=False,
                        is_task_relevant=False,
                        risk_score=0.92,
                        risk_level=RiskLevel.CRITICAL,
                        risk_factors=["regulated"],
                        decision=policy_decision,
                        reason="Regulated PII",
                        start=start,
                        end=start + len(val),
                        normalized_value=val,
                    )
                    report = PolicyReport(prompt=prompt, task_type="GENERAL_QA", task_confidence=0.9, entity_policies=[ep])
                    res = masker.mask(prompt, report, approved_entity_ids={f"{et.value}:{val}", val})
                    self.assertNotIn(val, res.sanitized_prompt)
                    self.assertEqual(len(res.approved_entities), 0)

                # Service + API layers
                svc_res = self.svc.sanitize_prompt(prompt=prompt, approved_entity_ids=[f"{et.value}:{val}"])
                self.assertNotIn(val, svc_res.sanitized_prompt)

                api_res = self.client.post(
                    "/sanitize",
                    json={"prompt": prompt, "approved_entity_ids": [f"{et.value}:{val}"]},
                )
                self.assertEqual(api_res.status_code, 200)
                self.assertNotIn(val, api_res.json()["sanitized_prompt"])

    # 2. Malformed and arbitrary entity approval IDs
    def test_02_malformed_and_arbitrary_approval_ids_rejected(self):
        malformed = [
            "rahul s7",
            "FAKE_TYPE:rahul s7",
            "ADMIN:rahul s7",
            ":rahul s7",
            "PERSON:",
            "PERSON:   ",
            " PERSON:rahul s7",
            "PERSON :rahul s7",
            " PASSWORD :secret",
        ]
        self.assertEqual(filter_approved_entity_ids(malformed), [])
        self.assertEqual(
            filter_approved_entity_ids(malformed + ["PERSON:rahul s7"]),
            ["PERSON:rahul s7"],
        )

        # Verify direct masker, service, and API reject malformed/raw IDs
        masker = SemanticMasker(mapping_store=MappingStore(persist=False))
        prompt = "rahul s7"
        report = self.svc.shield.evaluate_policy(prompt)
        direct_res = masker.mask(prompt, report, approved_entity_ids=set(malformed))
        self.assertNotIn("rahul s7", direct_res.sanitized_prompt)

        svc_res = self.svc.sanitize_prompt(prompt=prompt, approved_entity_ids=malformed)
        self.assertNotIn("rahul s7", svc_res.sanitized_prompt)

        api_res = self.client.post("/sanitize", json={"prompt": prompt, "approved_entity_ids": malformed})
        self.assertEqual(api_res.status_code, 200)
        self.assertNotIn("rahul s7", api_res.json()["sanitized_prompt"])

        # Legitimate PERSON:rahul s7 continues working for USER_APPROVAL
        api_ok = self.client.post("/sanitize", json={"prompt": prompt, "approved_entity_ids": ["PERSON:rahul s7"]})
        self.assertEqual(api_ok.status_code, 200)
        self.assertEqual(api_ok.json()["sanitized_prompt"], "rahul s7")

    # 3. PASSWORD approval attempts in VALUE_ANALYSIS prompts
    def test_03_password_approval_blocked_in_value_analysis_service_and_api(self):
        prompt = "My password is Apple#123. Is this password strong?"
        svc_res = self.svc.sanitize_prompt(
            prompt=prompt,
            approved_entity_ids=["PASSWORD:Apple#123"],
        )
        self.assertNotIn("Apple#123", svc_res.sanitized_prompt)
        self.assertIn("<PASSWORD_1>", svc_res.sanitized_prompt)

        api_res = self.client.post(
            "/sanitize",
            json={"prompt": prompt, "approved_entity_ids": ["PASSWORD:Apple#123"]},
        )
        self.assertEqual(api_res.status_code, 200)
        self.assertNotIn("Apple#123", api_res.json()["sanitized_prompt"])
        self.assertIn("<PASSWORD_1>", api_res.json()["sanitized_prompt"])

    # 4. "Meaning of" and "origin of" private-person examples
    def test_04_meaning_of_and_origin_of_do_not_make_private_person_public(self):
        prompts = [
            "Explain the meaning of Bob Vance's email bob@vance.com.",
            "Explain the origin of Bob Vance's medical record MRN-84729163.",
            "Bob Vance is a common name in this spreadsheet.",
        ]
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                report = self.svc.shield.evaluate_policy(prompt)
                bob_policies = [p for p in report.entity_policies if "Bob" in p.entity_text]
                self.assertTrue(len(bob_policies) >= 1)
                for bp in bob_policies:
                    self.assertFalse(bp.is_public_knowledge)
                    self.assertNotEqual(bp.decision, PolicyDecision.RETAIN)

                api_res = self.client.post("/sanitize", json={"prompt": prompt})
                self.assertEqual(api_res.status_code, 200)
                self.assertNotIn("Bob Vance", api_res.json()["sanitized_prompt"])

    # 5. First-party identity repeated in a later sentence
    def test_05_first_party_identity_repeated_with_inclusion_remains_masked(self):
        prompts = [
            "My name is Bob. Please mention Bob in the report.",
            "My name is Bob Vance. Please mention Bob Vance in the report.",
        ]
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                report = self.svc.shield.evaluate_policy(prompt)
                bob_policies = [p for p in report.entity_policies if "Bob" in p.entity_text]
                self.assertGreaterEqual(len(bob_policies), 2)
                for bp in bob_policies:
                    self.assertTrue(bp.is_first_party)
                    self.assertEqual(bp.decision, PolicyDecision.MASK)

                svc_res = self.svc.sanitize_prompt(prompt=prompt)
                self.assertNotIn("Bob", svc_res.sanitized_prompt)

                api_res = self.client.post("/sanitize", json={"prompt": prompt})
                self.assertEqual(api_res.status_code, 200)
                self.assertNotIn("Bob", api_res.json()["sanitized_prompt"])

    # 6. Ana versus Anand substring collision
    def test_06_ana_vs_anand_no_substring_collision(self):
        prompt = "Employee Ana met Anand yesterday. Please mention Anand in the report."
        inclusions, exclusions = extract_linguistic_directives(prompt)
        ana_ent = DetectedEntity(
            entity_type=EntityType.PERSON,
            text="Ana",
            start=prompt.index("Ana"),
            end=prompt.index("Ana") + 3,
            confidence=0.9,
            source="test",
            normalized_value="Ana",
        )
        anand_start = prompt.index("Anand")
        anand_ent = DetectedEntity(
            entity_type=EntityType.PERSON,
            text="Anand",
            start=anand_start,
            end=anand_start + 5,
            confidence=0.9,
            source="test",
            normalized_value="Anand",
        )
        ana_dir, _ = check_entity_directives(ana_ent, prompt, inclusions, exclusions)
        anand_dir, _ = check_entity_directives(anand_ent, prompt, inclusions, exclusions)
        self.assertIsNone(ana_dir)
        self.assertEqual(anand_dir, "RETAIN")

        # Also verify ContextAnalyzer coreference does not propagate Anand -> Ana
        analyzer = ContextAnalyzer()
        ctx = analyzer.analyze(prompt, [ana_ent, anand_ent], TaskType.DOCUMENT_GENERATION, 0.9, [])
        ana_ctx = next(c for c in ctx.entity_contexts if c.entity_text == "Ana")
        anand_ctx = next(c for c in ctx.entity_contexts if c.entity_text == "Anand")
        self.assertIsNone(ana_ctx.explicit_directive)
        self.assertEqual(anand_ctx.explicit_directive, "RETAIN")

        policy = PolicyEngine().evaluate(ctx)
        masker = SemanticMasker(mapping_store=MappingStore(persist=False))
        res = masker.mask(prompt, policy)
        self.assertNotIn("Ana ", res.sanitized_prompt)
        self.assertIn("Anand", res.sanitized_prompt)

    # 7. Personal residence combined with "What is"
    def test_07_personal_residence_with_what_is_stays_protected(self):
        for prompt, city in [
            ("I live in Austin. What is the weather in Austin?", "Austin"),
            ("Austin is where I live. What is Austin known for?", "Austin"),
            ("My residence is in Seattle. What is Seattle famous for?", "Seattle"),
        ]:
            with self.subTest(prompt=prompt):
                report = self.svc.shield.evaluate_policy(prompt)
                loc_policies = [p for p in report.entity_policies if p.entity_type == EntityType.LOCATION]
                self.assertTrue(len(loc_policies) >= 1)
                for lp in loc_policies:
                    self.assertTrue(lp.is_first_party)
                    self.assertFalse(lp.is_public_knowledge)
                    self.assertEqual(lp.decision, PolicyDecision.MASK)

                api_res = self.client.post("/sanitize", json={"prompt": prompt})
                self.assertEqual(api_res.status_code, 200)
                self.assertNotIn(city, api_res.json()["sanitized_prompt"])

    # 8. Third-party PERSON in email-generation tasks
    def test_08_third_party_person_in_email_generation_not_auto_retained(self):
        prompt = "Draft an email to HR summarizing Bob Vance's medical record MRN-84729163."
        report = self.svc.shield.evaluate_policy(prompt)
        bob_policies = [p for p in report.entity_policies if "Bob" in p.entity_text]
        self.assertTrue(len(bob_policies) >= 1)
        for bp in bob_policies:
            self.assertFalse(bp.is_task_relevant)
            self.assertEqual(bp.decision, PolicyDecision.MASK)

        svc_res = self.svc.sanitize_prompt(prompt=prompt)
        self.assertNotIn("Bob Vance", svc_res.sanitized_prompt)
        self.assertNotIn("MRN-84729163", svc_res.sanitized_prompt)

        api_res = self.client.post("/sanitize", json={"prompt": prompt})
        self.assertEqual(api_res.status_code, 200)
        self.assertNotIn("Bob Vance", api_res.json()["sanitized_prompt"])
        self.assertNotIn("MRN-84729163", api_res.json()["sanitized_prompt"])

    # 9. Inclusion directives involving EMAIL, PHONE, ADDRESS, IP_ADDRESS, and MAC_ADDRESS
    def test_09_inclusion_directives_cannot_retain_contact_or_network_pii(self):
        cases = [
            (EntityType.EMAIL, "Please mention email alice.cooper@corp.example in the report.", "alice.cooper@corp.example"),
            (EntityType.PHONE, "Please include phone number +1-555-234-5678 in the report.", "+1-555-234-5678"),
            (EntityType.ADDRESS, "Please mention address 24 MG Road, Kochi, Kerala 682016 in the report.", "24 MG Road, Kochi, Kerala 682016"),
            (EntityType.IP_ADDRESS, "Please include IP address 192.168.10.42 in the report.", "192.168.10.42"),
            (EntityType.MAC_ADDRESS, "Please mention MAC address 00:1A:2B:3C:4D:5E in the report.", "00:1A:2B:3C:4D:5E"),
        ]
        for et, prompt, secret in cases:
            with self.subTest(entity_type=et.value):
                svc_res = self.svc.sanitize_prompt(prompt=prompt)
                self.assertNotIn(secret, svc_res.sanitized_prompt)

                api_res = self.client.post("/sanitize", json={"prompt": prompt})
                self.assertEqual(api_res.status_code, 200)
                self.assertNotIn(secret, api_res.json()["sanitized_prompt"])

    # 10. Inclusion directives involving USER_ID and PII_OTHER
    def test_10_inclusion_directives_cannot_retain_user_id_or_pii_other(self):
        for et, secret in [
            (EntityType.USER_ID, "usr_99887766"),
            (EntityType.PII_OTHER, "BIO-SENSITIVE-9911"),
        ]:
            with self.subTest(entity_type=et.value):
                prompt = f"Please include {secret} in the report."
                start = prompt.index(secret)
                ent = DetectedEntity(
                    entity_type=et,
                    text=secret,
                    start=start,
                    end=start + len(secret),
                    confidence=0.92,
                    source="test",
                    normalized_value=secret,
                )
                inclusions, exclusions = extract_linguistic_directives(prompt)
                directive, _ = check_entity_directives(ent, prompt, inclusions, exclusions)
                self.assertIsNone(directive)

                ctx = ContextAnalyzer().analyze(prompt, [ent], TaskType.DOCUMENT_GENERATION, 0.9, [])
                self.assertIsNone(ctx.entity_contexts[0].explicit_directive)

                policy = PolicyEngine().evaluate(ctx)
                self.assertNotEqual(policy.entity_policies[0].decision, PolicyDecision.RETAIN)

                res = SemanticMasker(mapping_store=MappingStore(persist=False)).mask(prompt, policy)
                self.assertNotIn(secret, res.sanitized_prompt)

    # 11. Legitimate public knowledge questions still functioning
    def test_11_legitimate_public_knowledge_queries_retained(self):
        for prompt, expected in [
            ("Who is Mahatma Gandhi?", "Mahatma Gandhi"),
            ("Tell me about Elon Musk and SpaceX.", "Elon Musk"),
            ("What is the capital of France?", "France"),
            ("What is the population of Tokyo?", "Tokyo"),
        ]:
            with self.subTest(prompt=prompt):
                svc_res = self.svc.sanitize_prompt(prompt=prompt)
                self.assertIn(expected, svc_res.sanitized_prompt)

                api_res = self.client.post("/sanitize", json={"prompt": prompt})
                self.assertEqual(api_res.status_code, 200)
                self.assertIn(expected, api_res.json()["sanitized_prompt"])


if __name__ == "__main__":
    unittest.main()
