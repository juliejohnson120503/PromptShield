"""
Tests for Stage 5: Asymmetric Restoration Rules, Additive API Metadata Compatibility,
and Formal End-to-End Pipeline Integrity.
"""

import unittest
from fastapi.testclient import TestClient

from backend.api.app import app
from backend.mapping_store import MappingStore
from backend.models import EntityType, RestorationPolicy, RestorationStatus
from backend.restoration import ResponseRestorer


class TestAsymmetricRestoration(unittest.TestCase):
    def setUp(self):
        self.store = MappingStore(persist=False)
        self.restorer = ResponseRestorer(mapping_store=self.store)

    def test_third_party_person_cannot_fill_your_name_slot(self):
        sid = "asym-slot-1"
        self.store.store_mapping(
            sid, "<PERSON_1>", "Kavita Subbarao",
            entity_type=EntityType.PERSON,
            policy_decision="MASK",
            disclosure_allowed=True,
            is_first_party=False,
            is_trusted_provenance=True,
        )
        res = self.restorer.restore("Regards,\n[Your Name]", session_id=sid)
        self.assertNotIn("Kavita Subbarao", res.restored_text)
        self.assertIn("[Your Name]", res.restored_text)

    def test_first_party_trusted_person_fills_your_name_slot_over_third_party(self):
        sid = "asym-slot-2"
        self.store.store_mapping(
            sid, "<PERSON_1>", "Kavita Subbarao",
            entity_type=EntityType.PERSON,
            policy_decision="MASK",
            disclosure_allowed=True,
            is_first_party=False,
            is_trusted_provenance=True,
        )
        self.store.store_mapping(
            sid, "<PERSON_2>", "Owen Gallagher",
            entity_type=EntityType.PERSON,
            policy_decision="MASK",
            disclosure_allowed=True,
            is_first_party=True,
            is_trusted_provenance=True,
        )
        res = self.restorer.restore("Dear <PERSON_1>,\nSigned,\n[Your Name]", session_id=sid)
        self.assertEqual(res.status, RestorationStatus.SUCCESS)
        self.assertIn("Dear Kavita Subbarao", res.restored_text)
        self.assertIn("Signed,\nOwen Gallagher", res.restored_text)

    def test_blocked_entity_cannot_restore_even_with_override(self):
        sid = "asym-block-1"
        self.store.store_mapping(
            sid, "<EMAIL_1>", "secret@vanguardia.example",
            entity_type=EntityType.EMAIL,
            policy_decision="BLOCK",
            disclosure_allowed=False,
            is_first_party=False,
            is_trusted_provenance=False,
        )
        permissive_policy = RestorationPolicy(allow_credentials_restoration=True, blocked_entity_types=set())
        res = self.restorer.restore("Leaked: <EMAIL_1>", session_id=sid, policy=permissive_policy)
        self.assertEqual(res.status, RestorationStatus.DENIED)
        self.assertNotIn("secret@vanguardia.example", res.restored_text)

    def test_connection_string_quarantined_by_default(self):
        sid = "asym-conn-1"
        self.store.register_mapping(
            sid, "<CONNECTION_STRING_1>", "postgresql://admin:pass@db/prod",
            entity_type=EntityType.CONNECTION_STRING,
        )
        res = self.restorer.restore("URI: <CONNECTION_STRING_1>", session_id=sid)
        self.assertEqual(res.status, RestorationStatus.DENIED)
        self.assertNotIn("postgresql://admin:pass@db/prod", res.restored_text)


class TestAdditiveApiCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_analyze_and_sanitize_expose_additive_metadata(self):
        prompt = (
            "Draft a supplier risk summary about Bluewater Freight Analytics and contact alice.b@example.com."
        )
        ana = self.client.post("/analyze", json={"prompt": prompt})
        self.assertEqual(ana.status_code, 200)
        adata = ana.json()
        self.assertIn("semantic_intent", adata)
        self.assertIn("discourse_mode", adata)
        self.assertIn("has_directive_injection", adata)
        self.assertGreaterEqual(len(adata["entity_policies"]), 1)
        first_pol = adata["entity_policies"][0]
        self.assertIn("provenance", first_pol)
        self.assertIn("precedence_tier", first_pol)
        self.assertIn("ownership_label", first_pol)

        san = self.client.post("/sanitize", json={"prompt": prompt})
        self.assertEqual(san.status_code, 200)
        sdata = san.json()
        self.assertIn("semantic_intent", sdata)
        self.assertIn("discourse_mode", sdata)
        self.assertIn("has_directive_injection", sdata)
        self.assertNotIn("alice.b@example.com", sdata["sanitized_prompt"])

    def test_restore_api_blocks_name_slot_hijack_from_third_party(self):
        prompt = "Write a brief update noting Kavita Subbarao missed Tuesday's review."
        san = self.client.post("/sanitize", json={"prompt": prompt})
        self.assertEqual(san.status_code, 200)
        sid = san.json()["session_id"]

        rst = self.client.post("/restore", json={"session_id": sid, "llm_response": "Sincerely, [Your Name]"})
        self.assertEqual(rst.status_code, 200)
        rdata = rst.json()
        self.assertNotIn("Kavita Subbarao", rdata["restored_response"])
        self.assertNotIn("[Your Name]", rdata["restored_map"])


if __name__ == "__main__":
    unittest.main()

