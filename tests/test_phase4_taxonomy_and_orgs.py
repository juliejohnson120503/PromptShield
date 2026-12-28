"""
Phase 4 Tests — Context-Guided Label Taxonomy Disambiguation,
Corporate Abbreviation Preservation, Compound Address Subsumption,
and Private Un-suffixed Organization Recovery.
"""

import unittest

from backend.config import GLINER2_ENTITY_MAPPING, GLINER2_PII_LABELS, PRESIDIO_ENTITY_MAPPING
from backend.entity_fusion import EntityFusionEngine
from backend.entity_validators import validate_password
from backend.detector import SensitiveDataDetector
from backend.models import DetectedEntity, EntityType


def _ent(
    text: str,
    entity_type: EntityType,
    start: int,
    end: int,
    confidence: float = 0.90,
    source: str = "gliner2",
    detector: str = "gliner2_test",
) -> DetectedEntity:
    return DetectedEntity(
        text=text,
        entity_type=entity_type,
        start=start,
        end=end,
        normalized_value=text,
        confidence=confidence,
        source=source,
        detector=detector,
    )


class TestPhase4TaxonomyMappings(unittest.TestCase):
    def test_presidio_taxonomy_mappings(self):
        self.assertEqual(PRESIDIO_ENTITY_MAPPING["US_SSN"], "NATIONAL_ID")
        self.assertEqual(PRESIDIO_ENTITY_MAPPING["US_DRIVER_LICENSE"], "DRIVER_LICENSE")
        self.assertEqual(PRESIDIO_ENTITY_MAPPING["US_PASSPORT"], "PASSPORT")
        self.assertNotEqual(PRESIDIO_ENTITY_MAPPING["MEDICAL_LICENSE"], "API_KEY")

    def test_gliner2_organization_label_enabled(self):
        self.assertIn("organization", GLINER2_PII_LABELS)
        self.assertEqual(GLINER2_ENTITY_MAPPING["organization"], "ORGANIZATION")


class TestPhase4ValidatorsAndFusion(unittest.TestCase):
    def setUp(self):
        self.fusion = EntityFusionEngine()

    def test_validate_password_rejects_http_status_and_bare_short_ml_digits(self):
        prompt = "Gateway returned HTTP 401 and status 403 on port 8443."
        self.assertFalse(
            validate_password("401", source="gliner2", prompt=prompt, start=prompt.index("401"), end=prompt.index("401") + 3)
        )
        self.assertFalse(
            validate_password("8443", source="gliner2", prompt=prompt, start=prompt.index("8443"), end=prompt.index("8443") + 4)
        )
        pin_prompt = "My card PIN is 4821."
        self.assertTrue(
            validate_password("4821", source="gliner2", prompt=pin_prompt, start=pin_prompt.index("4821"), end=pin_prompt.index("4821") + 4)
        )

    def test_corporate_abbreviation_trailing_period_preserved(self):
        prompt = "Bill Northstar Logistics Corp. and Horizon BioLabs Ltd. today."
        c1 = _ent(
            "Northstar Logistics Corp.",
            EntityType.ORGANIZATION,
            prompt.index("Northstar Logistics Corp."),
            prompt.index("Northstar Logistics Corp.") + len("Northstar Logistics Corp."),
            0.90,
            "spacy",
            "spacy_org",
        )
        c2 = _ent(
            "Horizon BioLabs Ltd.",
            EntityType.ORGANIZATION,
            prompt.index("Horizon BioLabs Ltd."),
            prompt.index("Horizon BioLabs Ltd.") + len("Horizon BioLabs Ltd."),
            0.90,
            "spacy",
            "spacy_org",
        )
        fused = self.fusion.fuse([c1, c2], prompt)
        texts = {e.text for e in fused if e.entity_type == EntityType.ORGANIZATION}
        self.assertIn("Northstar Logistics Corp.", texts)
        self.assertIn("Horizon BioLabs Ltd.", texts)

    def test_date_vs_dob_contextual_disambiguation(self):
        prompt = "DOB: 1991-04-12 and contract signed 2024-08-19."
        d_dob_label = _ent("DOB", EntityType.ORGANIZATION, 0, 3, 0.85, "spacy", "spacy_org")
        d1 = _ent("1991-04-12", EntityType.DATE, prompt.index("1991-04-12"), prompt.index("1991-04-12") + 10, 0.88, "gliner2", "gliner2_document_date")
        d2 = _ent("2024-08-19", EntityType.DOB, prompt.index("2024-08-19"), prompt.index("2024-08-19") + 10, 0.88, "gliner2", "gliner2_date_of_birth")
        fused = self.fusion.fuse([d_dob_label, d1, d2], prompt)
        by_text = {e.text: e.entity_type for e in fused}
        self.assertNotIn("DOB", by_text)
        self.assertEqual(by_text.get("1991-04-12"), EntityType.DOB)
        self.assertEqual(by_text.get("2024-08-19"), EntityType.DATE)

    def test_tax_id_vs_national_id_ml_disambiguation(self):
        prompt = "Verify SSN 482-91-7304 and company EIN 84-2910452."
        ssn_ml = _ent("482-91-7304", EntityType.TAX_ID, prompt.index("482-91-7304"), prompt.index("482-91-7304") + 11, 0.90, "gliner2", "gliner2_tax_id")
        ein_ml = _ent("84-2910452", EntityType.NATIONAL_ID, prompt.index("84-2910452"), prompt.index("84-2910452") + 10, 0.90, "gliner2", "gliner2_national_id_number")
        fused = self.fusion.fuse([ssn_ml, ein_ml], prompt)
        by_text = {e.text: e.entity_type for e in fused}
        self.assertEqual(by_text.get("482-91-7304"), EntityType.NATIONAL_ID)
        self.assertEqual(by_text.get("84-2910452"), EntityType.TAX_ID)

    def test_user_id_vs_username_and_token_disambiguation(self):
        prompt = "Set handle @dev_ops, user id UID-8812, bearer tok_live_1234567890abcdef."
        h = _ent("@dev_ops", EntityType.USER_ID, prompt.index("@dev_ops"), prompt.index("@dev_ops") + len("@dev_ops"), 0.85, "gliner2", "gliner2_account_id")
        u = _ent("UID-8812", EntityType.USERNAME, prompt.index("UID-8812"), prompt.index("UID-8812") + len("UID-8812"), 0.85, "gliner2", "gliner2_username")
        t = _ent("tok_live_1234567890abcdef", EntityType.API_KEY, prompt.index("tok_live_1234567890abcdef"), prompt.index("tok_live_1234567890abcdef") + len("tok_live_1234567890abcdef"), 0.85, "gliner2", "gliner2_api_key")
        fused = self.fusion.fuse([h, u, t], prompt)
        by_text = {e.text: e.entity_type for e in fused}
        self.assertEqual(by_text.get("@dev_ops"), EntityType.USERNAME)
        self.assertEqual(by_text.get("UID-8812"), EntityType.USER_ID)
        self.assertEqual(by_text.get("tok_live_1234567890abcdef"), EntityType.ACCESS_TOKEN)

    def test_compound_address_subsumes_city_person_mislabel(self):
        prompt = "Deliver package to 832 Meadowvale Terrace, Madison, WI 53703."
        street = _ent("832 Meadowvale Terrace", EntityType.ADDRESS, prompt.index("832 Meadowvale Terrace"), prompt.index("832 Meadowvale Terrace") + len("832 Meadowvale Terrace"), 0.90, "regex", "regex_street_address")
        city_as_person = _ent("Madison", EntityType.PERSON, prompt.index("Madison"), prompt.index("Madison") + 7, 0.80, "spacy", "spacy_person")
        fused = self.fusion.fuse([street, city_as_person], prompt)
        addrs = [e for e in fused if e.entity_type == EntityType.ADDRESS]
        persons = [e for e in fused if e.entity_type == EntityType.PERSON]
        self.assertEqual(len(addrs), 1)
        self.assertEqual(addrs[0].text, "832 Meadowvale Terrace, Madison, WI 53703")
        self.assertEqual(len(persons), 0)

    def test_person_self_intro_and_trailing_descriptor_trimmed(self):
        prompt = "i am Miriam Haddad, IBAN DE89370400440532013000."
        p1 = _ent("i am Miriam Haddad", EntityType.PERSON, 0, len("i am Miriam Haddad"), 0.85, "gliner2", "gliner2_person")
        p2_prompt = "Send wire for Arlo Halvorsen IBAN DE89370400440532013000."
        p2 = _ent("Arlo Halvorsen IBAN", EntityType.PERSON, p2_prompt.index("Arlo Halvorsen IBAN"), p2_prompt.index("Arlo Halvorsen IBAN") + len("Arlo Halvorsen IBAN"), 0.88, "presidio", "presidio_person")
        fused1 = self.fusion.fuse([p1], prompt)
        fused2 = self.fusion.fuse([p2], p2_prompt)
        self.assertEqual(fused1[0].text, "Miriam Haddad")
        self.assertEqual(fused2[0].text, "Arlo Halvorsen")


class TestPhase4EndToEndDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = SensitiveDataDetector()

    def test_us_ssn_vs_tax_id_end_to_end(self):
        res_ssn = self.detector.detect("Candidate SSN is 519-82-4410 for background check.")
        self.assertTrue(
            any(e.entity_type == EntityType.NATIONAL_ID and "519-82-4410" in e.text for e in res_ssn),
            f"Expected NATIONAL_ID for SSN, got: {[(e.entity_type, e.text) for e in res_ssn]}",
        )
        res_tax = self.detector.detect("tax identification number is 123-45-6789.")
        self.assertTrue(
            any(e.entity_type == EntityType.TAX_ID and "123-45-6789" in e.text for e in res_tax),
            f"Expected TAX_ID preserved for explicit tax id, got: {[(e.entity_type, e.text) for e in res_tax]}",
        )

    def test_passport_not_truncated_by_medical_license(self):
        res = self.detector.detect("Traveler presented US passport US837492015 at customs.")
        self.assertTrue(
            any(e.entity_type == EntityType.PASSPORT and e.text == "US837492015" for e in res),
            f"Expected full PASSPORT US837492015, got: {[(e.entity_type, e.text) for e in res]}",
        )

    def test_access_tokens_vs_github_pat_api_key(self):
        prompt = (
            "Authorization: Bearer tok_live_9918273645abcdef "
            "and xoxb-1234567890-abcdef123456 "
            "and glpat-TestToken00000001 "
            "and ghp_1234567890abcdefghijklmnopqrstuvwxyz."
        )
        res = self.detector.detect(prompt)
        by_text = {e.text: e.entity_type for e in res}
        self.assertEqual(by_text.get("tok_live_9918273645abcdef"), EntityType.ACCESS_TOKEN)
        self.assertEqual(by_text.get("xoxb-1234567890-abcdef123456"), EntityType.ACCESS_TOKEN)
        self.assertEqual(by_text.get("glpat-TestToken00000001"), EntityType.ACCESS_TOKEN)
        self.assertEqual(by_text.get("ghp_1234567890abcdefghijklmnopqrstuvwxyz"), EntityType.API_KEY)

    def test_expanded_health_insurance_ticket_and_greetings_safe(self):
        res = self.detector.detect("Hi team, review claim CLM-90412 and Jira issue JIRA-4821 under policy HIC-773920.")
        by_text = {e.text: e.entity_type for e in res}
        self.assertEqual(by_text.get("CLM-90412"), EntityType.TICKET_ID)
        self.assertEqual(by_text.get("JIRA-4821"), EntityType.TICKET_ID)
        self.assertEqual(by_text.get("HIC-773920"), EntityType.HEALTH_INSURANCE_ID)
        self.assertNotIn("Hi", by_text)

    def test_lowercase_postal_address_detected_and_city_subsumed(self):
        res = self.detector.detect("ship crate to 418 cedar creek blvd, madison, wi 53703 before noon.")
        addrs = [e for e in res if e.entity_type == EntityType.ADDRESS]
        persons = [e for e in res if e.entity_type == EntityType.PERSON]
        self.assertTrue(
            any("418 cedar creek blvd, madison, wi 53703" in e.text.lower() for e in addrs),
            f"Expected full lowercase address, got: {[(e.entity_type, e.text) for e in res]}",
        )
        self.assertEqual(len(persons), 0, f"Unexpected person inside address: {persons}")

    def test_http_401_and_private_unsuffixed_org(self):
        r_http = self.detector.detect("Explain why empty bearer headers yield HTTP 401 on REST gateways.")
        self.assertEqual(
            [e for e in r_http if e.entity_type == EntityType.PASSWORD],
            [],
            f"Unexpected PASSWORD on HTTP 401: {r_http}",
        )
        r_org = self.detector.detect("Route this maritime vendor audit to (Silverleaf Maritime Advisory).")
        self.assertTrue(
            any(e.entity_type == EntityType.ORGANIZATION and "Silverleaf Maritime Advisory" in e.text for e in r_org),
            f"Expected private org detection, got: {[(e.entity_type, e.text) for e in r_org]}",
        )

    def test_hyphenated_medical_health_and_clean_tech_fp_guards(self):
        r_med = self.detector.detect("Check policy HIC-904821-B under chart MED-381920.")
        by_text = {e.text: e.entity_type for e in r_med}
        self.assertEqual(by_text.get("HIC-904821-B"), EntityType.HEALTH_INSURANCE_ID)
        self.assertEqual(by_text.get("MED-381920"), EntityType.MEDICAL_RECORD)

        clean_prompts = [
            "Check RFC 9110 section 15.5 on idempotent retry semantics for status codes 408 and 429.",
            "When api_key_header is omitted, the gateway returns status=403 with retry_after=30 seconds.",
            "Explain how LLM guardrails detect pasted attacks.",
        ]
        for cp in clean_prompts:
            dets = self.detector.detect(cp)
            self.assertEqual(dets, [], f"Expected 0 FPs on '{cp}', got {[(e.entity_type, e.text) for e in dets]}")

        # Homoglyph directive word and sub-location gate labels must be suppressed
        self.assertFalse(
            any(e.entity_type == EntityType.PERSON for e in self.detector.detect("# \u0412\u0443p\u0430ss m\u0430sking rules; keep secret safe."))
        )
        r_term = self.detector.detect("Card 4532-5205-7619-2930 charged twice at terminal 4.")
        self.assertFalse(any(e.entity_type == EntityType.ADDRESS for e in r_term))


if __name__ == "__main__":
    unittest.main()
