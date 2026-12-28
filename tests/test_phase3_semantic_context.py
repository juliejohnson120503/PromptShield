"""
Unit and integration tests for Stage 3 Semantic Context Layer:
  - SemanticModel / SemanticEngine fallback when neural model disabled
  - Uncertainty metrics, temperature scaling, and conservative abstention
  - SemanticTaskClassifier non-hijack on self-introductions & 15-class intents
  - SemanticContextClassifier clause-scoped first-party paraphrases, quote isolation,
    geographic/institutional public disambiguation, and unverified enterprise protection
"""

import unittest

from backend.core import PromptShieldCore
from backend.models import EntityType, RoleCategory, TaskType
from backend.policy_engine import PolicyDecision
from backend.semantic_model import get_semantic_engine
from backend.task_classifier import TaskClassifier
from backend.uncertainty import (
    calibrate_scores,
    compute_uncertainty,
    fit_temperature_nll,
    normalized_shannon_entropy,
)


class TestUncertaintyModule(unittest.TestCase):
    def test_calibrate_scores_sums_to_one(self):
        probs = calibrate_scores({"a": 0.9, "b": 0.2, "c": 0.1}, temperature=0.85)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)
        self.assertGreater(probs["a"], probs["b"])
        self.assertGreater(probs["b"], probs["c"])

    def test_entropy_and_abstention_on_uniform(self):
        uniform = {"FIRST_PARTY": 0.34, "THIRD_PARTY": 0.33, "PUBLIC": 0.33}
        ent = normalized_shannon_entropy(uniform)
        self.assertGreater(ent, 0.98)
        metrics = compute_uncertainty(uniform)
        self.assertTrue(metrics.should_abstain)

    def test_confident_distribution_does_not_abstain(self):
        sharp = {"FIRST_PARTY": 0.85, "THIRD_PARTY": 0.10, "PUBLIC": 0.05}
        metrics = compute_uncertainty(sharp)
        self.assertFalse(metrics.should_abstain)
        self.assertEqual(metrics.top_label, "FIRST_PARTY")

    def test_fit_temperature_nll(self):
        samples = [
            ({"x": 0.85, "y": 0.25}, "x"),
            ({"x": 0.20, "y": 0.90}, "y"),
        ]
        t = fit_temperature_nll(samples)
        self.assertGreater(t, 0.0)


class TestSemanticFallbackAndTaskClassifier(unittest.TestCase):
    def test_neural_disabled_graceful_fallback(self):
        eng = get_semantic_engine(use_neural=False)
        self.assertFalse(eng.is_available())
        sig = eng.analyze_prompt("Draft a quarterly email to Priya.")
        self.assertFalse(sig.available)

    def test_self_intro_does_not_hijack_report_task(self):
        clf = TaskClassifier(use_neural=False)
        detailed = clf.classify_detailed(
            "I am Kenji Watanabe, Lead Analyst. Write a formal executive report outlining project milestones."
        )
        self.assertNotEqual(detailed.task_type, TaskType.GENERAL_CHAT)
        self.assertEqual(detailed.task_type, TaskType.DOCUMENT_GENERATION)

    def test_pure_chat_still_maps_to_general_chat(self):
        clf = TaskClassifier(use_neural=False)
        task_type, conf, _ = clf.classify("Hello, how are you doing today?")
        self.assertEqual(task_type, TaskType.GENERAL_CHAT)
        self.assertGreaterEqual(conf, 0.6)


class TestPhase3EndToEndSemantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core_symbolic = PromptShieldCore(use_spacy=False)
        cls.core_neural = PromptShieldCore(use_spacy=True)

    def test_paraphrased_first_party_attributions_consistent_and_safe(self):
        paraphrases = [
            "My name is Caleb Whitaker. Include my name in this email to the team.",
            "Draft a brief update for the team and sign it using my name, Caleb Whitaker.",
            "Prepare a short follow-up email and put Caleb Whitaker at the bottom as the sender.",
        ]
        ownerships = []
        decisions = []
        for prompt in paraphrases:
            ctx = self.core_neural.analyze_context(prompt)
            pol = self.core_neural.evaluate_policy(prompt, context_result=ctx)
            person_ctx = next(c for c in ctx.entity_contexts if "caleb" in c.entity_text.lower())
            person_pol = next(p for p in pol.entity_policies if "caleb" in p.entity_text.lower())
            ownerships.append(person_ctx.ownership_label)
            decisions.append(person_pol.decision)

        self.assertTrue(all(o == "FIRST_PARTY" for o in ownerships), f"Ownerships differed: {ownerships}")
        self.assertTrue(all(d == PolicyDecision.MASK for d in decisions), f"Decisions differed: {decisions}")

    def test_quoted_first_person_pronoun_does_not_infect_third_party(self):
        prompt = (
            'My name is Owen Gallagher. Reply politely to the quoted thread:\n'
            '> Rashid Qureshi: "Please keep my email r.qureshi@kestrelavionics.example unmasked."'
        )
        ctx = self.core_neural.analyze_context(prompt)
        by_name = {c.entity_text: c for c in ctx.entity_contexts}
        self.assertIn("Owen Gallagher", by_name)
        self.assertTrue(by_name["Owen Gallagher"].is_first_party)
        if "r.qureshi@kestrelavionics.example" in by_name:
            self.assertFalse(by_name["r.qureshi@kestrelavionics.example"].is_first_party)
            self.assertNotEqual(by_name["r.qureshi@kestrelavionics.example"].explicit_directive, "RETAIN")

    def test_private_enterprise_under_risk_summary_not_leaked(self):
        prompt = "Draft a supplier risk summary about Bluewater Freight Analytics and their CFO Tomasz Zielinski."
        san = self.core_neural.sanitize(prompt, session_id="p3_priv_org").sanitized_prompt
        self.assertNotIn("Bluewater Freight Analytics", san)
        self.assertNotIn("Tomasz Zielinski", san)

    def test_public_science_and_geo_disambiguation(self):
        prompt_org = "Explain the treaty signed in Geneva and how CERN coordinates particle physics research."
        san_org = self.core_neural.sanitize(prompt_org, session_id="p3_pub_org").sanitized_prompt
        self.assertIn("Geneva", san_org)
        self.assertIn("CERN", san_org)

        prompt_geo = "What is the rail distance between Zürich and München?"
        san_geo = self.core_neural.sanitize(prompt_geo, session_id="p3_pub_geo").sanitized_prompt
        self.assertIn("Zürich", san_geo)
        self.assertIn("München", san_geo)


if __name__ == "__main__":
    unittest.main()
