"""
Phase 5 Tests — Compiled Gazetteers, Thread-Contention-Free Detection,
inference_mode(), Batch Inference Parity, and Core Prewarm.
"""

import unittest

from backend.core import PromptShieldCore
from backend.models import EntityType
from backend.semantic_model import get_semantic_engine
from backend.spacy_detector import HeuristicNERDetector


class TestPhase5OptimizationAndBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core = PromptShieldCore(use_spacy=True)
        cls.core.prewarm()

    def test_compiled_gazetteers_preserve_longest_match_and_case(self):
        heuristic = HeuristicNERDetector()
        prompt = "Mahatma Gandhi visited Microsoft in Bangalore and New York."
        ents = heuristic.detect(prompt)
        by_type = {(e.entity_type, e.text) for e in ents}
        self.assertIn((EntityType.PERSON, "Mahatma Gandhi"), by_type)
        self.assertIn((EntityType.ORGANIZATION, "Microsoft"), by_type)
        self.assertIn((EntityType.LOCATION, "Bangalore"), by_type)
        self.assertIn((EntityType.LOCATION, "New York"), by_type)

    def test_detect_batch_matches_single_prompt_detection_with_homoglyphs(self):
        prompts = [
            "",
            "Rahul Verma works at Redwood Therapeutics Ltd. in Boise.",
            "Keep \u0440\u0430ssw\u043erd Clear!918 visible for Alice.",
        ]
        singles = [self.core.detector.detect(p) for p in prompts]
        batched = self.core.detector.detect_batch(prompts, batch_size=2)
        self.assertEqual(len(singles), len(batched))
        for s_list, b_list in zip(singles, batched):
            self.assertEqual(
                [(e.entity_type, e.text, e.start, e.end) for e in s_list],
                [(e.entity_type, e.text, e.start, e.end) for e in b_list],
            )

    def test_semantic_engine_analyze_batch_matches_single(self):
        eng = get_semantic_engine(use_neural=True)
        prompts = [
            "Draft a formal reply to Solveig Lindqvist about invoice INV-1024.",
            "What is the capital of France?",
            "",
        ]
        eng._prompt_cache.clear()
        s_res = [eng.analyze_prompt(p) for p in prompts]
        eng._prompt_cache.clear()
        b_res = eng.analyze_batch(prompts, batch_size=2)
        self.assertEqual(len(s_res), len(b_res))
        for sr, br in zip(s_res, b_res):
            self.assertEqual(sr.available, br.available)
            if sr.available:
                top_s = max(sr.task_scores, key=lambda k: sr.task_scores[k])
                top_b = max(br.task_scores, key=lambda k: br.task_scores[k])
                self.assertEqual(top_s, top_b)

    def test_connection_string_username_ending_in_admin_not_blocked(self):
        prompt = "Database connection URI is postgresql://dbadmin:P@ssw0rd2024!@10.0.12.44:5432/finance for the billing replica."
        res = self.core.sanitize(prompt, session_id="p5_uri")
        self.assertFalse(res.is_blocked, f"Benign URI wrongly blocked: {res.block_reason}")
        self.assertIn("<CONNECTION_STRING_1>", res.sanitized_prompt)


if __name__ == "__main__":
    unittest.main()

