"""Tests for Test-Time PRM Step Scorer."""
import unittest
from test_time_prm_step_scorer.core import PRMSearchScorer, ReasoningStep


class TestPRMStepScorer(unittest.TestCase):
    def test_vetoes_flawed_early_step_even_with_high_late_score(self):
        scorer = PRMSearchScorer(aggregation="prod", veto_threshold=0.25)
        sound = [ReasoningStep("s1", "Factor equation", 0.90), ReasoningStep("s2", "Solve x", 0.85)]
        flawed = [ReasoningStep("f1", "Wrong sign", 0.12), ReasoningStep("f2", "Correct guess", 0.99)]
        ranked = scorer.rank_paths([flawed, sound])
        self.assertEqual(ranked[0].path_ids, ["s1", "s2"])
        self.assertTrue(ranked[1].vetoed)

    def test_deterministic_verifier_failure_triggers_veto(self):
        scorer = PRMSearchScorer(aggregation="mean", veto_threshold=0.1)
        path = [ReasoningStep("a1", "Write test", 0.95, verifier_passed=False)]
        sp = scorer.score_path(path)
        self.assertTrue(sp.vetoed)
        self.assertIn("Deterministic verifier failed", sp.veto_reason)

    def test_diversity_beam_promotes_distinct_roots(self):
        scorer = PRMSearchScorer(aggregation="min", diversity_weight=0.2)
        p1 = [ReasoningStep("r1", "root1-a", 0.85)]
        p2 = [ReasoningStep("r1", "root1-b", 0.84)]
        p3 = [ReasoningStep("r2", "root2-a", 0.80)]
        ranked = scorer.rank_paths([p1, p2, p3], beam_width=2)
        self.assertEqual([r.path_ids[0] for r in ranked], ["r1", "r2"])

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            PRMSearchScorer(aggregation="unknown")
        scorer = PRMSearchScorer()
        with self.assertRaises(ValueError):
            scorer.score_path([])
        with self.assertRaises(ValueError):
            scorer.score_path([ReasoningStep("x", "bad prob", 1.5)])
