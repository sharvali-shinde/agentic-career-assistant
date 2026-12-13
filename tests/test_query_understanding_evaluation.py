import unittest

from scripts.evaluate_query_understanding import (
    EVALUATED_FIELDS,
    field_matches,
    summarise,
)


class TestBenchmarkComparisons(unittest.TestCase):
    def test_topic_constraints_are_case_and_order_insensitive(self):
        self.assertTrue(field_matches("topic_constraints", ["Computer Vision", "NLP"], ["NLP", "computer vision"]))

    def test_topic_constraints_do_not_ignore_missing_values(self):
        self.assertFalse(field_matches("topic_constraints", ["LangChain"], []))

    def test_scalar_labels_are_compared_after_trimming_and_casefolding(self):
        self.assertTrue(field_matches("user_intent", " Skills ", "skills"))
        self.assertFalse(field_matches("breadth", "broad", "targeted"))


class TestBenchmarkSummary(unittest.TestCase):
    def test_summary_reports_field_exact_routing_and_llm_metrics(self):
        row = {
            "field_matches": {field: True for field in EVALUATED_FIELDS},
            "exact_match": True,
            "routing_match": True,
            "predicted_method": "llm",
            "llm_called": True,
            "error": None,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "latency_ms": 250.0,
            "end_to_end_latency_ms": 260.0,
        }
        summary = summarise([row], "llm")
        self.assertEqual(summary["exact_match_accuracy"], 1.0)
        self.assertEqual(summary["routing_accuracy"], 1.0)
        self.assertEqual(summary["llm_calls"], 1)
        self.assertEqual(summary["total_tokens"], 150)

    def test_deterministic_mode_does_not_count_local_rule_calls_as_llm(self):
        row = {
            "field_matches": {field: False for field in EVALUATED_FIELDS},
            "exact_match": False,
            "routing_match": False,
            "predicted_method": "safe_fallback",
            "llm_called": False,
            "error": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": 0.1,
            "end_to_end_latency_ms": 0.1,
        }
        summary = summarise([row], "deterministic")
        self.assertEqual(summary["llm_calls"], 0)
        self.assertEqual(summary["fallback_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
