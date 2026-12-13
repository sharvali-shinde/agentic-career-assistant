import json
import unittest
from types import SimpleNamespace

from app.query_understanding import QueryUnderstanding


class FakeCompletions:
    def __init__(self, content=None, error=None):
        self.content = content
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


class FakeClient:
    def __init__(self, content=None, error=None):
        self.completions = FakeCompletions(content, error)
        self.chat = SimpleNamespace(completions=self.completions)


def llm_payload(**overrides):
    payload = {
        "user_intent": "project_experience",
        "topic_constraints": ["LangChain"],
        "answer_shape": "list",
        "breadth": "targeted",
        "needs_multiple_examples": True,
        "prefer_concrete_projects": True,
        "confidence": 0.9,
    }
    payload.update(overrides)
    return payload


class TestDeterministicPath(unittest.TestCase):
    def setUp(self):
        self.analyzer = QueryUnderstanding(use_llm_fallback=False)

    def test_frozen_benchmark_deterministic_queries(self):
        cases = [
            ("What is my educational background and CGPA?", "education", "fact", "targeted"),
            ("What is my CGPA?", "education", "fact", "targeted"),
            ("List my projects.", "project_experience", "list", "broad"),
            ("What skills do I have?", "skills", "list", "broad"),
            ("Summarize my professional experience.", "work_experience", "summary", "broad"),
        ]
        for query, intent, shape, breadth in cases:
            with self.subTest(query=query):
                result = self.analyzer.analyze(query)
                self.assertEqual(result.user_intent, intent)
                self.assertEqual(result.answer_shape, shape)
                self.assertEqual(result.breadth, breadth)
                self.assertEqual(result.method, "deterministic")

    def test_qualified_and_ambiguous_queries_use_fallback_when_offline(self):
        queries = [
            "What did I build using LangChain?",
            "What are my key achievements?",
            "Which projects involved computer vision?",
        ]
        for query in queries:
            with self.subTest(query=query):
                self.assertEqual(self.analyzer.analyze(query).method, "safe_fallback")

    def test_empty_query_raises(self):
        with self.assertRaises(ValueError):
            self.analyzer.analyze("  ")


class TestLLMFallback(unittest.TestCase):
    def test_system_prompt_contains_taxonomy_boundaries_and_few_shot_examples(self):
        client = FakeClient(json.dumps(llm_payload()))
        QueryUnderstanding(client=client, model="test-model").analyze(
            "What experience do I have with LangChain?"
        )
        prompt = client.completions.calls[0]["messages"][0]["content"]
        self.assertIn("projects vs project_experience", prompt)
        self.assertIn("specific_project", prompt)
        self.assertIn("topic_constraints", prompt)
        self.assertIn("What experience do I have with deep learning?", prompt)
        self.assertIn("measurable business impact", prompt)
        self.assertIn("confidence", prompt)

    def test_project_experience_preserves_topic_constraint(self):
        client = FakeClient(json.dumps(llm_payload()))
        result = QueryUnderstanding(client=client, model="test-model").analyze(
            "What did I build using LangChain?"
        )
        self.assertEqual(result.user_intent, "project_experience")
        self.assertEqual(result.topic_constraints, ("LangChain",))
        self.assertEqual(result.method, "llm")
        self.assertEqual(client.completions.calls[0]["model"], "test-model")

    def test_specific_project_uses_constraint_not_target_field(self):
        payload = llm_payload(
            user_intent="specific_project",
            topic_constraints=["Business Optimizer"],
            answer_shape="detail",
            needs_multiple_examples=False,
        )
        result = QueryUnderstanding(
            client=FakeClient(json.dumps(payload)), model="test-model"
        ).analyze("Tell me about the Business Optimizer project.")
        self.assertEqual(result.user_intent, "specific_project")
        self.assertEqual(result.topic_constraints, ("Business Optimizer",))
        self.assertFalse(hasattr(result, "target"))

    def test_project_experience_is_distinct_from_work_experience(self):
        project_result = QueryUnderstanding(
            client=FakeClient(json.dumps(llm_payload(user_intent="project_experience"))),
            model="test-model",
        ).analyze("Tell me about my forecasting experience.")
        work_result = QueryUnderstanding(
            client=FakeClient(json.dumps(llm_payload(
                user_intent="work_experience",
                topic_constraints=["TELUS International"],
                answer_shape="detail",
                needs_multiple_examples=False,
                prefer_concrete_projects=False,
            ))),
            model="test-model",
        ).analyze("What was my role at TELUS International?")
        self.assertEqual(project_result.user_intent, "project_experience")
        self.assertEqual(work_result.user_intent, "work_experience")

    def test_only_benchmark_breadth_values_are_accepted(self):
        result = QueryUnderstanding(
            client=FakeClient(json.dumps(llm_payload(breadth="not_a_valid_value"))),
            model="test-model",
        ).analyze("Compare my NLP and computer vision projects.")
        self.assertEqual(result.breadth, "targeted")

    def test_invalid_model_fields_are_normalized(self):
        payload = {
            "user_intent": "new_category",
            "topic_constraints": "not a list",
            "answer_shape": "paragraphs",
            "breadth": "huge",
            "needs_multiple_examples": "yes",
            "prefer_concrete_projects": "yes",
            "confidence": "high",
        }
        result = QueryUnderstanding(
            client=FakeClient(json.dumps(payload)), model="test-model"
        ).analyze("A complex career question involving several things")
        self.assertEqual(result.user_intent, "other")
        self.assertEqual(result.topic_constraints, ())
        self.assertEqual(result.answer_shape, "other")
        self.assertEqual(result.breadth, "targeted")
        self.assertFalse(result.needs_multiple_examples)
        self.assertFalse(result.prefer_concrete_projects)

    def test_skills_and_education_cannot_be_forced_project_first(self):
        for intent in ("skills", "education"):
            with self.subTest(intent=intent):
                result = QueryUnderstanding(
                    client=FakeClient(json.dumps(llm_payload(
                        user_intent=intent, prefer_concrete_projects=True
                    ))),
                    model="test-model",
                ).analyze("A qualified question about my background")
                self.assertFalse(result.prefer_concrete_projects)

    def test_llm_failure_returns_safe_fallback(self):
        result = QueryUnderstanding(
            client=FakeClient(error=RuntimeError("temporary outage")),
            model="test-model",
        ).analyze("What did I build using LangChain?")
        self.assertEqual(result.method, "safe_fallback")
        self.assertEqual(result.confidence, 0.15)
        self.assertEqual(result.user_intent, "profile")


if __name__ == "__main__":
    unittest.main(verbosity=2)
