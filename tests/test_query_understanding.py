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
        message = SimpleNamespace(content=self.content)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class FakeClient:
    def __init__(self, content=None, error=None):
        self.completions = FakeCompletions(content, error)
        self.chat = SimpleNamespace(completions=self.completions)


class TestDeterministicPath(unittest.TestCase):
    def setUp(self):
        self.analyzer = QueryUnderstanding(use_llm_fallback=False)

    def test_simple_project_discovery_is_deterministic(self):
        result = self.analyzer.analyze("Which projects have I worked on?")
        self.assertEqual(result.requested_information, "projects")
        self.assertEqual(result.answer_shape, "list")
        self.assertTrue(result.prefer_concrete_projects)
        self.assertEqual(result.method, "deterministic")

    def test_simple_education_lookup_is_deterministic(self):
        result = self.analyzer.analyze("What is my CGPA?")
        self.assertEqual(result.requested_information, "education")
        self.assertEqual(result.answer_shape, "fact")
        self.assertFalse(result.prefer_concrete_projects)

    def test_simple_skills_lookup_is_deterministic(self):
        result = self.analyzer.analyze("What skills do I have?")
        self.assertEqual(result.requested_information, "skills")
        self.assertFalse(result.prefer_concrete_projects)

    def test_simple_work_experience_is_project_first(self):
        result = self.analyzer.analyze("Tell me about my work experience")
        self.assertEqual(result.requested_information, "work_experience")
        self.assertTrue(result.prefer_concrete_projects)

    def test_topic_qualified_question_does_not_get_forced_into_rules(self):
        result = self.analyzer.analyze("What did I build using LangChain?")
        self.assertEqual(result.method, "safe_fallback")
        self.assertEqual(result.confidence, 0.15)

    def test_empty_query_raises(self):
        with self.assertRaises(ValueError):
            self.analyzer.analyze("  ")


class TestLLMFallback(unittest.TestCase):
    def test_langchain_question_preserves_topic_constraint(self):
        payload = {
            "requested_information": "projects",
            "target": None,
            "topic_constraints": ["LangChain"],
            "answer_shape": "list",
            "breadth": "targeted",
            "needs_multiple_examples": True,
            "prefer_concrete_projects": True,
            "confidence": 0.94,
        }
        client = FakeClient(json.dumps(payload))
        analyzer = QueryUnderstanding(client=client, model="test-model")

        result = analyzer.analyze("What did I build using LangChain?")

        self.assertEqual(result.requested_information, "projects")
        self.assertEqual(result.topic_constraints, ("LangChain",))
        self.assertEqual(result.method, "llm")
        self.assertEqual(client.completions.calls[0]["model"], "test-model")

    def test_specific_project_question_extracts_target(self):
        payload = {
            "requested_information": "specific_project",
            "target": "product taxonomy classification",
            "topic_constraints": [],
            "answer_shape": "detail",
            "breadth": "targeted",
            "needs_multiple_examples": False,
            "prefer_concrete_projects": False,
            "confidence": 0.92,
        }
        analyzer = QueryUnderstanding(
            client=FakeClient(json.dumps(payload)), model="test-model"
        )
        result = analyzer.analyze(
            "What was my role in product taxonomy classification?"
        )
        self.assertEqual(result.requested_information, "specific_project")
        self.assertEqual(result.target, "product taxonomy classification")

    def test_cross_domain_experience_question(self):
        payload = {
            "requested_information": "work_experience",
            "target": None,
            "topic_constraints": ["NLP", "computer vision"],
            "answer_shape": "summary",
            "breadth": "cross_cutting",
            "needs_multiple_examples": True,
            "prefer_concrete_projects": False,
            "confidence": 0.9,
        }
        analyzer = QueryUnderstanding(
            client=FakeClient(json.dumps(payload)), model="test-model"
        )
        result = analyzer.analyze(
            "What experience do I have with NLP and computer vision?"
        )
        self.assertEqual(result.topic_constraints, ("NLP", "computer vision"))
        # Broad professional questions enforce the project-first policy.
        self.assertTrue(result.prefer_concrete_projects)

    def test_machine_learning_projects_keeps_topic_as_free_text(self):
        payload = {
            "requested_information": "projects",
            "target": None,
            "topic_constraints": ["machine learning"],
            "answer_shape": "list",
            "breadth": "broad",
            "needs_multiple_examples": True,
            "prefer_concrete_projects": True,
            "confidence": 0.91,
        }
        analyzer = QueryUnderstanding(
            client=FakeClient(json.dumps(payload)), model="test-model"
        )
        result = analyzer.analyze("Which machine learning projects have I completed?")
        self.assertEqual(result.topic_constraints, ("machine learning",))
        self.assertTrue(result.prefer_concrete_projects)

    def test_invalid_model_fields_are_normalized(self):
        payload = {
            "requested_information": "some_new_category",
            "target": 123,
            "topic_constraints": "not a list",
            "answer_shape": "paragraphs",
            "breadth": "huge",
            "needs_multiple_examples": "yes",
            "prefer_concrete_projects": "yes",
            "confidence": "high",
        }
        analyzer = QueryUnderstanding(
            client=FakeClient(json.dumps(payload)), model="test-model"
        )
        result = analyzer.analyze("A complex career question involving several things")
        self.assertEqual(result.requested_information, "other")
        self.assertIsNone(result.target)
        self.assertEqual(result.topic_constraints, ())
        self.assertEqual(result.answer_shape, "other")
        self.assertEqual(result.breadth, "targeted")
        self.assertFalse(result.needs_multiple_examples)

    def test_llm_failure_returns_low_confidence_safe_fallback(self):
        analyzer = QueryUnderstanding(
            client=FakeClient(error=RuntimeError("temporary outage")),
            model="test-model",
        )
        result = analyzer.analyze("What did I build using LangChain?")
        self.assertEqual(result.method, "safe_fallback")
        self.assertEqual(result.confidence, 0.15)
        self.assertTrue(result.prefer_concrete_projects)

    def test_explicit_skills_request_is_not_overridden_by_project_policy(self):
        payload = {
            "requested_information": "skills",
            "target": None,
            "topic_constraints": ["cloud data tools"],
            "answer_shape": "list",
            "breadth": "broad",
            "needs_multiple_examples": True,
            "prefer_concrete_projects": True,
            "confidence": 0.9,
        }
        analyzer = QueryUnderstanding(
            client=FakeClient(json.dumps(payload)), model="test-model"
        )
        result = analyzer.analyze("Which cloud data tools have I used?")
        self.assertFalse(result.prefer_concrete_projects)


if __name__ == "__main__":
    unittest.main(verbosity=2)
