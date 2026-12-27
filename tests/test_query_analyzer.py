import unittest

from app.query_analyzer import (
    QueryAnalyzer,
    derive_runtime_metadata,
    metadata_relevance_score,
    weighted_rrf_score,
)


class TestGenericQueryAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = QueryAnalyzer()

    def test_agentic_systems_built_is_project_discovery(self):
        result = self.analyzer.analyze("What agentic AI systems have I built?")
        self.assertEqual(result.intents, ("project_discovery",))
        self.assertEqual(result.preferred_evidence, ("project", "work_experience", "profile_summary"))

    def test_langchain_build_query_is_project_discovery_without_tech_dictionary(self):
        result = self.analyzer.analyze("What did I build using LangChain?")
        self.assertEqual(result.intents, ("project_discovery",))
        self.assertEqual(result.entities, ())

    def test_cloud_tools_query_is_generic_skills_lookup(self):
        result = self.analyzer.analyze("Which cloud data tools have I used?")
        self.assertEqual(result.intents, ("skills_lookup",))

    def test_forecasting_experience_is_experience_lookup(self):
        result = self.analyzer.analyze("Tell me about my forecasting experience.")
        self.assertEqual(result.intents, ("experience_lookup",))

    def test_product_taxonomy_role_is_experience_lookup(self):
        result = self.analyzer.analyze(
            "What was my role in product taxonomy classification?"
        )
        self.assertEqual(result.intents, ("experience_lookup",))

    def test_education_query(self):
        result = self.analyzer.analyze("What is my educational background and CGPA?")
        self.assertEqual(result.intents, ("education_lookup",))
        self.assertEqual(result.preferred_evidence, ("education",))

    def test_machine_learning_projects_is_generic_project_discovery(self):
        result = self.analyzer.analyze(
            "Which machine learning projects have I completed?"
        )
        self.assertEqual(result.intents, ("project_discovery",))
        self.assertEqual(result.preferred_evidence, ("project", "work_experience", "profile_summary"))

    def test_nlp_cv_experience_does_not_need_domain_branch(self):
        result = self.analyzer.analyze(
            "What experience do I have with NLP and computer vision?"
        )
        self.assertEqual(result.intents, ("experience_lookup",))

    def test_empty_query_raises(self):
        with self.assertRaises(ValueError):
            self.analyzer.analyze("   ")

    def test_weights_sum_to_one(self):
        result = self.analyzer.analyze("Which projects have I built?")
        self.assertAlmostEqual(result.semantic_weight + result.bm25_weight, 1.0)


class TestGenericMetadata(unittest.TestCase):
    def test_project_identity_comes_from_structure_not_topic_keywords(self):
        taxonomy = {
            "source": "career_pdf",
            "section": "work_experience",
            "title": "AIML Senior Associate – Project I",
            "text": "Product taxonomy classification using retrieval and reranking.",
        }
        metadata = derive_runtime_metadata(taxonomy)
        self.assertIn("project", metadata["tags"])
        self.assertNotIn("machine_learning", metadata["tags"])
        self.assertNotIn("genai", metadata["tags"])

    def test_new_project_does_not_require_domain_dictionary(self):
        new_project = {
            "source": "career_pdf",
            "section": "projects_and_leadership",
            "title": "A New Unseen Project",
            "text": "Designed and delivered a new application.",
        }
        metadata = derive_runtime_metadata(new_project)
        self.assertIn("project", metadata["tags"])
        self.assertEqual(metadata["record_type"], "project")

    def test_profile_summary_is_structurally_identified(self):
        document = {
            "source": "profile_summary",
            "section": "document",
            "title": "Profile Summary",
            "text": "Career summary text.",
        }
        metadata = derive_runtime_metadata(document)
        self.assertIn("profile_summary", metadata["tags"])

    def test_quantified_evidence_is_domain_agnostic(self):
        document = {
            "source": "career_pdf",
            "section": "work_experience",
            "title": "Role",
            "text": "Reduced processing time by 30% and reviewed 1000 queries.",
        }
        metadata = derive_runtime_metadata(document)
        self.assertIn("quantified_evidence", metadata["tags"])

    def test_metadata_score_checks_structure_only(self):
        analyzer = QueryAnalyzer()
        analysis = analyzer.analyze("Which projects have I completed?")
        document = {
            "source": "career_pdf",
            "section": "work_experience",
            "title": "Project I",
            "text": "A GenAI product taxonomy classification system.",
        }
        score, matched_evidence, matched_entities = metadata_relevance_score(
            document, analysis
        )
        self.assertEqual(score, 1.0)
        self.assertEqual(matched_evidence, ["project", "work_experience"])
        self.assertEqual(matched_entities, [])


class TestScoring(unittest.TestCase):
    def test_weighted_rrf(self):
        score = weighted_rrf_score(1, 2, 0.5, 0.5)
        self.assertAlmostEqual(score, (0.5 / 61) + (0.5 / 62))

    def test_missing_rank_contributes_zero(self):
        score = weighted_rrf_score(1, None, 0.6, 0.4)
        self.assertAlmostEqual(score, 0.6 / 61)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestQueryInterpretationAdapter(unittest.TestCase):
    def test_specific_project_interpretation_drives_targeted_retrieval(self):
        interpretation = {
            "user_intent": "specific_project",
            "topic_constraints": ["Demand Planning Optimizer"],
            "breadth": "targeted",
        }
        result = QueryAnalyzer().analyze_interpretation(interpretation)
        self.assertEqual(result.intents, ("project_detail",))
        self.assertEqual(result.scope, "targeted")
        self.assertIn("project", result.preferred_evidence)
        self.assertEqual(result.entities, ("Demand Planning Optimizer",))
        self.assertAlmostEqual(result.semantic_weight + result.bm25_weight, 1.0)

    def test_skills_interpretation_does_not_prefer_project_only_evidence(self):
        result = QueryAnalyzer().analyze_interpretation({
            "user_intent": "skills",
            "topic_constraints": ["LangChain"],
            "breadth": "targeted",
        })
        self.assertEqual(result.intents, ("skills_lookup",))
        self.assertEqual(result.scope, "targeted")
        self.assertIn("skills", result.preferred_evidence)
        self.assertEqual(result.entities, ("LangChain",))

    def test_unknown_intent_uses_safe_profile_policy(self):
        result = QueryAnalyzer().analyze_interpretation({"user_intent": "unknown"})
        self.assertEqual(result.intents, ("profile_lookup",))
        self.assertEqual(result.scope, "broad")

    def test_invalid_interpretation_type_raises(self):
        with self.assertRaises(TypeError):
            QueryAnalyzer().analyze_interpretation("skills")
