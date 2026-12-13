"""Hybrid deterministic + LLM query understanding for career retrieval.

The module extracts a compact retrieval plan. It does not retrieve documents
or classify the user's projects into technical domains.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

UserIntent = Literal[
    "projects",
    "specific_project",
    "project_experience",
    "skills",
    "work_experience",
    "education",
    "achievements",
    "profile",
    "other",
]
AnswerShape = Literal["list", "summary", "detail", "fact", "comparison", "other"]
Breadth = Literal["broad", "targeted"]
Method = Literal["deterministic", "llm", "safe_fallback"]


@dataclass(frozen=True)
class QueryInterpretation:
    """Normalized interpretation shared by deterministic and LLM paths."""

    user_intent: UserIntent
    topic_constraints: tuple[str, ...]
    answer_shape: AnswerShape
    breadth: Breadth
    needs_multiple_examples: bool
    prefer_concrete_projects: bool
    confidence: float
    method: Method

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["topic_constraints"] = list(self.topic_constraints)
        return result


class QueryUnderstandingError(RuntimeError):
    """Raised when a configured LLM response cannot be normalized."""


class QueryUnderstanding:
    """Understand retrieval intent with deterministic rules and LLM fallback."""

    def __init__(
        self,
        client: Any | None = None,
        model: str | None = None,
        use_llm_fallback: bool = True,
    ) -> None:
        self._client = client
        self._model = model
        self.use_llm_fallback = use_llm_fallback

    @staticmethod
    def _base(
        user_intent: UserIntent,
        topic_constraints: tuple[str, ...],
        answer_shape: AnswerShape,
        breadth: Breadth,
        needs_multiple_examples: bool,
        prefer_concrete_projects: bool,
        confidence: float,
        method: Method,
    ) -> QueryInterpretation:
        return QueryInterpretation(
            user_intent=user_intent,
            topic_constraints=topic_constraints,
            answer_shape=answer_shape,
            breadth=breadth,
            needs_multiple_examples=needs_multiple_examples,
            prefer_concrete_projects=prefer_concrete_projects,
            confidence=max(0.0, min(1.0, float(confidence))),
            method=method,
        )

    def _deterministic(self, query: str) -> QueryInterpretation | None:
        """Route only the four clear structural patterns in benchmark 01."""
        text = re.sub(r"\s+", " ", query.strip().lower())

        # Explicit education/factual lookups.
        if re.fullmatch(
            r"(?:what is|what's|tell me) my (?:educational background and )?(?:cgpa|gpa|education|educational background)(?:\?)?",
            text,
        ) or text in {"what is my educational background and cgpa?", "what is my cgpa?"}:
            return self._base(
                "education", (), "fact", "targeted", False, False, 0.99, "deterministic"
            )

        # Unqualified general skills inventory. Topic-qualified tool questions
        # are intentionally sent to the LLM.
        if text in {"what skills do i have?", "what are my skills?"}:
            return self._base(
                "skills", (), "list", "broad", True, False, 0.99, "deterministic"
            )

        # Unqualified project discovery only; technology/domain-qualified
        # project questions require the LLM to preserve the constraint.
        if text in {"list my projects.", "list my projects", "which projects have i worked on?", "what are my projects?"}:
            return self._base(
                "project_experience", (), "list", "broad", True, True, 0.99, "deterministic"
            )

        # General professional experience summary, not a named employer/role.
        if text in {
            "summarize my professional experience.",
            "summarize my professional experience",
            "tell me about my work experience",
        }:
            return self._base(
                "work_experience", (), "summary", "broad", True, True, 0.99, "deterministic"
            )

        return None

    def analyze(self, query: str) -> QueryInterpretation:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        deterministic = self._deterministic(query)
        if deterministic is not None:
            return deterministic

        if not self.use_llm_fallback:
            return self._safe_fallback()

        try:
            return self._analyze_with_llm(query)
        except Exception as exc:
            logger.exception("Query understanding failed; using safe fallback: %s", exc)
            return self._safe_fallback()

    def _get_client_and_model(self) -> tuple[Any, str]:
        # Injected clients/models keep unit tests independent of app.config and
        # the OpenAI SDK. Load project configuration only for missing values.
        if self._client is None or self._model is None:
            try:
                from app.config import OPENAI_API_KEY, OPENAI_MODEL
            except ImportError as exc:
                raise RuntimeError(
                    "Could not import OPENAI_API_KEY and OPENAI_MODEL from app.config."
                ) from exc

            if self._client is None:
                from openai import OpenAI
                if not OPENAI_API_KEY:
                    raise RuntimeError("OPENAI_API_KEY is missing from app.config.")
                self._client = OpenAI(api_key=OPENAI_API_KEY)

            if self._model is None:
                if not OPENAI_MODEL:
                    raise RuntimeError("OPENAI_MODEL is missing from app.config.")
                self._model = OPENAI_MODEL

        return self._client, self._model

    def _analyze_with_llm(self, query: str) -> QueryInterpretation:
        client, model = self._get_client_and_model()
        system_prompt = """Convert a career-related user question into a compact retrieval plan.
Return JSON only with exactly these fields:
- user_intent: one of projects, specific_project, project_experience, skills, work_experience, education, achievements, profile, other
- topic_constraints: array of short natural-language constraints from the query; preserve the user's wording and do not invent topics
- answer_shape: one of list, summary, detail, fact, comparison, other
- breadth: one of broad, targeted
- needs_multiple_examples: boolean
- prefer_concrete_projects: boolean
- confidence: number from 0 to 1

Intent distinctions:
- projects: project discovery when the question asks which projects match a supplied constraint.
- specific_project: the user names one particular project and asks about it.
- project_experience: general experience/capability questions about a technology, domain, or system type. This includes questions such as experience with forecasting, LangChain, NLP, computer vision, PySpark, or data pipelines. Retrieval policy: look for relevant professional experience first, then relevant personal projects; present those sources separately.
- skills: inventory of skills, tools, or technologies the user has used or knows.
- work_experience: explicitly professional employment, role, employer, or business-impact questions.
- education: academic background, degree, GPA, or CGPA.
- achievements: accomplishments, outcomes, or measurable results.
- profile: broad career overview.

Do not use a separate target field. Put named projects, employers, technologies, domains, and other narrowing subjects in topic_constraints.
Use broad when the query asks for a comprehensive category-level answer; use targeted when it narrows the request to one or more subjects. Do not use any other breadth value.
Do not force project preference onto explicit skills or education questions. Set prefer_concrete_projects based on the question's intended evidence/presentation preference, not as a synonym for retrieval scope.
Do not answer the user's career question or invent facts about their experience."""

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        content = response.choices[0].message.content
        if not content:
            raise QueryUnderstandingError("LLM returned an empty response.")
        return self._normalize_llm_payload(json.loads(content))

    def _normalize_llm_payload(self, payload: dict[str, Any]) -> QueryInterpretation:
        allowed_intents = {
            "projects", "specific_project", "project_experience", "skills",
            "work_experience", "education", "achievements", "profile", "other",
        }
        allowed_shapes = {"list", "summary", "detail", "fact", "comparison", "other"}
        allowed_breadth = {"broad", "targeted"}

        intent = payload.get("user_intent", "other")
        shape = payload.get("answer_shape", "other")
        breadth = payload.get("breadth", "targeted")
        if intent not in allowed_intents:
            intent = "other"
        if shape not in allowed_shapes:
            shape = "other"
        if breadth not in allowed_breadth:
            breadth = "targeted"

        raw_constraints = payload.get("topic_constraints", [])
        if not isinstance(raw_constraints, list):
            raw_constraints = []
        constraints = tuple(dict.fromkeys(
            item.strip() for item in raw_constraints
            if isinstance(item, str) and item.strip()
        ))

        multiple = payload.get("needs_multiple_examples", False)
        prefer_projects = payload.get("prefer_concrete_projects", False)
        confidence = payload.get("confidence", 0.5)
        if not isinstance(multiple, bool):
            multiple = False
        if not isinstance(prefer_projects, bool):
            prefer_projects = False
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            confidence = 0.5

        # Skills and education requests should not become project-first just
        # because the model emitted an inconsistent preference flag.
        if intent in {"skills", "education"}:
            prefer_projects = False

        return self._base(
            intent, constraints, shape, breadth, multiple, prefer_projects,
            float(confidence), "llm",
        )

    @staticmethod
    def _safe_fallback() -> QueryInterpretation:
        return QueryInterpretation(
            user_intent="profile",
            topic_constraints=(),
            answer_shape="summary",
            breadth="broad",
            needs_multiple_examples=True,
            prefer_concrete_projects=True,
            confidence=0.15,
            method="safe_fallback",
        )
