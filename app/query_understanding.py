"""Hybrid deterministic + LLM query understanding for career retrieval.

This module interprets the information request. It does not retrieve documents,
classify career domains, or decide whether a project is GenAI/ML/NLP/etc.

Simple, structurally obvious questions are handled deterministically. Queries
with topic constraints, named targets, multiple requirements, or ambiguous
wording are delegated to an LLM and normalized into the same dataclass.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from typing import Any, Literal
logger = logging.getLogger(__name__)


RequestedInformation = Literal[
    "projects",
    "specific_project",
    "skills",
    "work_experience",
    "education",
    "achievements",
    "profile",
    "other",
]
AnswerShape = Literal["list", "summary", "detail", "fact", "comparison", "other"]
Breadth = Literal["broad", "targeted", "cross_cutting"]
Method = Literal["deterministic", "llm", "safe_fallback"]


@dataclass(frozen=True)
class QueryInterpretation:
    """Normalized interpretation shared by deterministic and LLM paths."""

    requested_information: RequestedInformation
    target: str | None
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
    """Understand retrieval intent with deterministic rules and LLM fallback.

    Args:
        client: Optional OpenAI-compatible client. If omitted, an OpenAI client
            is initialized lazily only when an LLM fallback is needed.
        model: Optional model override. Defaults to app.config.OPENAI_MODEL.
        use_llm_fallback: Set False for deterministic-only tests/offline use.
    """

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
    def _has_any(text: str, phrases: tuple[str, ...]) -> bool:
        return any(re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", text) for p in phrases)

    @staticmethod
    def _base(
        requested_information: RequestedInformation,
        target: str | None,
        topic_constraints: tuple[str, ...],
        answer_shape: AnswerShape,
        breadth: Breadth,
        needs_multiple_examples: bool,
        prefer_concrete_projects: bool,
        confidence: float,
        method: Method,
    ) -> QueryInterpretation:
        return QueryInterpretation(
            requested_information=requested_information,
            target=target,
            topic_constraints=topic_constraints,
            answer_shape=answer_shape,
            breadth=breadth,
            needs_multiple_examples=needs_multiple_examples,
            prefer_concrete_projects=prefer_concrete_projects,
            confidence=max(0.0, min(1.0, float(confidence))),
            method=method,
        )

    def _deterministic(self, query: str) -> QueryInterpretation | None:
        """Handle only clear, single-purpose structural requests.

        Deliberately sends topic-qualified and multi-part questions to the LLM.
        This avoids maintaining dictionaries of domains, tools, or project names.
        """
        text = re.sub(r"\s+", " ", query.strip().lower())

        # These constructions commonly introduce a topic, named entity, or
        # second constraint. Let the LLM interpret them rather than guessing.
        qualifier_patterns = (
            r"\busing\b",
            r"\bwith\b",
            r"\binvolving\b",
            r"\brelated to\b",
            r"\bwithin\b",
            r"\bin\s+(?!general\b)",
            r"\bfor\b",
            r"\brole in\b",
            r"\bexperience in\b",
            r"\bacross\b",
            r"\band\b.*\b(and|or)\b",
        )
        if any(re.search(pattern, text) for pattern in qualifier_patterns):
            return None

        # A short explicit education/factual request is structurally clear.
        if self._has_any(
            text,
            ("cgpa", "gpa", "education", "educational background", "academic background", "degree"),
        ):
            return self._base(
                "education", None, (), "fact", "targeted", False, False, 0.98, "deterministic"
            )

        simple_skills_request = re.search(
            r"\b(what|which)\s+(are\s+)?(my\s+)?"
            r"(skills|skill set|technologies|tools|frameworks|tech stack|programming languages)\b",
            text,
        )
        if simple_skills_request:
            return self._base(
                "skills", None, (), "list", "broad", True, False, 0.96, "deterministic"
            )

        simple_project_request = re.search(
            r"\b(which|what)\s+(are\s+)?(my\s+)?projects\b|"
            r"\blist\s+(all\s+)?(my\s+)?projects\b|"
            r"\bwhat projects have i (built|worked on|completed|created)\b",
            text,
        )
        if simple_project_request:
            return self._base(
                "projects", None, (), "list", "broad", True, True, 0.97, "deterministic"
            )

        if self._has_any(
            text,
            ("work experience", "employment history", "career history", "professional experience"),
        ):
            return self._base(
                "work_experience", None, (), "summary", "broad", True, True, 0.95, "deterministic"
            )

        if self._has_any(text, ("achievements", "measurable results", "key outcomes")):
            return self._base(
                "achievements", None, (), "list", "broad", True, True, 0.94, "deterministic"
            )

        # If no safe structural rule applies, use the LLM rather than forcing
        # the query into a generic bucket with fabricated constraints.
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
        except Exception as e:
            # Keep retrieval available if query interpretation is unavailable,
            # while exposing the original error during development.
            print("\\n[QUERY UNDERSTANDING ERROR]")
            print(f"{type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

            return self._safe_fallback()

    def _get_client_and_model(self) -> tuple[Any, str]:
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

        system_prompt = """You convert a career-related user question into a compact retrieval plan.
Return JSON only with these fields:
- requested_information: one of projects, specific_project, skills, work_experience, education, achievements, profile, other
- target: a specific project/person/role/entity explicitly named by the user, otherwise null
- topic_constraints: array of short natural-language constraints explicitly present or clearly implied by the query; do not use a fixed taxonomy and do not invent technologies or domains
- answer_shape: one of list, summary, detail, fact, comparison, other
- breadth: one of broad, targeted, cross_cutting
- needs_multiple_examples: boolean
- prefer_concrete_projects: boolean
- confidence: number from 0 to 1

Interpret the information the user wants, not the technical category of their projects.
Do not classify a project as GenAI, machine learning, NLP, or any other domain unless
that is explicitly part of the user's request. Preserve topic constraints as ordinary
text, not dictionary labels.

For broad professional/career questions, prefer concrete, distinct project examples
when relevant project evidence exists. Generic profile summaries are supporting or
fallback evidence, not the default primary answer. Do not let project preference
override an explicit request for education, skills, or another specific information type.

Examples:
Question: What did I build using LangChain?
Interpretation: requested_information=projects; topic_constraints=["LangChain"];
answer_shape=list; breadth=targeted; needs_multiple_examples=true.

Question: What was my role in product taxonomy classification?
Interpretation: requested_information=specific_project; target="product taxonomy classification";
answer_shape=detail; breadth=targeted; needs_multiple_examples=false.

Question: What experience do I have with NLP and computer vision?
Interpretation: requested_information=work_experience; topic_constraints=["NLP", "computer vision"];
answer_shape=summary; breadth=cross_cutting; needs_multiple_examples=true.

Question: Which machine learning projects have I completed?
Interpretation: requested_information=projects; topic_constraints=["machine learning"];
answer_shape=list; breadth=broad; needs_multiple_examples=true.

Question: Tell me about my forecasting experience.
Interpretation: requested_information=work_experience; topic_constraints=["forecasting"];
answer_shape=summary; breadth=targeted; needs_multiple_examples=false.

Only extract what the question asks for. Do not answer the question or invent facts about the user's career."""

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
        payload = json.loads(content)
        return self._normalize_llm_payload(payload)

    def _normalize_llm_payload(self, payload: dict[str, Any]) -> QueryInterpretation:
        allowed_information = {
            "projects", "specific_project", "skills", "work_experience",
            "education", "achievements", "profile", "other",
        }
        allowed_shapes = {"list", "summary", "detail", "fact", "comparison", "other"}
        allowed_breadth = {"broad", "targeted", "cross_cutting"}

        requested = payload.get("requested_information", "other")
        shape = payload.get("answer_shape", "other")
        breadth = payload.get("breadth", "targeted")
        if requested not in allowed_information:
            requested = "other"
        if shape not in allowed_shapes:
            shape = "other"
        if breadth not in allowed_breadth:
            breadth = "targeted"

        target = payload.get("target")
        if not isinstance(target, str) or not target.strip():
            target = None
        else:
            target = target.strip()

        raw_constraints = payload.get("topic_constraints", [])
        if not isinstance(raw_constraints, list):
            raw_constraints = []
        constraints = tuple(
            dict.fromkeys(
                item.strip()
                for item in raw_constraints
                if isinstance(item, str) and item.strip()
            )
        )

        multiple = payload.get("needs_multiple_examples", False)
        prefer_projects = payload.get("prefer_concrete_projects", False)
        confidence = payload.get("confidence", 0.5)
        if not isinstance(multiple, bool):
            multiple = False
        if not isinstance(prefer_projects, bool):
            prefer_projects = False
        if not isinstance(confidence, (int, float)):
            confidence = 0.5

        # Enforce the product policy for broad professional questions. The LLM
        # may refine the interpretation, but cannot turn explicit education or
        # skill requests into project-first requests.
        if requested in {"skills", "education", "achievements"}:
            prefer_projects = False
        elif requested in {"projects", "work_experience", "profile"} and breadth in {
            "broad", "cross_cutting"
        }:
            prefer_projects = True

        return self._base(
            requested,
            target,
            constraints,
            shape,
            breadth,
            multiple,
            prefer_projects,
            float(confidence),
            "llm",
        )

    @staticmethod
    def _safe_fallback() -> QueryInterpretation:
        return QueryInterpretation(
            requested_information="profile",
            target=None,
            topic_constraints=(),
            answer_shape="summary",
            breadth="broad",
            needs_multiple_examples=True,
            prefer_concrete_projects=True,
            confidence=0.15,
            method="safe_fallback",
        )
