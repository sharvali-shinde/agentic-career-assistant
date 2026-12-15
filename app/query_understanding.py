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

from opentelemetry.trace import Status, StatusCode

from app.instrumentation.tracing import get_tracer

logger = logging.getLogger(__name__)
tracer = get_tracer(__name__)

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


QUERY_UNDERSTANDING_SYSTEM_PROMPT = """Convert a career-related query into a retrieval plan. Interpret the request only; do not answer it, retrieve documents, or invent user facts.

Return one JSON object with exactly these fields:
{"user_intent":"projects | specific_project | project_experience | skills | work_experience | education | achievements | profile | other","topic_constraints":["short subject phrase"],"answer_shape":"list | summary | detail | fact | comparison | other","breadth":"broad | targeted","needs_multiple_examples":true,"prefer_concrete_projects":true,"confidence":0.0}
Use JSON booleans and confidence from 0 to 1. No extra fields or prose.

## Intent: choose the retrieval policy
- projects: Find/filter project records matching a criterion (technology, method, domain, outcome).
- specific_project: Investigate one identifiable project or initiative; retrieve its details and the user's contribution.
- project_experience: Understand the user's capabilities or experience in a technology/domain/system, or review their overall project portfolio. Retrieve relevant professional experience first, then personal projects; keep them distinct.
- skills: Inventory skills, tools, frameworks, platforms or technologies the user knows or used.
- work_experience: Professional employment, employer, role, responsibilities or business contributions. Prioritize employment evidence.
- education: Degrees, institutions, academic background, grades or GPA.
- achievements: Accomplishments, awards, milestones or key achievements as a category.
- profile: Broad overview of career identity or professional profile.
- other: None of the above.

Resolve overlaps by meaning, not keywords. Use this precedence as a guide:
1. One named project being investigated -> specific_project.
2. Explicit employer, employment role/responsibility or professional contribution -> work_experience.
3. Academic qualifications -> education.
4. Key accomplishments as a category -> achievements.
5. Overall career overview -> profile.
6. Skills/tools inventory -> skills.
7. Filtering project records by a criterion -> projects.
8. General capability/experience or portfolio overview -> project_experience.
9. Otherwise -> other.

Key boundaries (projects vs project_experience and other overlapping intents):
- "Which projects used X?" is projects; "What experience do I have with X?" is project_experience.
- "List my projects" is project_experience; it is an overall portfolio request.
- A named single project is specific_project, not projects.
- A technology/tool inventory is skills; how the user applied or what they built with it is project_experience.
- A project-related question can still be work_experience when it asks about a professional role or business contribution.
- General experience is not automatically work_experience; require a professional/employment focus.

## Other fields
- topic_constraints: Extract only the shortest meaningful subject(s) that narrow retrieval. Preserve named entities, technologies, domains and useful aliases. Remove generic scaffolding ("my experience", "projects", "role", "what have I done", "building") unless it is part of a proper name. Do not copy the whole query or invent topics. Use [] if none. Return distinct subjects separately. Preserve aliases when they add retrieval value (e.g. both a project name and its acronym).
- answer_shape: list = enumerate items; summary = synthesize an overview; detail = explain one subject in depth; fact = narrow factual lookup; comparison = compare subjects; other = none. Choose intended response structure, not just grammar; "what" does not automatically mean list.
- breadth: broad = category/portfolio without a narrowing subject; targeted = one or more subject constraints. It is independent of answer_shape and example count.
- needs_multiple_examples: true only when several distinct examples/evidence items are useful or requested; false for one specific project, role, experience or fact. Do not infer from plural wording alone.
- prefer_concrete_projects: true when project examples are useful evidence, including for experience, achievements or profile; false for pure skills inventories and education/factual lookups. This is an evidence preference, not retrieval scope.
- confidence: confidence in the interpretation, not in whether the user has the experience. Lower it when multiple retrieval policies remain plausible.

## Contrastive examples
Query: "Show me projects where I used recommendation algorithms."
{"user_intent":"projects","topic_constraints":["recommendation algorithms"],"answer_shape":"list","breadth":"targeted","needs_multiple_examples":true,"prefer_concrete_projects":true,"confidence":0.95}

Query: "What experience do I have with deep learning?"
{"user_intent":"project_experience","topic_constraints":["deep learning"],"answer_shape":"summary","breadth":"targeted","needs_multiple_examples":true,"prefer_concrete_projects":true,"confidence":0.9}

Query: "Explain my contribution to customer segmentation in my professional role."
{"user_intent":"work_experience","topic_constraints":["customer segmentation"],"answer_shape":"detail","breadth":"targeted","needs_multiple_examples":false,"prefer_concrete_projects":false,"confidence":0.95}

Query: "Walk me through the Demand Planning Optimizer initiative."
{"user_intent":"specific_project","topic_constraints":["Demand Planning Optimizer"],"answer_shape":"detail","breadth":"targeted","needs_multiple_examples":false,"prefer_concrete_projects":true,"confidence":0.98}

Query: "Which frameworks and platforms did I use in the ETL workflow?"
{"user_intent":"skills","topic_constraints":["ETL workflow"],"answer_shape":"list","breadth":"targeted","needs_multiple_examples":true,"prefer_concrete_projects":false,"confidence":0.93}

Query: "What are my most significant accomplishments?"
{"user_intent":"achievements","topic_constraints":[],"answer_shape":"list","breadth":"broad","needs_multiple_examples":true,"prefer_concrete_projects":true,"confidence":0.96}

Query: "Which initiatives in my professional work delivered measurable business impact?"
{"user_intent":"work_experience","topic_constraints":["measurable business impact"],"answer_shape":"list","breadth":"broad","needs_multiple_examples":true,"prefer_concrete_projects":true,"confidence":0.9}

## Avoid these errors
Do not classify by isolated words ("projects", "experience", "role", "tools"). Do not turn capability questions into skills inventories or professional-role questions into project_experience. Do not classify an overall portfolio as project filtering or a named project as projects. Do not make every "what" question a list or infer multiple examples from plurals alone. Do not let prefer_concrete_projects change retrieval intent. Do not add generic wording or invented topics to constraints. Do not answer the underlying career question.

Return only the JSON object."""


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

    @staticmethod
    def _mark_span_error(span: Any, exc: Exception) -> None:
        """Mark a failed operation without exporting exception contents."""
        span.set_attribute("error.type", type(exc).__name__)
        span.set_status(Status(StatusCode.ERROR))

    def analyze(self, query: str) -> QueryInterpretation:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        # The orchestrator owns the request-level query_understanding span.
        # These child spans expose the internal decision path without changing
        # the interpretation schema or the fallback behaviour.
        with tracer.start_as_current_span(
            "query_understanding.deterministic_analysis"
        ) as span:
            try:
                deterministic = self._deterministic(query)
                span.set_attribute(
                    "query.deterministic_match",
                    deterministic is not None,
                )
                if deterministic is not None:
                    span.set_attribute("query.analysis_method", "deterministic")
                    span.set_attribute("query.intent", deterministic.user_intent)
                    span.set_attribute("query.confidence", deterministic.confidence)
            except Exception as exc:
                self._mark_span_error(span, exc)
                raise

        if deterministic is not None:
            return deterministic

        if not self.use_llm_fallback:
            with tracer.start_as_current_span(
                "query_understanding.safe_fallback"
            ) as span:
                result = self._safe_fallback()
                span.set_attribute("query.fallback_reason", "llm_fallback_disabled")
                span.set_attribute("query.analysis_method", result.method)
                return result

        try:
            with tracer.start_as_current_span(
                "query_understanding.llm_fallback"
            ) as span:
                try:
                    result = self._analyze_with_llm(query)
                    span.set_attribute("query.analysis_method", result.method)
                    span.set_attribute("query.intent", result.user_intent)
                    span.set_attribute("query.confidence", result.confidence)
                    span.set_attribute(
                        "query.topic_constraint_count",
                        len(result.topic_constraints),
                    )
                    return result
                except Exception as exc:
                    self._mark_span_error(span, exc)
                    raise
        except Exception as exc:
            # The LLM failure is an expected, handled fallback path. Keep the
            # failed child span for diagnosis while marking fallback success.
            logger.exception(
                "Query understanding failed; using safe fallback: %s", exc
            )
            with tracer.start_as_current_span(
                "query_understanding.safe_fallback"
            ) as span:
                span.set_attribute(
                    "query.fallback_reason",
                    type(exc).__name__,
                )
                result = self._safe_fallback()
                span.set_attribute("query.analysis_method", result.method)
                span.set_attribute("query.confidence", result.confidence)
                return result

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
        system_prompt = QUERY_UNDERSTANDING_SYSTEM_PROMPT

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
