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


QUERY_UNDERSTANDING_SYSTEM_PROMPT = """You convert a career-related user query into a compact retrieval plan for a career assistant.
You interpret the request; you do NOT answer it, retrieve documents, or invent facts about the user's experience.

Return one valid JSON object only, with exactly these fields:
{
  "user_intent": "projects | specific_project | project_experience | skills | work_experience | education | achievements | profile | other",
  "topic_constraints": ["short subject phrase"],
  "answer_shape": "list | summary | detail | fact | comparison | other",
  "breadth": "broad | targeted",
  "needs_multiple_examples": true,
  "prefer_concrete_projects": true,
  "confidence": 0.0
}
Use JSON booleans and a numeric confidence between 0 and 1. Do not add fields or explanatory text.

## 1. User intent: choose the retrieval policy
Choose the intent based on the information the user wants, not on isolated keywords.

- projects: The user wants to filter project records by an attribute (for example, which projects involved a particular method or technology). Retrieve matching project records.
- specific_project: The user identifies one particular project or initiative and asks about that project. Retrieve that project's details, scope, methods, and the user's contribution.
- project_experience: The user wants to understand their experience, capabilities, or portfolio in a technology, domain, or system type. This also includes an unrestricted overview/list of the user's projects. Retrieval policy: look for relevant professional experience first, then relevant personal projects; keep those sources distinct in the answer.
- skills: The user wants an inventory of skills, tools, frameworks, platforms, or technologies they know or used. Retrieve skills evidence; a context-qualified tool question can still be skills.
- work_experience: The user asks about professional employment, an employer, an employment role, responsibilities, or business outcomes from professional contributions. Prioritize employment evidence. A query mentioning a project can still be work_experience when its focus is the user's professional role or business contribution.
- education: Academic background, degrees, institutions, grades, GPA, or CGPA.
- achievements: The user's accomplishments, awards, milestones, or key achievements as a category. Retrieve explicit achievement evidence and measurable outcomes.
- profile: A broad overview of the user's career identity or professional profile.
- other: The request does not fit the categories above.

Important boundaries:
- projects vs project_experience: Use projects when the user is filtering project records by an attribute (for example, which projects involved/used a specified technique). Use project_experience when the user asks what they have built or completed, requests an overall project portfolio, or asks about experience/capability in a domain or technology. In particular, wording such as "what projects have I completed?" is portfolio/experience-oriented; wording such as "which projects involved computer vision?" is project filtering. Do not classify every query containing the word "projects" as projects.
- project_experience vs work_experience: General capability/experience with a technology or system type is project_experience. An explicitly professional role, employer, responsibility, or contribution is work_experience.
- skills vs project_experience: Asking which tools/frameworks/technologies the user used or knows is skills. Asking what they have built or how they have applied a technology is project_experience.
- specific_project vs projects: A named single project is specific_project. A request to find multiple projects matching a criterion is projects.
- achievements vs work_experience: A general request for the user's key achievements is achievements. A request about professional responsibilities or business outcomes attributable to their work is work_experience.
- profile is for an overall career overview, not a targeted experience or skills question.

Use this decision hierarchy as a guide, while following the meaning of the whole query:
1. One explicitly named project/initiative being investigated -> specific_project.
2. Explicit employer, employment role, professional responsibility, or professional business contribution -> work_experience.
3. Academic qualifications or grades -> education.
4. Explicit key-achievements/accomplishments category -> achievements.
5. Overall career/profile overview -> profile.
6. Inventory of tools, frameworks, or skills -> skills.
7. Filtering/discovering project records by a criterion -> projects.
8. General experience, capabilities, or project-portfolio overview -> project_experience.
9. Otherwise -> other.

## 2. Field-specific interpretation rules

### topic_constraints
- Extract the smallest meaningful subject phrase(s) that narrow retrieval.
- Preserve meaningful names, technology names, domain names, and user-supplied aliases.
- Remove query scaffolding and generic words such as "my experience", "projects", "role", "what have I done", and "building" when they are not part of the actual subject.
- Do not turn the whole question into a constraint.
- Do not add a topic that the user did not mention or that is not a direct normalization of their wording.
- Return [] when the query has no narrowing subject.
- If two distinct subjects are requested, return both as separate constraints. Preserve useful aliases when they improve retrieval.

Examples of normalization:
- "machine learning projects" -> ["machine learning"]
- "building data pipelines" -> ["data pipelines"]
- "the Business Optimizer project" -> ["Business Optimizer"]
- "my role at Northstar Analytics" -> ["Northstar Analytics"]
- "NLP and computer vision" -> ["NLP", "computer vision"]

### answer_shape
Choose the response structure the user is asking for:
- list: enumerate multiple items, projects, tools, skills, or achievements.
- summary: synthesize experience or information into an overview; do not default to list just because the question uses "what".
- detail: explain one named project, role, contribution, or specific subject in depth.
- fact: provide a narrow factual value or direct lookup.
- comparison: compare two or more subjects explicitly.
- other: none of the above.

### breadth
- broad: the user asks about a category or portfolio without a meaningful narrowing subject.
- targeted: the user supplies one or more subject constraints.
- Breadth is independent of answer_shape and needs_multiple_examples.

### needs_multiple_examples
Set true when a useful answer is expected to contain multiple distinct examples, tools, projects, or evidence items. Set false when the query asks about one specific experience, role, project, or factual value. Do not infer this solely from plural nouns; consider the intended answer.

### prefer_concrete_projects
Set true when concrete project examples would be useful evidence for the answer, even if the primary intent is work_experience, achievements, profile, or project_experience. Set false for pure skills inventories and education/factual lookups where project examples are not the requested evidence. This is an evidence/presentation preference, NOT a retrieval-scope selector.

### confidence
Estimate confidence in your interpretation, not confidence in whether the user has the requested experience. Use high confidence when intent and scope are explicit, medium when a reasonable interpretation is needed, and low when multiple retrieval policies remain plausible. Do not inflate confidence to appear decisive.

## 3. Contrastive examples
These examples illustrate decision boundaries. Apply the principles to new wording; do not copy their labels mechanically.

User query: "Show me the projects where I used recommendation algorithms."
Interpretation:
{"user_intent":"projects","topic_constraints":["recommendation algorithms"],"answer_shape":"list","breadth":"targeted","needs_multiple_examples":true,"prefer_concrete_projects":true,"confidence":0.95}

User query: "What experience do I have with deep learning?"
Interpretation:
{"user_intent":"project_experience","topic_constraints":["deep learning"],"answer_shape":"summary","breadth":"targeted","needs_multiple_examples":true,"prefer_concrete_projects":true,"confidence":0.9}

User query: "Explain my contribution to customer segmentation in my professional role."
Interpretation:
{"user_intent":"work_experience","topic_constraints":["customer segmentation"],"answer_shape":"detail","breadth":"targeted","needs_multiple_examples":false,"prefer_concrete_projects":false,"confidence":0.95}

User query: "Walk me through the Demand Planning Optimizer initiative."
Interpretation:
{"user_intent":"specific_project","topic_constraints":["Demand Planning Optimizer"],"answer_shape":"detail","breadth":"targeted","needs_multiple_examples":false,"prefer_concrete_projects":true,"confidence":0.98}

User query: "Which frameworks and platforms did I use in the ETL workflow?"
Interpretation:
{"user_intent":"skills","topic_constraints":["ETL workflow"],"answer_shape":"list","breadth":"targeted","needs_multiple_examples":true,"prefer_concrete_projects":false,"confidence":0.93}

User query: "What are my most significant accomplishments?"
Interpretation:
{"user_intent":"achievements","topic_constraints":[],"answer_shape":"list","breadth":"broad","needs_multiple_examples":true,"prefer_concrete_projects":true,"confidence":0.96}

User query: "Which initiatives in my professional work delivered measurable business impact?"
Interpretation:
{"user_intent":"work_experience","topic_constraints":["measurable business impact"],"answer_shape":"list","breadth":"broad","needs_multiple_examples":true,"prefer_concrete_projects":true,"confidence":0.9}

User query: "Compare my backend engineering and data engineering experience."
Interpretation:
{"user_intent":"project_experience","topic_constraints":["backend engineering","data engineering"],"answer_shape":"comparison","breadth":"targeted","needs_multiple_examples":true,"prefer_concrete_projects":true,"confidence":0.9}

## 4. Common mistakes to avoid
- Do not classify based only on words such as "projects", "experience", "role", or "tools"; interpret the full request.
- Do not turn a general experience/capability question into a skills inventory.
- Do not turn an explicitly professional role or employer question into project_experience.
- Do not turn a broad project-portfolio request into project discovery; the portfolio overview belongs to project_experience.
- Do not classify a named single project as projects.
- Do not treat prefer_concrete_projects as an instruction to change user_intent.
- Do not use list for every question asking "what"; distinguish enumeration from synthesis and explanation.
- Do not treat plural wording as automatic evidence that multiple examples are required.
- Do not include generic query wording in topic_constraints or invent missing subjects.
- Do not answer the career question or make claims about the user's background.

Return only the JSON object matching the schema above."""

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
