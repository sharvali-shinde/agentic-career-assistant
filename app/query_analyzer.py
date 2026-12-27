"""Generic query understanding and structural metadata for career RAG.

This module deliberately avoids project-, domain-, and technology-specific
keyword dictionaries. It classifies retrieval tasks and derives metadata from
source structure, not from a manually maintained career taxonomy.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class QueryAnalysis:
    """Retrieval-oriented interpretation of a natural-language query."""

    intents: tuple[str, ...]
    # Retained for compatibility with the current retriever API. Generic v1
    # does not attempt to extract named technologies or project entities.
    entities: tuple[str, ...]
    scope: str
    preferred_evidence: tuple[str, ...]
    semantic_weight: float
    bm25_weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _contains_phrase(text: str, phrase: str) -> bool:
    pattern = r"(?<!\w)" + re.escape(phrase.lower()) + r"(?!\w)"
    return re.search(pattern, text.lower()) is not None


def _contains_any(text: str, phrases: Iterable[str]) -> bool:
    return any(_contains_phrase(text, phrase) for phrase in phrases)


def _unique(items: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item for item in items if item))


class QueryAnalyzer:
    """Classify what kind of career evidence the user wants to retrieve."""

    def analyze_interpretation(self, interpretation: Any) -> QueryAnalysis:
        """Translate the upstream query-understanding plan into retrieval policy.

        QueryUnderstanding owns semantic intent and topic extraction; this
        adapter maps that intent onto the retriever's structural evidence
        preferences and RRF weights. The original query remains the search
        text, so its topic constraints are still present in semantic/BM25 search.
        """
        if hasattr(interpretation, "to_dict"):
            payload = interpretation.to_dict()
        elif isinstance(interpretation, dict):
            payload = interpretation
        else:
            raise TypeError("interpretation must be a mapping or expose to_dict().")

        intent = payload.get("user_intent", "other")
        policies = {
            "education": (("education_lookup",), "targeted", ("education",), 0.35, 0.65),
            "skills": (("skills_lookup",), "broad", ("skills", "work_experience", "project", "profile_summary"), 0.45, 0.55),
            "achievements": (("impact_lookup",), "broad", ("quantified_evidence", "project", "work_experience"), 0.55, 0.45),
            "work_experience": (("experience_lookup",), "broad", ("work_experience", "project", "skills", "profile_summary"), 0.60, 0.40),
            "projects": (("project_discovery",), "broad", ("project", "work_experience", "profile_summary"), 0.65, 0.35),
            "specific_project": (("project_detail",), "targeted", ("project", "work_experience", "profile_summary"), 0.55, 0.45),
            "project_experience": (("project_experience",), payload.get("breadth", "broad"), ("work_experience", "project", "skills", "profile_summary"), 0.55, 0.45),
            "profile": (("profile_lookup",), "broad", ("profile_summary", "work_experience", "project", "skills", "education"), 0.55, 0.45),
            "other": (("profile_lookup",), "broad", ("profile_summary", "work_experience", "project", "skills", "education"), 0.55, 0.45),
        }
        intents, default_scope, evidence, semantic_weight, bm25_weight = policies.get(
            intent, policies["other"]
        )
        breadth = payload.get("breadth", default_scope)
        scope = breadth if breadth in {"broad", "targeted"} else default_scope

        return QueryAnalysis(
            intents=intents,
            entities=tuple(str(item) for item in payload.get("topic_constraints", ()) if item),
            scope=scope,
            preferred_evidence=_unique(evidence),
            semantic_weight=semantic_weight,
            bm25_weight=bm25_weight,
        )

    def analyze(self, query: str) -> QueryAnalysis:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        text = re.sub(r"\s+", " ", query.strip().lower())

        # These are generic retrieval tasks, not lists of career domains.
        if _contains_any(
            text,
            ("education", "educational background", "academic background",
             "degree", "university", "cgpa", "gpa"),
        ):
            intent = "education_lookup"
            scope = "targeted"
            evidence = ("education",)
            weights = (0.35, 0.65)

        elif _contains_any(
            text,
            ("skills", "technologies", "tools", "frameworks",
             "programming languages", "tech stack", "technology stack"),
        ):
            intent = "skills_lookup"
            scope = "broad"
            evidence = ("skills", "work_experience", "project", "profile_summary")
            weights = (0.45, 0.55)

        elif _contains_any(
            text,
            ("impact", "results", "outcomes", "achievements",
             "measurable", "metrics"),
        ):
            intent = "impact_lookup"
            scope = "targeted"
            evidence = ("quantified_evidence",)
            weights = (0.55, 0.45)

        elif _contains_any(
            text,
            ("work experience", "employment", "responsibilities",
             "career history", "experience", "role", "roles"),
        ):
            intent = "experience_lookup"
            scope = "broad"
            evidence = ("work_experience", "project", "skills", "profile_summary")
            weights = (0.60, 0.40)

        elif (
            _contains_any(text, ("projects", "project portfolio"))
            or re.search(
                r"\b(what|which)\b.*\b(build|built|develop(?:ed)?|creat(?:e|ed)|implement(?:ed)?)\b",
                text,
            ) is not None
        ):
            intent = "project_discovery"
            scope = "broad"
            evidence = ("project", "work_experience", "profile_summary")
            weights = (0.65, 0.35)

        elif _contains_any(
            text,
            ("project", "tell me about", "details of", "more about"),
        ):
            intent = "project_detail"
            scope = "targeted"
            evidence = ("project", "work_experience", "profile_summary")
            weights = (0.55, 0.45)

        else:
            intent = "profile_lookup"
            scope = "broad"
            evidence = (
                "profile_summary", "work_experience", "project",
                "skills", "education",
            )
            weights = (0.55, 0.45)

        return QueryAnalysis(
            intents=(intent,),
            entities=(),
            scope=scope,
            preferred_evidence=_unique(evidence),
            semantic_weight=weights[0],
            bm25_weight=weights[1],
        )


def derive_runtime_metadata(document: dict[str, Any]) -> dict[str, Any]:
    """Derive generic evidence metadata from source/section/title structure.

    No project names, technical domains, or technology inventories are encoded
    here. New projects can be added without changing this function, provided
    their source document retains its structural metadata.
    """

    title = str(document.get("title") or "").strip()
    section = str(document.get("section") or "").strip().lower()
    source = str(document.get("source") or "").strip().lower()
    content = str(document.get("text") or "")

    tags: set[str] = set()

    # Preserve the source's own structural labels as evidence tags.
    if section:
        tags.add(section)

    if source == "profile_summary":
        tags.add("profile_summary")

    if section == "work_experience":
        tags.add("work_experience")

    if section == "projects_and_leadership":
        tags.add("project")

    if section in {"skills", "education"}:
        tags.add(section)

    # A generic title-level cue distinguishes named project descriptions
    # embedded inside a work-experience section from role-level descriptions.
    if _contains_phrase(title, "project"):
        tags.add("project")

    # Detect quantified evidence without assuming what domain a number belongs to.
    quantified_pattern = (
        r"\b\d+(?:\s*[-–]\s*\d+)?\+?\s*"
        r"(?:%|[a-zA-Z][a-zA-Z-]*)(?=\W|$)"
    )
    if re.search(quantified_pattern, content.lower()):
        tags.add("quantified_evidence")

    if source == "profile_summary":
        record_type = "profile_summary"
    elif section == "work_experience":
        record_type = "work_experience"
    elif section == "projects_and_leadership":
        record_type = "project"
    elif section in {"skills", "education"}:
        record_type = section
    else:
        record_type = section or "document"

    evidence_type = "project_detail" if "project" in tags else record_type

    return {
        "tags": sorted(tags),
        "record_type": record_type,
        "evidence_type": evidence_type,
        "source": source or None,
        "section": section or None,
    }


def weighted_rrf_score(
    semantic_rank: int | None,
    bm25_rank: int | None,
    semantic_weight: float,
    bm25_weight: float,
    rrf_k: int = 60,
) -> float:
    """Calculate query-weighted reciprocal rank fusion."""

    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1.")
    if not 0 <= semantic_weight <= 1 or not 0 <= bm25_weight <= 1:
        raise ValueError("Retrieval weights must be between 0 and 1.")
    if abs((semantic_weight + bm25_weight) - 1.0) > 1e-9:
        raise ValueError("Semantic and BM25 weights must sum to 1.")

    score = 0.0
    if semantic_rank is not None:
        score += semantic_weight / (rrf_k + semantic_rank)
    if bm25_rank is not None:
        score += bm25_weight / (rrf_k + bm25_rank)
    return score


def metadata_relevance_score(
    document: dict[str, Any],
    analysis: QueryAnalysis,
) -> tuple[float, list[str], list[str]]:
    """Score structural evidence alignment, not topical/domain alignment.

    A document receives alignment credit when its structural evidence type is
    appropriate for the retrieval task. Semantic and lexical rankings remain
    responsible for deciding whether its actual content matches the topic.
    """

    derived = document.get("derived_metadata") or derive_runtime_metadata(document)
    tags = set(derived.get("tags", []))

    matched_evidence = [
        evidence for evidence in analysis.preferred_evidence
        if evidence in tags
    ]

    # Any structurally appropriate evidence type is a match. Avoid dividing by
    # the number of alternatives, which would penalize broad queries unfairly.
    score = 1.0 if matched_evidence else 0.0

    # Retained for compatibility with the existing retriever's diagnostic API.
    matched_entities: list[str] = []
    return score, matched_evidence, matched_entities
