
"""Orchestrate query understanding, career retrieval, and response generation."""

from __future__ import annotations

from typing import Any

from opentelemetry.trace import Status, StatusCode

from app.instrumentation.tracing import get_tracer
from app.query_understanding import QueryUnderstanding


tracer = get_tracer(__name__)


class WorkflowOrchestrator:
    """Coordinate the career assistant's retrieval-augmented workflow."""

    def __init__(
        self,
        agent: Any | None = None,
        retriever: Any | None = None,
        query_understanding: Any | None = None,
        top_k: int = 4,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if agent is None:
            from app.agent import CareerAgent

            agent = CareerAgent()
        if retriever is None:
            from app.hybrid_retrieval import QueryAwareHybridCareerRetriever

            retriever = QueryAwareHybridCareerRetriever()

        self.agent = agent
        self.retriever = retriever
        self.query_understanding = (
            query_understanding or QueryUnderstanding()
        )
        self.top_k = top_k

    @staticmethod
    def _record_span_error(span: Any, exc: Exception) -> None:
        """Mark a span as failed without exporting exception contents."""
        span.set_attribute(
            "error.type",
            type(exc).__name__,
        )
        span.set_status(Status(StatusCode.ERROR))

    @staticmethod
    def _format_context(
        retrieved_chunks: list[dict[str, Any]],
    ) -> str:
        """Format retrieved chunks with source metadata for the LLM."""

        if not retrieved_chunks:
            return "No relevant career information was retrieved."

        formatted_chunks = []

        for rank, chunk in enumerate(retrieved_chunks, start=1):
            formatted_chunks.append(
                f"""
[Retrieved Evidence {rank}]
Chunk ID: {chunk.get('chunk_id', 'unknown')}
Source: {chunk.get('source', 'unknown')}
Section: {chunk.get('section', 'unknown')}
Title: {chunk.get('title', 'unknown')}

Content:
{chunk.get('text', '')}
""".strip()
            )

        return "\n\n".join(formatted_chunks)

    def chat(self, message: str, history: list) -> str:
        """Process a user query through understanding, retrieval, and generation."""

        with tracer.start_as_current_span(
            "career_assistant.chat"
        ) as root_span:

            try:
                # Record request metadata without storing user content.
                root_span.set_attribute(
                    "input.valid",
                    isinstance(message, str) and bool(message.strip()),
                )

                if isinstance(message, str):
                    root_span.set_attribute(
                        "input.character_count",
                        len(message),
                    )

                if isinstance(history, list):
                    root_span.set_attribute(
                        "conversation.history_count",
                        len(history),
                    )

                root_span.set_attribute(
                    "retrieval.top_k",
                    self.top_k,
                )

                if not isinstance(message, str) or not message.strip():
                    return "Please enter a question."

                # 1. Understand the user's information request.
                with tracer.start_as_current_span(
                    "query_understanding"
                ) as span:
                    try:
                        interpretation = (
                            self.query_understanding.analyze(message)
                        )

                        span.set_attribute(
                            "query.intent",
                            interpretation.user_intent,
                        )
                        span.set_attribute(
                            "query.analysis_method",
                            interpretation.method,
                        )
                        span.set_attribute(
                            "query.confidence",
                            interpretation.confidence,
                        )
                        span.set_attribute(
                            "query.answer_shape",
                            interpretation.answer_shape,
                        )
                        span.set_attribute(
                            "query.breadth",
                            interpretation.breadth,
                        )
                        span.set_attribute(
                            "query.topic_constraint_count",
                            len(interpretation.topic_constraints),
                        )

                    except Exception as exc:
                        self._record_span_error(span, exc)
                        raise

                # 2. Retrieve relevant career evidence.
                with tracer.start_as_current_span(
                    "hybrid_retrieval"
                ) as span:
                    try:
                        retrieved_chunks = self.retriever.search(
                            query=message,
                            k=self.top_k,
                            query_interpretation=interpretation.to_dict(),
                        )

                        span.set_attribute(
                            "retrieval.top_k",
                            self.top_k,
                        )
                        span.set_attribute(
                            "retrieval.result_count",
                            len(retrieved_chunks),
                        )
                        span.set_attribute(
                            "retrieval.query_interpretation_forwarded",
                            True,
                        )

                    except Exception as exc:
                        self._record_span_error(span, exc)
                        raise

                # 3. Format the retrieved evidence.
                with tracer.start_as_current_span(
                    "context_formatting"
                ) as span:
                    try:
                        retrieved_context = self._format_context(
                            retrieved_chunks
                        )

                        span.set_attribute(
                            "context.character_count",
                            len(retrieved_context),
                        )
                        span.set_attribute(
                            "context.is_empty",
                            not bool(retrieved_chunks),
                        )

                    except Exception as exc:
                        self._record_span_error(span, exc)
                        raise

                # 4. Generate the conversational response.
                with tracer.start_as_current_span(
                    "answer_generation"
                ) as span:
                    try:
                        answer = self.agent.chat(
                            message=message,
                            history=history,
                            retrieved_context=retrieved_context,
                            query_interpretation=interpretation.to_dict(),
                        )

                        if isinstance(answer, str):
                            span.set_attribute(
                                "answer.character_count",
                                len(answer),
                            )

                        return answer

                    except Exception as exc:
                        self._record_span_error(span, exc)
                        raise

            except Exception as exc:
                self._record_span_error(root_span, exc)
                raise
