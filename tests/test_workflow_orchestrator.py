from types import SimpleNamespace

from app.workflow_orchestrator import WorkflowOrchestrator

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode

import pytest
import app.workflow_orchestrator as workflow_module

class FakeQueryUnderstanding:
    def __init__(self, interpretation):
        self.interpretation = interpretation

    def analyze(self, query):
        return self.interpretation


class FakeRetriever:
    def __init__(self):
        self.call = None

    def search(self, **kwargs):
        self.call = kwargs
        return [{"chunk_id": "chunk-1", "text": "Relevant evidence"}]


class FakeAgent:
    def __init__(self):
        self.call = None

    def chat(self, **kwargs):
        self.call = kwargs
        return "Grounded answer"


def test_orchestrator_forwards_same_query_interpretation_to_retrieval_and_agent():
    interpretation = SimpleNamespace(
        user_intent="specific_project",
        topic_constraints=("Demand Planning Optimizer",),
        answer_shape="detail",
        breadth="targeted",
        needs_multiple_examples=False,
        prefer_concrete_projects=True,
        confidence=0.98,
        method="llm",
        to_dict=lambda: {
            "user_intent": "specific_project",
            "topic_constraints": ["Demand Planning Optimizer"],
            "answer_shape": "detail",
            "breadth": "targeted",
            "needs_multiple_examples": False,
            "prefer_concrete_projects": True,
            "confidence": 0.98,
            "method": "llm",
        },
    )
    retriever = FakeRetriever()
    agent = FakeAgent()
    orchestrator = WorkflowOrchestrator(
        agent=agent,
        retriever=retriever,
        query_understanding=FakeQueryUnderstanding(interpretation),
        top_k=3,
    )

    answer = orchestrator.chat("Tell me about Demand Planning Optimizer", [])

    assert answer == "Grounded answer"
    assert retriever.call["query"] == "Tell me about Demand Planning Optimizer"
    assert retriever.call["k"] == 3
    assert retriever.call["query_interpretation"] == interpretation.to_dict()
    assert agent.call["query_interpretation"] == interpretation.to_dict()


def test_query_understanding_failure_marks_stage_and_root_spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    monkeypatch.setattr(
        workflow_module,
        "tracer",
        provider.get_tracer("exception-test"),
    )

    class FailingQueryUnderstanding:
        def analyze(self, query):
            raise RuntimeError("simulated query analysis failure")

    orchestrator = WorkflowOrchestrator(
        agent=FakeAgent(),
        retriever=FakeRetriever(),
        query_understanding=FailingQueryUnderstanding(),
    )

    with pytest.raises(RuntimeError, match="simulated query analysis failure"):
        orchestrator.chat("Tell me about my projects", [])

    spans = {
        span.name: span
        for span in exporter.get_finished_spans()
    }

    assert "career_assistant.chat" in spans
    assert "query_understanding" in spans

    for span_name in ("career_assistant.chat", "query_understanding"):
        span = spans[span_name]
        assert span.status.status_code == StatusCode.ERROR
        assert span.attributes["error.type"] == "RuntimeError"

    provider.shutdown()
