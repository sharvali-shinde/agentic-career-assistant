
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
)

SERVICE_NAME = "agentic-career-assistant"

def configure_tracing() -> None:
    """Initialize the OpenTelemetry tracing SDK."""

    resource = Resource.create({
        "service.name": SERVICE_NAME,
        "service.version": "0.1.0",
        "deployment.environment.name": "development",
    })

    provider = TracerProvider(resource=resource)

    span_processor = BatchSpanProcessor(
        ConsoleSpanExporter()
    )

    provider.add_span_processor(span_processor)

    trace.set_tracer_provider(provider)


def get_tracer(name: str):
    """Return a tracer for the calling application module."""
    return trace.get_tracer(name)
