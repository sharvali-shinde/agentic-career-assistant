"""OpenTelemetry tracing configuration with local Jaeger export."""

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter


SERVICE_NAME = "agentic-career-assistant"
OTLP_ENDPOINT = "http://localhost:4318/v1/traces"


def configure_tracing() -> None:
    """Initialize tracing and export spans to a local Jaeger instance."""

    resource = Resource.create(
        {
            "service.name": SERVICE_NAME,
            "service.version": "0.1.0",
            "deployment.environment.name": "development",
        }
    )

    provider = TracerProvider(resource=resource)

    exporter = OTLPSpanExporter(
        endpoint=OTLP_ENDPOINT,
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))

    trace.set_tracer_provider(provider)


def get_tracer(name: str):
    """Return a tracer for the calling application module."""
    return trace.get_tracer(name)
