"""Logging and observability utilities."""

from app.instrumentation.tracing import configure_tracing

def initialize_observability() -> None:
    """Initialize application observability."""
    configure_tracing()
