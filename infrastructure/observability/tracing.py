from __future__ import annotations

import contextlib
from typing import Any, Generator

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
except ImportError:  # pragma: no cover
    trace = None
    TracerProvider = None
    BatchSpanProcessor = None
    OTLPSpanExporter = None


# ---------------------------------------------------------------------------
# No-op implementations
# ---------------------------------------------------------------------------

class _NoOpSpan:
    """Stand-in for an OpenTelemetry span when OTel is unavailable."""

    def set_attribute(self, key: str, value: Any) -> None:
        """No-op."""

    def record_exception(self, exception: BaseException) -> None:
        """No-op."""


class _NoOpTracer:
    """Stand-in for an OpenTelemetry tracer when OTel is unavailable."""

    @contextlib.contextmanager
    def start_as_current_span(
        self,
        name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Generator[_NoOpSpan, None, None]:
        """Yield a no-op span."""
        yield _NoOpSpan()


# ---------------------------------------------------------------------------
# Module state
# ---------------------------------------------------------------------------

_tracer: Any = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def configure_tracing(enabled: bool, endpoint: str = "") -> None:
    """Set up the OpenTelemetry tracer provider if *enabled* and installed.

    If *endpoint* is provided, an OTLP gRPC exporter is attached via a
    batch span processor.
    """
    global _tracer
    if not enabled or trace is None:
        _tracer = _NoOpTracer()
        return

    provider = TracerProvider()
    if endpoint and OTLPSpanExporter is not None:
        exporter = OTLPSpanExporter(endpoint=endpoint)
        processor = BatchSpanProcessor(exporter)
        provider.add_span_processor(processor)

    trace.set_tracer_provider(provider)
    _tracer = provider.get_tracer("n1v2")


def get_tracer(name: str) -> Any:
    """Return a tracer — real OTel if configured, otherwise a no-op.

    The returned object implements ``start_as_current_span`` as a context
    manager yielding a span with ``set_attribute`` and ``record_exception``.
    """
    if _tracer is None:
        return _NoOpTracer()
    if trace is not None and hasattr(_tracer, "start_as_current_span"):
        # Real tracer — return it directly (name is ignored because the
        # provider was already created with the "n1v2" instrumentation name).
        return _tracer
    return _tracer
