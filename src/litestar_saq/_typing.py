"""Stub implementations for optional dependencies when not installed.

This is a private module. Application code should import from
``litestar_saq.typing`` rather than ``litestar_saq._typing``.
"""

from collections.abc import Mapping
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from opentelemetry import propagate, trace
    from opentelemetry.context import Context
    from opentelemetry.trace import Span, SpanKind, Status, StatusCode, Tracer

__all__ = (
    "OPENTELEMETRY_INSTALLED",
    "STRUCTLOG_INSTALLED",
    "Context",
    "Span",
    "SpanKind",
    "SpanKindStub",
    "SpanStub",
    "Status",
    "StatusCode",
    "StatusCodeStub",
    "StatusStub",
    "Tracer",
    "TracerStub",
    "propagate",
    "trace",
)

STRUCTLOG_INSTALLED: bool = find_spec("structlog") is not None


class SpanStub:
    """Placeholder implementation for ``opentelemetry.trace.Span``."""

    __slots__ = ()

    def set_attribute(self, key: str, value: Any) -> None:
        """Set a span attribute as a no-op when OpenTelemetry is unavailable."""

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        """Set multiple span attributes as a no-op when OpenTelemetry is unavailable."""

    def add_event(self, name: str, attributes: Mapping[str, Any] | None = None, timestamp: int | None = None) -> None:
        """Add an event to the span as a no-op when OpenTelemetry is unavailable."""

    def record_exception(
        self,
        exception: BaseException,
        attributes: Mapping[str, Any] | None = None,
        timestamp: int | None = None,
        escaped: bool = False,
    ) -> None:
        """Record an exception as a no-op when OpenTelemetry is unavailable."""

    def set_status(self, status: Any, description: str | None = None) -> None:
        """Set span status as a no-op when OpenTelemetry is unavailable."""

    def end(self, end_time: int | None = None) -> None:
        """End the span as a no-op when OpenTelemetry is unavailable."""

    def get_span_context(self) -> Any:
        """Return ``None`` when OpenTelemetry is unavailable."""
        return None

    def is_recording(self) -> bool:
        """Return ``False`` when OpenTelemetry is unavailable."""
        return False

    def __enter__(self) -> Self:
        """Enter the no-op span context manager."""
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Exit the no-op span context manager."""


class TracerStub:
    """Placeholder implementation for ``opentelemetry.trace.Tracer``."""

    __slots__ = ()

    def start_span(
        self,
        name: str,
        context: Any = None,
        kind: Any = None,
        attributes: Any = None,
        links: Any = None,
        start_time: Any = None,
        record_exception: bool = True,
        set_status_on_exception: bool = True,
    ) -> SpanStub:
        """Start a new no-op span."""
        return SpanStub()

    def start_as_current_span(
        self,
        name: str,
        context: Any = None,
        kind: Any = None,
        attributes: Any = None,
        links: Any = None,
        start_time: Any = None,
        record_exception: bool = True,
        set_status_on_exception: bool = True,
        end_on_exit: bool = True,
    ) -> SpanStub:
        """Start a new no-op span as the active span."""
        return SpanStub()


class SpanKindStub:
    """Placeholder for ``opentelemetry.trace.SpanKind``."""

    __slots__ = ()

    INTERNAL = 0
    SERVER = 1
    CLIENT = 2
    PRODUCER = 3
    CONSUMER = 4


class StatusCodeStub:
    """Placeholder for ``opentelemetry.trace.StatusCode``."""

    __slots__ = ()

    UNSET = 0
    OK = 1
    ERROR = 2


class StatusStub:
    """Placeholder for ``opentelemetry.trace.Status``."""

    __slots__ = ("description", "status_code")

    def __init__(self, status_code: Any = None, description: str | None = None) -> None:
        self.status_code = status_code
        self.description = description


class _TraceModuleStub:
    """Placeholder for ``opentelemetry.trace``."""

    __slots__ = ()

    def get_tracer(
        self,
        instrumenting_module_name: str,
        instrumenting_library_version: str | None = None,
        schema_url: str | None = None,
        tracer_provider: Any = None,
    ) -> TracerStub:
        """Return a no-op tracer."""
        return TracerStub()

    def get_current_span(self, context: Any = None) -> SpanStub:
        """Return a no-op span."""
        return SpanStub()

    def set_span_in_context(self, span: Any, context: Any = None) -> Any:
        """Return the passed context unchanged."""
        return context


class _PropagateModuleStub:
    """Placeholder for ``opentelemetry.propagate``."""

    __slots__ = ()

    def inject(self, carrier: dict[str, str], context: Any = None, setter: Any = None) -> None:
        """No-op trace context injection."""

    def extract(self, carrier: dict[str, str], context: Any = None, getter: Any = None) -> Any:
        """Return ``None`` when OpenTelemetry is unavailable."""
        return None


class _ContextStub:
    """Placeholder for ``opentelemetry.context.Context``."""

    __slots__ = ()


try:
    from opentelemetry import propagate as _real_propagate
    from opentelemetry import trace as _real_trace
    from opentelemetry.context import Context as _RealContext
    from opentelemetry.trace import Span as _RealSpan
    from opentelemetry.trace import SpanKind as _RealSpanKind
    from opentelemetry.trace import Status as _RealStatus
    from opentelemetry.trace import StatusCode as _RealStatusCode
    from opentelemetry.trace import Tracer as _RealTracer

    if not TYPE_CHECKING:
        Span = _RealSpan
        SpanKind = _RealSpanKind
        Status = _RealStatus
        StatusCode = _RealStatusCode
        Tracer = _RealTracer
        Context = _RealContext
        trace = _real_trace
        propagate = _real_propagate
    OPENTELEMETRY_INSTALLED: bool = True
except ImportError:
    if not TYPE_CHECKING:
        Span = SpanStub
        SpanKind = SpanKindStub
        Status = StatusStub
        StatusCode = StatusCodeStub
        Tracer = TracerStub
        Context = _ContextStub
        trace = _TraceModuleStub()
        propagate = _PropagateModuleStub()
    OPENTELEMETRY_INSTALLED = False  # pyright: ignore[reportConstantRedefinition]
