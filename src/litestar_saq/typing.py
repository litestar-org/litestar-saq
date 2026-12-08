# ruff: noqa: A005
"""Public optional-dependency flags and OpenTelemetry type exports.

Import optional-dependency symbols from this module rather than
``litestar_saq._typing``.
"""

from litestar_saq._typing import (
    OPENTELEMETRY_INSTALLED,
    STRUCTLOG_INSTALLED,
    Context,
    Span,
    SpanKind,
    Status,
    StatusCode,
    Tracer,
    propagate,
    trace,
)

__all__ = (
    "OPENTELEMETRY_INSTALLED",
    "STRUCTLOG_INSTALLED",
    "Context",
    "Span",
    "SpanKind",
    "Status",
    "StatusCode",
    "Tracer",
    "propagate",
    "trace",
)
