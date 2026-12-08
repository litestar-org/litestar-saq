"""OpenTelemetry instrumentation utilities for ``litestar-saq``.

Follows OpenTelemetry semantic conventions for messaging systems with
``messaging.system = "saq"``.
"""

from typing import TYPE_CHECKING, Any, cast

from litestar_saq.typing import OPENTELEMETRY_INSTALLED, Span, SpanKind, Status, StatusCode, Tracer, propagate, trace

if TYPE_CHECKING:
    from saq.job import Job
    from saq.queue.base import Queue
    from saq.types import Context

__all__ = (
    "InstrumentedQueue",
    "create_process_span",
    "end_process_span",
    "extract_trace_context",
    "get_tracer",
    "inject_trace_context",
)

_OTEL_META_KEY = "_otel_context"
_tracers: dict[tuple[str, str | None], Any] = {}


def get_tracer(name: str = "litestar_saq", version: str | None = None) -> Tracer:
    """Get or create a cached tracer instance keyed by ``(name, version)``.

    Args:
        name: Instrumenting module name.
        version: Optional instrumenting library version.

    Returns:
        OpenTelemetry tracer or no-op stub when OpenTelemetry is unavailable.
    """
    key = (name, version)
    tracer = _tracers.get(key)
    if tracer is None:
        tracer = trace.get_tracer(name, version)
        _tracers[key] = tracer
    return tracer


def inject_trace_context(job: "Job") -> None:
    """Inject the current W3C trace context into ``job.meta["_otel_context"]``.

    Args:
        job: SAQ ``Job`` instance to mutate in place.
    """
    if not OPENTELEMETRY_INSTALLED:
        return

    carrier = _build_carrier()
    meta: dict[Any, Any] | None = getattr(job, "meta", None)
    if meta is None:
        meta = {}
        job.meta = meta
    meta[_OTEL_META_KEY] = carrier


def extract_trace_context(job: "Job") -> Any:
    """Extract the stored W3C trace context from ``job.meta["_otel_context"]``.

    Args:
        job: SAQ ``Job`` instance to inspect.

    Returns:
        Extracted OpenTelemetry context, or ``None`` if absent or disabled.
    """
    if not OPENTELEMETRY_INSTALLED:
        return None

    carrier = (job.meta or {}).get(_OTEL_META_KEY)
    if not carrier:
        return None

    return propagate.extract(carrier)


def create_process_span(ctx: "Context", tracer: Tracer, queue_name: str) -> Span | None:
    """Create a ``CONSUMER`` span for job processing.

    Args:
        ctx: SAQ context containing the active ``job``.
        tracer: Tracer instance used to create the span.
        queue_name: Name of the queue being processed.

    Returns:
        Started span, or ``None`` when ``ctx`` contains no job.
    """
    job: Job | None = ctx.get("job")  # pyright: ignore[reportUnknownMemberType]
    if job is None:
        return None

    parent_context = extract_trace_context(job)
    attributes: dict[str, Any] = {
        "messaging.system": "saq",
        "messaging.operation.name": "process",
        "messaging.destination.name": queue_name,
    }
    if job.id:
        attributes["messaging.message.id"] = job.id
    if job.function:
        attributes["saq.job.function"] = job.function
    if job.attempts is not None:  # pyright: ignore[reportUnnecessaryComparison]
        attributes["saq.job.attempts"] = job.attempts

    return tracer.start_span(
        name=f"{queue_name} process", context=parent_context, kind=SpanKind.CONSUMER, attributes=attributes
    )


def end_process_span(ctx: "Context", span: Span | None, error: BaseException | None = None) -> None:
    """Finalize and end a job processing span.

    Args:
        ctx: SAQ context containing the completed ``job``.
        span: Active span returned by ``create_process_span``, or ``None``.
        error: Exception raised by the job, if any.
    """
    if span is None:
        return

    try:
        job: Job | None = ctx.get("job")  # pyright: ignore[reportUnknownMemberType]
        if job and job.status is not None:  # pyright: ignore[reportUnnecessaryComparison]
            span.set_attribute("saq.job.status", str(job.status))

        if error is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
        else:
            span.set_status(Status(StatusCode.OK))
    finally:
        span.end()


class InstrumentedQueue:
    """Queue wrapper that creates ``PRODUCER`` spans and propagates trace context.

    Trace context is injected into job metadata before delegating to the
    underlying queue so the serialized broker payload carries W3C headers across
    process boundaries. Unwrapped attributes delegate via ``__getattr__``.
    """

    __slots__ = ("_queue", "_tracer")

    def __init__(self, queue: "Queue", tracer: Tracer) -> None:
        """Initialize the wrapper around ``queue``."""
        self._queue = queue
        self._tracer = tracer

    @property
    def name(self) -> str:
        """Return the underlying queue name."""
        return self._queue.name

    async def enqueue(self, job_or_func: "Job | str", *args: Any, **kwargs: Any) -> "Job | None":
        """Enqueue a job inside a ``PRODUCER`` span with pre-enqueue trace propagation.

        Args:
            job_or_func: Task name or ``Job`` instance.
            *args: Positional arguments forwarded to ``Queue.enqueue``.
            **kwargs: Keyword arguments forwarded to ``Queue.enqueue``.

        Returns:
            Enqueued ``Job``, or ``None`` when deduplicated by key.
        """
        function_name = job_or_func if isinstance(job_or_func, str) else job_or_func.function
        attributes = self._producer_attributes(function_name)

        with self._tracer.start_as_current_span(
            name=f"{self._queue.name} publish", kind=SpanKind.PRODUCER, attributes=attributes
        ) as span:
            enqueue_kwargs = _prepare_trace_kwargs(job_or_func, kwargs)
            job: Job | None = await self._queue.enqueue(job_or_func, *args, **enqueue_kwargs)
            if job is not None and job.id:
                span.set_attribute("messaging.message.id", job.id)
            return job

    async def apply(self, job_or_func: str, *args: Any, **kwargs: Any) -> Any:
        """Enqueue a job and wait for its result inside a ``PRODUCER`` span.

        Args:
            job_or_func: Task name registered on the worker.
            *args: Positional arguments forwarded to ``Queue.apply``.
            **kwargs: Keyword arguments forwarded to ``Queue.apply``.

        Returns:
            Result returned by the executed job.
        """
        attributes = self._producer_attributes(job_or_func)

        with self._tracer.start_as_current_span(
            name=f"{self._queue.name} apply", kind=SpanKind.PRODUCER, attributes=attributes
        ):
            apply_kwargs = _prepare_trace_kwargs(job_or_func, kwargs)
            return await self._queue.apply(job_or_func, *args, **apply_kwargs)

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute lookup to the wrapped queue."""
        return getattr(self._queue, name)

    def _producer_attributes(self, function_name: str) -> dict[str, Any]:
        return {
            "messaging.system": "saq",
            "messaging.operation.name": "publish",
            "messaging.destination.name": self._queue.name,
            "saq.job.function": function_name,
        }


def _build_carrier() -> dict[str, str]:
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return carrier


def _prepare_trace_kwargs(job_or_func: "Job | str", kwargs: dict[str, Any]) -> dict[str, Any]:
    if not OPENTELEMETRY_INSTALLED:
        return kwargs
    if isinstance(job_or_func, str):
        updated = dict(kwargs)
        existing_meta = updated.get("meta")
        meta: dict[str, Any] = dict(cast("dict[str, Any]", existing_meta)) if isinstance(existing_meta, dict) else {}
        meta[_OTEL_META_KEY] = _build_carrier()
        updated["meta"] = meta
        return updated
    inject_trace_context(job_or_func)
    return kwargs
