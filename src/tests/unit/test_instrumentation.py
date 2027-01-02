"""Tests for OpenTelemetry instrumentation utilities and ``InstrumentedQueue``."""

from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from saq.job import Job as SaqJob
from saq.types import Context

from litestar_saq import instrumentation
from litestar_saq.instrumentation import (
    InstrumentedQueue,
    create_process_span,
    end_process_span,
    extract_trace_context,
    get_tracer,
    inject_trace_context,
)

pytestmark = pytest.mark.anyio


def test_get_tracer_delegates_to_trace_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[tuple[str, str | None]] = []

    def fake_get_tracer(name: str, version: str | None = None) -> object:
        created.append((name, version))
        return object()

    monkeypatch.setattr(instrumentation.trace, "get_tracer", fake_get_tracer)

    t1 = get_tracer("svc_a", "1.0")
    t2 = get_tracer("svc_b", "2.0")

    assert t1 is not t2
    assert created == [("svc_a", "1.0"), ("svc_b", "2.0")]


def test_get_tracer_works_with_stub_without_opentelemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    from litestar_saq.typing import _SpanStub, _TraceModuleStub, _TracerStub

    monkeypatch.setattr(instrumentation, "trace", _TraceModuleStub())
    tracer = get_tracer("svc_stub")

    assert isinstance(tracer, _TracerStub)
    with tracer.start_as_current_span("demo") as span:
        assert isinstance(span, _SpanStub)


def test_inject_and_extract_trace_context(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_inject(carrier: dict[str, str]) -> None:
        carrier["traceparent"] = "00-abc-def-01"

    def fake_extract(carrier: dict[str, str]) -> dict[str, str]:
        return {"extracted": carrier["traceparent"]}

    monkeypatch.setattr(instrumentation, "OPENTELEMETRY_INSTALLED", True)
    monkeypatch.setattr(instrumentation.propagate, "inject", fake_inject)
    monkeypatch.setattr(instrumentation.propagate, "extract", fake_extract)

    job = SaqJob(function="work", key="j1")
    inject_trace_context(job)

    assert job.meta["_otel_context"] == {"traceparent": "00-abc-def-01"}
    assert extract_trace_context(job) == {"extracted": "00-abc-def-01"}


def test_extract_trace_context_returns_none_without_carrier() -> None:
    job = SaqJob(function="work", key="j1")
    assert extract_trace_context(job) is None


def test_create_and_end_process_span() -> None:
    span = MagicMock()
    tracer = MagicMock()
    tracer.start_span.return_value = span
    job = Mock(id="saq:job:default:1", function="my_fn", attempts=2, status="complete", meta={})
    ctx = cast("Context", {"job": job})

    created = create_process_span(ctx, tracer, "default")

    assert created is span
    attrs = tracer.start_span.call_args.kwargs["attributes"]
    assert attrs["messaging.system"] == "saq"
    assert attrs["messaging.operation.name"] == "process"
    assert attrs["messaging.destination.name"] == "default"
    assert attrs["messaging.message.id"] == "saq:job:default:1"
    assert attrs["saq.job.function"] == "my_fn"
    assert attrs["saq.job.attempts"] == 2

    end_process_span(ctx, span)
    span.set_attribute.assert_called_with("saq.job.status", "complete")
    span.end.assert_called_once()


def test_end_process_span_records_error_and_handles_none() -> None:
    end_process_span(cast("Context", {}), None)

    span = MagicMock()
    error = RuntimeError("boom")
    end_process_span(cast("Context", {}), span, error=error)
    span.record_exception.assert_called_once_with(error)
    span.end.assert_called_once()


def test_create_process_span_returns_none_without_job() -> None:
    assert create_process_span(cast("Context", {}), MagicMock(), "default") is None


async def test_instrumented_queue_enqueue_injects_context_before_broker_call(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_kwargs: dict[str, Any] = {}
    returned_job = Mock(id="saq:job:emails:42")

    async def fake_enqueue(job_or_func: Any, *args: Any, **kwargs: Any) -> Any:
        captured_kwargs.update(kwargs)
        return returned_job

    def fake_inject(carrier: dict[str, str]) -> None:
        carrier["traceparent"] = "00-111-222-01"

    monkeypatch.setattr(instrumentation, "OPENTELEMETRY_INSTALLED", True)
    monkeypatch.setattr(instrumentation.propagate, "inject", fake_inject)

    span = MagicMock()
    tracer = MagicMock()
    tracer.start_as_current_span.return_value.__enter__.return_value = span
    queue = MagicMock(name="emails")
    queue.name = "emails"
    queue.enqueue = AsyncMock(side_effect=fake_enqueue)

    caller_meta = {"tenant": "acme"}
    wrapped = InstrumentedQueue(queue, tracer)
    result = await wrapped.enqueue("send_email", recipient="a@example.com", meta=caller_meta)

    assert result is returned_job
    assert captured_kwargs["meta"]["tenant"] == "acme"
    assert captured_kwargs["meta"]["_otel_context"] == {"traceparent": "00-111-222-01"}
    assert "_otel_context" not in caller_meta
    span.set_attribute.assert_called_once_with("messaging.message.id", "saq:job:emails:42")


async def test_instrumented_queue_enqueue_handles_duplicate_none_and_job_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(instrumentation, "OPENTELEMETRY_INSTALLED", True)
    monkeypatch.setattr(
        instrumentation.propagate, "inject", lambda carrier: carrier.__setitem__("traceparent", "00-aaa-bbb-01")
    )

    span = MagicMock()
    tracer = MagicMock()
    tracer.start_as_current_span.return_value.__enter__.return_value = span
    queue = MagicMock()
    queue.name = "default"
    queue.enqueue = AsyncMock(return_value=None)

    job = SaqJob(function="dedup_task", key="k1")
    wrapped = InstrumentedQueue(queue, tracer)
    result = await wrapped.enqueue(job)

    assert result is None
    assert job.meta["_otel_context"] == {"traceparent": "00-aaa-bbb-01"}
    span.set_attribute.assert_not_called()


async def test_instrumented_queue_apply_injects_context_and_delegates_attrs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(instrumentation, "OPENTELEMETRY_INSTALLED", True)
    monkeypatch.setattr(
        instrumentation.propagate, "inject", lambda carrier: carrier.__setitem__("traceparent", "00-999-888-01")
    )

    tracer = MagicMock()
    queue = MagicMock()
    queue.name = "compute"
    queue.apply = AsyncMock(return_value=123)
    queue.custom_attr = "delegated"

    wrapped = InstrumentedQueue(queue, tracer)
    assert wrapped.name == "compute"
    assert wrapped.custom_attr == "delegated"
    assert await wrapped.apply("add", x=1) == 123
    assert queue.apply.call_args.kwargs["meta"]["_otel_context"] == {"traceparent": "00-999-888-01"}
