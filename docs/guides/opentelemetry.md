# OpenTelemetry

`litestar-saq` provides optional OpenTelemetry tracing following OpenTelemetry semantic conventions for messaging systems (`messaging.system = "saq"`).

## Installation

=== "uv"

    ```bash
    uv add "litestar-saq[otel]"
    ```

=== "pip"

    ```bash
    pip install "litestar-saq[otel]"
    ```

=== "pdm"

    ```bash
    pdm add "litestar-saq[otel]"
    ```

=== "poetry"

    ```bash
    poetry add "litestar-saq[otel]"
    ```

If you rely on auto-detection from Litestar's `OpenTelemetryPlugin`, also install `litestar[opentelemetry]`.

## Configuration Modes

Control tracing via `SAQConfig.enable_otel`:

| Value | Behavior |
| --- | --- |
| `None` (default) | Auto-detects whether `opentelemetry` is installed and `OpenTelemetryPlugin` is present in `AppConfig.plugins`. |
| `True` | Forces tracing on. Raises `ImproperlyConfiguredException` if `opentelemetry` is not installed. |
| `False` | Disables tracing unconditionally. |

Set `otel_tracer_name` (default `"litestar_saq"`) to customize the tracer name passed to `opentelemetry.trace.get_tracer`.

## Propagating Traces Across Processes

`Worker` creates `CONSUMER` spans automatically when tracing is enabled. To create `PRODUCER` spans and propagate W3C trace headers (`traceparent` / `tracestate`) across process boundaries, wrap the queue with `InstrumentedQueue`:

```python title="docs/examples/opentelemetry_app.py"
--8<-- "docs/examples/opentelemetry_app.py"
```

`InstrumentedQueue.enqueue()` and `InstrumentedQueue.apply()` inject the W3C carrier into a shallow copy of `meta["_otel_context"]` (or directly into `job.meta` when enqueueing a `Job` object) **before** delegating to the broker, so the serialized payload carries the parent trace context into the worker process.

## Recorded Span Attributes

### Producer Spans

- Span name: `<queue_name> publish` (`enqueue`) or `<queue_name> apply` (`apply`)
- Span kind: `PRODUCER`
- `messaging.system`: `"saq"`
- `messaging.operation.name`: `"publish"`
- `messaging.destination.name`: queue name
- `saq.job.function`: task function name
- `messaging.message.id`: job ID (set on `enqueue` when a job is created)

### Consumer Spans

- Span name: `<queue_name> process`
- Span kind: `CONSUMER`
- Parent context: extracted from `job.meta["_otel_context"]`
- `messaging.system`: `"saq"`
- `messaging.operation.name`: `"process"`
- `messaging.destination.name`: queue name
- `messaging.message.id`: job ID
- `saq.job.function`: task function name
- `saq.job.attempts`: attempt count
- `saq.job.status`: final job status (set on completion)

If a job raises an exception, the span records the exception and sets `StatusCode.ERROR`.

## Manual Context Helpers

For custom wrappers or hooks, `litestar_saq.instrumentation` exports:

- `get_tracer(name="litestar_saq", version=None)` — returns a cached tracer keyed by `(name, version)`, or a no-op stub when OpenTelemetry is not installed.
- `inject_trace_context(job)` — writes the active W3C carrier into `job.meta["_otel_context"]`.
- `extract_trace_context(job)` — extracts the OpenTelemetry context from `job.meta["_otel_context"]`.
- `create_process_span(ctx, tracer, queue_name)` and `end_process_span(ctx, span, error=None)` — low-level span lifecycle helpers used by `Worker`.
