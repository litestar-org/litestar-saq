# Hooks and OpenTelemetry

```python
from litestar_saq import (
    after_process_logger,
    before_process_logger,
    shutdown_logger,
    startup_logger,
    timing_after_process,
    timing_before_process,
)
from litestar_saq.instrumentation import (
    InstrumentedQueue,
    create_process_span,
    end_process_span,
    extract_trace_context,
    get_tracer,
    inject_trace_context,
)
```

## Built-In Lifecycle Hooks

::: litestar_saq.hooks.startup_logger

::: litestar_saq.hooks.shutdown_logger

::: litestar_saq.hooks.before_process_logger

::: litestar_saq.hooks.after_process_logger

::: litestar_saq.hooks.timing_before_process

::: litestar_saq.hooks.timing_after_process

## OpenTelemetry Instrumentation

::: litestar_saq.instrumentation.InstrumentedQueue
    options:
      inherited_members: false

::: litestar_saq.instrumentation.get_tracer

::: litestar_saq.instrumentation.inject_trace_context

::: litestar_saq.instrumentation.extract_trace_context

::: litestar_saq.instrumentation.create_process_span

::: litestar_saq.instrumentation.end_process_span
