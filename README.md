# Litestar SAQ

Litestar integration for [SAQ (Simple Async Queue)](https://github.com/tobymao/saq). Requires Python 3.11+, Litestar 2.25+, and SAQ 0.26.5+.

## Installation

```shell
pip install litestar-saq
```

Optional extras:

```shell
pip install "litestar-saq[redis]"    # Redis backend
pip install "litestar-saq[hiredis]"  # Fast Redis parser
pip install "litestar-saq[psycopg]"  # PostgreSQL backend (psycopg 3)
pip install "litestar-saq[http]"     # HTTP queue backend (aiohttp)
pip install "litestar-saq[otel]"     # OpenTelemetry instrumentation
```

## Usage

Here is a basic application that demonstrates how to use the plugin.

```python
from litestar import Controller, Litestar, get
from litestar.di import NamedDependency
from saq.types import QueueInfo

from litestar_saq import QueueConfig, SAQConfig, SAQPlugin, TaskQueues


class SampleController(Controller):
    @get("/samples")
    async def queue_info(self, task_queues: NamedDependency[TaskQueues]) -> QueueInfo:
        queue = task_queues.get("samples")
        return await queue.info()


saq = SAQPlugin(
    config=SAQConfig(
        use_server_lifespan=True,
        queue_configs=[
            QueueConfig(name="samples", dsn="redis://localhost:6379/0"),
        ],
    ),
)
app = Litestar(plugins=[saq], route_handlers=[SampleController])
```

Supported DSN schemes include `redis://` (`rediss://`, `redis+unix://`), `postgresql://`, `postgres://`, and `http://` (`https://`).

Start background workers with the Litestar CLI:

```shell
litestar --app-dir=examples/ --app basic:app workers run
```

Run workers for specific queues only:

```shell
litestar --app-dir=examples/ --app basic:app workers run --queues samples
```

When running workers scoped to a subset of queues, you can still inspect or enqueue to another queue directly using `Queue.from_url`:

```python
import os
from saq import Queue

redis_url = os.environ["REDIS_URL"]
queue = Queue.from_url(redis_url, name="queue-in-other-process")
info = await queue.info(jobs=True)
await queue.enqueue("task_name", arg1="value1")
```

## Monitored Jobs

For long-running tasks, use the `monitored_job` decorator to send batched heartbeats through the worker's `HeartbeatManager` and prevent SAQ from marking active jobs as stuck:

```python
from litestar_saq import monitored_job


@monitored_job()
async def long_running_task(ctx):
    await process_large_dataset()
    return {"status": "complete"}


@monitored_job(interval=30.0)
async def train_model(ctx, model_id: str):
    model = await load_model(model_id)
    for epoch in range(100):
        await train_epoch(model)
    return {"model_id": model_id}
```

Customize batch flushing per queue via `QueueConfig(enable_heartbeat_manager=True, heartbeat_flush_interval=30.0)`.

## OpenTelemetry Integration

`litestar-saq` supports optional OpenTelemetry instrumentation for distributed tracing.

```python
from litestar_saq import QueueConfig, SAQConfig

config = SAQConfig(
    queue_configs=[QueueConfig(dsn="redis://localhost:6379/0")],
    enable_otel=None,
)
```

- `enable_otel=None` (default): auto-detects `opentelemetry` and Litestar's `OpenTelemetryPlugin` on the app.
- `enable_otel=True`: forces instrumentation on (raises `ImproperlyConfiguredException` when `opentelemetry` is missing).
- `enable_otel=False`: forces instrumentation off.

When enabled, the plugin creates `CONSUMER` spans for job processing and `PRODUCER` spans via `InstrumentedQueue` with W3C trace context propagated in job metadata before enqueueing, following OpenTelemetry messaging semantic conventions (`messaging.system = "saq"`).
