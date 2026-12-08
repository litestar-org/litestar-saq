# Tasks and Scheduling

## Registering Tasks

`QueueConfig.tasks` accepts three forms in any combination:

1. **Async callable**: registered under `func.__name__`.
2. **Dotted import string**: imported lazily during `QueueConfig` initialization via Litestar's `import_string`.
3. **Alias tuple** `(name, callable_or_path)`: registers the function under an explicit job name while preserving the alias when creating the worker.

```python
from saq.types import Context

from litestar_saq import QueueConfig


async def send_email(_ctx: Context, *, to: str) -> None:
    """Send an email."""


queue_config = QueueConfig(
    name="default",
    dsn="redis://localhost:6379/0",
    tasks=[
        send_email,
        "myapp.tasks.generate_pdf",
        ("billing.charge", "myapp.billing.charge_card"),
    ],
)
```

Every task receives SAQ's `Context` dictionary as its first argument. Inside a running job, `ctx["job"]` holds the active `Job`, and `ctx["heartbeat_manager"]` holds the worker's `HeartbeatManager` when enabled.

## Scheduled Cron Jobs

Use `litestar_saq.CronJob` inside `QueueConfig.scheduled_tasks`. Unlike raw SAQ cron jobs, `litestar_saq.CronJob` accepts a dotted import string for `function` and defaults `meta` to an empty dictionary.

```python
from zoneinfo import ZoneInfo

from litestar_saq import CronJob, QueueConfig

queue_config = QueueConfig(
    name="maintenance",
    dsn="redis://localhost:6379/0",
    cron_tz=ZoneInfo("America/Chicago"),
    scheduled_tasks=[
        CronJob(
            function="myapp.tasks.daily_digest",
            cron="0 8 * * *",
            timeout=600,
            ttl=3600,
            meta={"source": "scheduler"},
        ),
    ],
)
```

`cron_tz` defaults to `datetime.UTC`.

## Enqueueing and Inspecting Jobs

Inject `TaskQueues` into any Litestar handler with `NamedDependency[TaskQueues]` and call `.get(queue_name)`:

```python
from litestar import post
from litestar.di import NamedDependency

from litestar_saq import TaskQueues


@post("/reports")
async def trigger_report(task_queues: NamedDependency[TaskQueues]) -> dict[str, str | None]:
    queue = task_queues.get("default")
    job = await queue.enqueue("myapp.tasks.generate_pdf", key="daily-report", timeout=120)
    return {"job_id": job.id if job else None}
```

Use `await queue.apply("task_name", ...)` when you want to enqueue a job and await its return value.

### Accessing Another Queue Outside the Worker Process

When a worker process is scoped to a subset of queues with `--queues`, you can still inspect or enqueue into another queue using SAQ's `Queue.from_url`:

```python
import os
from saq import Queue

queue = Queue.from_url(os.environ["REDIS_URL"], name="other-queue")
info = await queue.info(jobs=True)
await queue.enqueue("task_name", arg="value")
```

## Burst Mode

For one-shot batch runs or serverless containers, enable `burst=True` so the worker drains queued jobs and exits automatically:

```python
QueueConfig(
    name="batch",
    dsn="redis://localhost:6379/0",
    tasks=["myapp.tasks.import_row"],
    burst=True,
    max_burst_jobs=100,
)
```
