<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-inline-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-inline-light.svg">
    <img alt="Litestar SAQ" src="docs/assets/banner-inline-light.svg" width="520">
  </picture>
  <p><strong>Async background task queues, cron schedules, and SAQ workers for <a href="https://litestar.dev/">Litestar</a>.</strong></p>
  <p>
    <a href="https://pypi.org/project/litestar-saq/">PyPI</a> ·
    <a href="https://litestar-org.github.io/litestar-saq/">Documentation</a> ·
    <a href="https://litestar-org.github.io/litestar-saq/getting-started/quickstart/">Quickstart</a> ·
    <a href="https://litestar-org.github.io/litestar-saq/guides/brokers/">Brokers</a> ·
    <a href="https://litestar-org.github.io/litestar-saq/guides/workers-and-cli/">Workers &amp; CLI</a> ·
    <a href="https://litestar-org.github.io/litestar-saq/guides/web-ui/">Web UI</a> ·
    <a href="https://discord.gg/litestar">Discord</a>
  </p>
</div>

---

Run async background jobs and recurring cron schedules in Litestar using [SAQ (Simple Async Queue)](https://github.com/tobymao/saq) over Redis, PostgreSQL, or HTTP.

Supports Python 3.11 through 3.15, Litestar 2.25+ (including Litestar 3), and SAQ 0.26.5+.

## Install

```bash
pip install "litestar-saq[redis]"
```

Optional extras:

| Extra | Adds |
| :--- | :--- |
| `redis` | Redis queue backend (`redis://`, `rediss://`, `redis+unix://`) |
| `hiredis` | Redis backend with C response parser (`redis[hiredis]`) |
| `psycopg` | PostgreSQL queue backend (`postgresql://`, `postgres://`) |
| `http` | HTTP queue backend (`http://`, `https://` via `aiohttp`) |
| `cli` | Worker CLI commands (`litestar workers`) |
| `otel` | OpenTelemetry spans and trace context propagation |

## Quickstart

Save this as `app.py`:

```python
from litestar import Litestar, post
from litestar.di import NamedDependency
from litestar.params import FromQuery
from saq.types import Context

from litestar_saq import QueueConfig, SAQConfig, SAQPlugin, TaskQueues


async def send_welcome_email(_ctx: Context, *, recipient: str) -> dict[str, str]:
    return {"recipient": recipient, "status": "sent"}


@post("/welcome")
async def welcome(recipient: FromQuery[str], task_queues: NamedDependency[TaskQueues]) -> dict[str, str | None]:
    job = await task_queues.get("default").enqueue("send_welcome_email", recipient=recipient)
    return {"job_id": job.id if job else None}


saq = SAQPlugin(
    config=SAQConfig(
        use_server_lifespan=True,
        web_enabled=True,
        queue_configs=[
            QueueConfig(dsn="redis://localhost:6379/0", tasks=[send_welcome_email]),
        ],
    ),
)

app = Litestar(route_handlers=[welcome], plugins=[saq])
```

Start the app locally. With `use_server_lifespan=True` and `web_enabled=True`, Litestar supervises the SAQ worker alongside the server and serves the monitoring UI at `/saq`:

```bash
litestar --app app:app run
```

In production, set `use_server_lifespan=False` (the default) and run worker processes independently:

```bash
litestar --app app:app workers run
```

To use PostgreSQL or HTTP instead of Redis, change the `dsn` to `postgresql://...` or `http://...`.

## What's Included

- **Redis, PostgreSQL, and HTTP brokers:** Configure queues by DSN or pass an existing Redis client, `psycopg` pool, or `HttpQueue`.
- **Flexible worker execution:** Run workers in-process, supervise child processes during development, or scale standalone processes with `litestar workers run`.
- **Cron schedules and lifecycle hooks:** Schedule recurring `CronJob` tasks and attach `startup`, `shutdown`, `before_process`, and `after_process` hooks.
- **Long-running job heartbeats:** Keep long jobs alive with `@monitored_job` and batched, non-blocking updates through `HeartbeatManager`.
- **Built-in web UI and JSON API:** Mount SAQ's monitoring dashboard under any path and protect it with Litestar route guards.
- **DI, `app.state`, and OpenTelemetry:** Inject `TaskQueues` via `NamedDependency` or Litestar 3 `TypeDependency`, read from `app.state`, and auto-detect Litestar's `OpenTelemetryPlugin`.

## Documentation

- [Getting Started & Quickstart](https://litestar-org.github.io/litestar-saq/getting-started/quickstart/)
- [Broker Backends](https://litestar-org.github.io/litestar-saq/guides/brokers/)
- [Tasks & Scheduling](https://litestar-org.github.io/litestar-saq/guides/tasks-and-scheduling/)
- [Workers & CLI](https://litestar-org.github.io/litestar-saq/guides/workers-and-cli/)
- [Monitored Jobs](https://litestar-org.github.io/litestar-saq/guides/monitored-jobs/)
- [Web UI & Guards](https://litestar-org.github.io/litestar-saq/guides/web-ui/)
- [Customization](https://litestar-org.github.io/litestar-saq/guides/customization/)
- [OpenTelemetry](https://litestar-org.github.io/litestar-saq/guides/opentelemetry/)
- [API Reference](https://litestar-org.github.io/litestar-saq/reference/) and [Examples](https://github.com/litestar-org/litestar-saq/tree/main/examples)

## Contributing & License

See the [Contributing guide](https://litestar-org.github.io/litestar-saq/reference/contributing/) for local setup and testing. Released under the [MIT License](https://github.com/litestar-org/litestar-saq/blob/main/LICENSE).
