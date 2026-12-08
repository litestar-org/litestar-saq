# Quickstart

This walkthrough builds a Litestar application with a Redis-backed SAQ queue, a scheduled cron task, two route handlers, and the built-in web UI.

## Complete Application

```python title="docs/examples/quickstart.py"
--8<-- "docs/examples/quickstart.py"
```

Key pieces in the example:

1. **Task functions** accept SAQ's `Context` dictionary as their first argument and run asynchronously inside a worker.
2. **`CronJob`** registers recurring jobs using standard cron syntax (UTC by default; override per queue with `cron_tz`).
3. **`NamedDependency[TaskQueues]`** injects the queue registry into route handlers using the default `task_queues` dependency key.
4. **`use_server_lifespan=True`** starts and stops worker child processes automatically when running the Litestar development server.
5. **`web_enabled=True`** mounts the SAQ dashboard and JSON API at `/saq`.

## Running the Application

Start Redis locally (for example `docker run -p 6379:6379 redis:7-alpine`), then launch the Litestar app:

```bash
litestar --app docs.examples.quickstart:app run
```

Trigger a job and inspect the queue:

```bash
curl -X POST "http://127.0.0.1:8000/welcome?recipient=alex@example.com"
curl "http://127.0.0.1:8000/queues/emails"
```

Open `http://127.0.0.1:8000/saq` in a browser to view the monitoring UI.

## Running Standalone Workers

In production, set `use_server_lifespan=False` (the default) and run worker processes independently from your web server:

```bash
litestar --app docs.examples.quickstart:app workers run --workers 2
```

Check configured queue counts and SAQ version at any time:

```bash
litestar --app docs.examples.quickstart:app workers status
```

## Next Steps

- Configure Redis, PostgreSQL, or HTTP queues in [Brokers](../guides/brokers.md).
- Explore hooks, custom serializers, and timers in [Customization](../guides/customization.md).
- Protect the monitoring dashboard with route guards in [Web UI](../guides/web-ui.md).
