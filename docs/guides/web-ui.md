# Web UI and Monitoring API

`litestar-saq` can mount SAQ's bundled single-page monitoring UI and JSON API directly inside your Litestar application.

## Enabling and Protecting the UI

Set `web_enabled=True` on `SAQConfig`. Always protect the routes with `web_guards` before exposing them outside a private network:

```python title="docs/examples/web_ui_guarded.py"
--8<-- "docs/examples/web_ui_guarded.py"
```

Static assets are mounted automatically at `<web_path>/static` with `opt={"exclude_from_auth": True}` and `include_in_schema=False`.

## Configuration Options

| Field on `SAQConfig` | Default | Description |
| --- | --- | --- |
| `web_enabled` | `False` | Mount the web UI, static files router, and JSON API. |
| `web_path` | `"/saq"` | Base URL path for the dashboard and API routes. |
| `web_guards` | `None` | Optional list of Litestar `Guard` callables applied to all SAQ routes. |
| `web_include_in_schema` | `False` | Include the JSON API routes in the generated OpenAPI schema. |
| `static_files` | SAQ bundled path | Custom `pathlib.Path` pointing to replacement web UI static assets. |

## Mounted Endpoints

All routes live beneath `web_path` (default `/saq`):

| Method | Path | Operation ID | Description |
| --- | --- | --- | --- |
| `GET` | `/saq`, `/saq/` | `WorkerIndex` | Single-page web UI HTML shell (also handles `/saq/queues/{queue_id}` and `/saq/queues/{queue_id}/jobs/{job_id}`). |
| `GET` | `/saq/health` | `WorkerHealthCheck` | Returns `200 OK` (`text/plain`) when at least one queue responds to `info()`, else `500 Service Unavailable`. |
| `GET` | `/saq/api/queues` | `WorkerQueueList` | Summary info for all configured queues. |
| `GET` | `/saq/api/queues/{queue_id}` | `WorkerQueueDetail` | Queue details and paged jobs (`offset: int = 0`, `limit: int = 10` query params). |
| `GET` | `/saq/api/queues/{queue_id}/jobs/{job_id}` | `WorkerJobDetail` | Job payload serialized with SAQ's `saq.web.common.job_dict(job)` (`safe=True`). |
| `POST` | `/saq/api/queues/{queue_id}/jobs/{job_id}/retry` | `WorkerJobRetry` | Retry a job (`202 Accepted`). |
| `POST` | `/saq/api/queues/{queue_id}/jobs/{job_id}/abort` | `WorkerJobAbort` | Abort an active or pending job (`202 Accepted`). |

## Mounting the Controller Manually

If you need custom router composition, middleware, or dependencies around the monitoring endpoints, keep `web_enabled=False` and call `build_controller()` directly:

```python
from litestar import Router

from litestar_saq.controllers import build_controller

saq_router = Router(
    path="/internal",
    route_handlers=[build_controller(url_base="/saq", include_in_schema_=False)],
)
```

`build_controller()` caches generated controller classes via `functools.lru_cache`.
