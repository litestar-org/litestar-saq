# Brokers

`QueueConfig` detects the SAQ queue backend automatically from either `dsn` or `broker_instance`. Specify exactly one of the two; passing both or neither raises `ImproperlyConfiguredException`.

## Supported DSN Schemes

| Backend | Extra | Accepted DSN Prefixes | Options TypedDict |
| --- | --- | --- | --- |
| Redis | `redis` (optional `hiredis`) | `redis://`, `rediss://`, `redis+unix://` | [`RedisQueueOptions`](../reference/queues.md) |
| PostgreSQL | `psycopg` | `postgresql://`, `postgres://` | [`PostgresQueueOptions`](../reference/queues.md) |
| HTTP | `http` | `http://`, `https://` | [`HttpQueueOptions`](../reference/queues.md) |

## Queue Options vs Client Options

`QueueConfig` separates options into two mappings:

- **`broker_options`**: Passed to the SAQ `Queue` constructor (`RedisQueue`, `PostgresQueue`, or `HttpQueue`). Never mutated in place.
- **`broker_instance_options`**: Passed to the underlying client or connection pool constructor (`redis.asyncio.from_url` or `psycopg_pool.AsyncConnectionPool`). For HTTP queues, both mappings are merged when creating `HttpQueue` (`broker_options` takes precedence).

## Configuration Examples

```python title="docs/examples/brokers.py"
--8<-- "docs/examples/brokers.py"
```

## PostgreSQL Notes

When connecting to PostgreSQL via `dsn`:

- **Both `postgresql://` and `postgres://`** are accepted. Un-normalized dialect prefixes such as `postgresql+psycopg://` are rejected and should be stripped to `postgresql://`.
- **Autocommit** is enabled automatically (`pool.kwargs.setdefault("autocommit", True)`) on `AsyncConnectionPool` instances as required by SAQ.
- **Pool lifecycle** defaults to `manage_pool_lifecycle=True` only when `dsn` is provided, so SAQ opens and closes the pool with the queue. When you supply a shared `broker_instance`, `manage_pool_lifecycle` is left untouched unless set explicitly in `broker_options`.
- **Custom table names** use SAQ's current keys: `jobs_table`, `stats_table`, and `versions_table`.
- **Notifications vs polling**: set `poll_interval=0.0` to use PostgreSQL `LISTEN/NOTIFY`, or a positive float in seconds to poll.

## HTTP Queue Notes

`QueueConfig.build_queue()` returns the `HttpQueue` directly without double-wrapping it. Pass `HttpQueueOptions` keys (`session_callback`, `max_retries`, `retry_delay`, `retry_backoff`, `retry_jitter`, `swept_error_message`) through `broker_options`.

## Using a Pre-Built Broker Instance

You can share an existing `redis.asyncio.Redis`, `psycopg_pool.AsyncConnectionPool`, or `saq.queue.http.HttpQueue`:

```python
from redis.asyncio import from_url

from litestar_saq import QueueConfig

redis_client = from_url("redis://localhost:6379/0", max_connections=20)
queue_config = QueueConfig(name="shared", broker_instance=redis_client)
```

!!! warning "Multiprocessing spawn and forkserver"
    On platforms where Python uses `spawn` or `forkserver` (including macOS, Windows, and Linux on Python 3.14+), child worker processes cannot pickle live client connections. Provide `dsn` instead of `broker_instance`, or set `separate_process=False` to run in-process.
