# Monitored Jobs

Long-running SAQ jobs risk being swept as stuck if their heartbeat timestamp goes stale. Decorate those tasks with `@monitored_job` to send automatic, deduplicated heartbeats through the worker's `HeartbeatManager`.

## Usage Example

```python title="docs/examples/monitored_jobs.py"
--8<-- "docs/examples/monitored_jobs.py"
```

## Signal Interval Calculation

When `interval` is passed explicitly (`@monitored_job(interval=15.0)`), it must be strictly greater than `0` (otherwise `ValueError` is raised).

When `interval` is omitted (`None`):

- If `job.heartbeat > 0`, the signal interval is `max(job.heartbeat / 2, 1.0)` seconds (`MIN_HEARTBEAT_INTERVAL = 1.0`).
- Otherwise, it defaults to `5.0` seconds (`DEFAULT_HEARTBEAT_INTERVAL = 5.0`).

If the decorated function is invoked directly without `ctx["job"]` (such as in a unit test), it runs normally without signaling. If `ctx["job"]` exists without a `HeartbeatManager`, a warning is logged and the job still runs.

## How Non-Blocking Batching Works

Instead of issuing one database or Redis round-trip per job signal, `Worker` injects a shared `HeartbeatManager` into `ctx["heartbeat_manager"]` (enabled by default in both in-process and separate-process workers):

- A lightweight daemon thread waits for `heartbeat_flush_interval` seconds (default `30.0`).
- When attached to the worker's asyncio loop, each flush is scheduled on that owning loop via `asyncio.run_coroutine_threadsafe`, keeping async connection pools loop-affine and non-blocking.
- During shutdown, `await manager.astop()` (and `await worker.astop_heartbeat_manager()`) offloads `thread.join(5.0)` via `asyncio.to_thread` so async shutdown hooks never block the event loop.
- When constructed standalone without an owning loop, `HeartbeatManager` runs an isolated event loop with an `asyncio.Event` wakeup for clean shutdown.

## Backend Batch Strategies

| Backend | Batch Behavior |
| --- | --- |
| Redis | Single transactional pipeline (`pipe.set(...)`) followed by concurrent `queue.notify(job)` calls via `asyncio.gather(..., return_exceptions=True)`. |
| PostgreSQL | Single transaction running `UPDATE <jobs_table> SET job = ..., scheduled = ... WHERE key = ... AND status = 'active'`. |
| Other / fallback | Sequential `await job.update()` calls if the batch operation raises an error or uses another queue class. |

## Configuration Options

Configure batching per queue on `QueueConfig`:

- `enable_heartbeat_manager`: `bool = True` — set to `False` to disable the manager for a queue.
- `heartbeat_flush_interval`: `float = 30.0` — seconds between batch flushes. Set lower than your jobs' SAQ `heartbeat` timeout so updates land before a sweep occurs.
