# Workers and CLI

`litestar-saq` supports three ways to run workers:

| Mode | Configuration | Best For |
| --- | --- | --- |
| Standalone CLI processes | `litestar workers run` (default `use_server_lifespan=False`) | Production deployments scaling web and worker pods independently |
| Server-managed child processes | `SAQConfig(use_server_lifespan=True, worker_processes=N)` | Local development or single-container deployments |
| In-process on Litestar's loop | `QueueConfig(separate_process=False)` | Lightweight background tasks sharing live in-memory resources |

## CLI Commands

Registering `SAQPlugin` adds the `workers` group to the `litestar` CLI.

### Running Workers

```bash
litestar --app myapp.main:app workers run [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--workers INTEGER` | `1` | Number of worker processes to start (`>= 1`). |
| `--queues TEXT` | all | Queue name to process. Pass multiple times to select a subset. |
| `-v`, `--verbose` | off | Enable `DEBUG` logging on `saq` and `litestar_saq` loggers (also sets `app.debug = True` on Litestar 2). |
| `-d`, `--debug` | off | Enable `DEBUG` logging on `saq` and `litestar_saq` loggers (also sets `app.debug = True` on Litestar 2). |

Examples:

```bash
litestar --app examples.basic:app workers run
litestar --app examples.basic:app workers run --workers 4
litestar --app examples.basic:app workers run --queues emails --queues billing
```

If `--queues` does not match any configured queue, the CLI raises `ImproperConfigurationError` listing the available queue names.

### Checking Worker Configuration

```bash
litestar --app examples.basic:app workers status
```

Prints a summary table with the installed SAQ version, debug state, configured `worker_processes`, and number of configured queues.

## Graceful Shutdown

Workers catch `SIGTERM` and `SIGINT`, stop accepting new jobs, wait for in-flight jobs, asynchronously stop `HeartbeatManager`, and disconnect the queue.

Configure shutdown deadlines per queue:

```python
QueueConfig(
    name="billing",
    dsn="redis://localhost:6379/0",
    shutdown_grace_period_s=30,
    cancellation_hard_deadline_s=5.0,
)
```

Parent processes compute the total termination timeout across managed workers as:

```text
max(shutdown_grace_period_s + cancellation_hard_deadline_s) + SHUTDOWN_BUFFER
```

with a minimum floor of `5.0` seconds (`DEFAULT_SHUTDOWN_TIMEOUT = 5.0`, `SHUTDOWN_BUFFER = 2.0`). Any child still alive after the timeout is terminated with `SIGKILL`.

In `server_lifespan`, `SAQPlugin` automatically restores the previous `SIGTERM` and `SIGINT` handlers in its `finally` block.

## Multiprocessing Spawn Safety

When spawning child processes under `spawn` or `forkserver` (the default on macOS, Windows, and Linux on Python 3.14+), `litestar-saq` prepares pickle-safe snapshots automatically:

- **`prepare_config_for_spawn()`** deep-copies `SAQConfig` while clearing live `broker_instance` handles so each child builds fresh clients lazily from `dsn`. Queues configured with only `broker_instance` (and no `dsn`) raise `ImproperConfigurationError`.
- **`prepare_logging_config_for_spawn()`** prepares `SAQConfig.logging_config` (standard-library `dictConfig` dicts, picklable callables, or objects exposing `configure()`) and, on Litestar 2, `LoggingConfig` / `StructLoggingConfig` objects into pickle-safe snapshots, replacing `QueueHandler` / `QueueListenerHandler` entries with `logging.StreamHandler` inside child processes.

## In-Process Workers

To run a worker directly on Litestar's asyncio event loop without spawning a separate process:

```python
QueueConfig(
    name="lightweight",
    dsn="redis://localhost:6379/0",
    separate_process=False,
    tasks=["myapp.tasks.ping"],
)
```

During shutdown, `Worker.on_app_shutdown()` awaits `self.astop_heartbeat_manager()`, awaits `self.stop()`, and cancels/awaits the background worker task.
