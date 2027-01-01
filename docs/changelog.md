# Changelog

## 0.10.0

### Added
- `SAQConfig.logging_config` for configuring stdlib `dictConfig` mappings or picklable callables in standalone and spawned SAQ worker processes on Litestar 3 ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- `SAQConfig.queues_state_key` (default `"task_queues"`) storing the active `TaskQueues` registry on `app.state`, plus optional `state` support on `SAQConfig.get_queues()` and `SAQPlugin.get_queues()` / `get_queue()` ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- `TypeDependency[TaskQueues]` registration aliasing `queues_dependency_key` on Litestar 3 (suppressed when multiple `SAQPlugin` instances are registered), using `app_config.dependency_scopes[0]` when configured ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- `MissingDependencyError` (`LitestarSaqError`, `ImportError`) naming the required `litestar-saq[...]` extra for missing CLI, Redis, PostgreSQL, HTTP, and Litestar 2 logging dependencies ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Optional `cli` extra (`click`) in `pyproject.toml` and a `test (litestar@main)` CI check ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).

### Changed
- `SAQPlugin` connects queues lazily on first DI resolution (or in-process worker startup), disconnects `dsn`-created queues at application shutdown after user `on_shutdown` hooks and event listeners finish, and builds fresh queues on the next startup. Call `SAQPlugin.get_queue()` again after an application restart instead of keeping a `Queue` reference ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Dependencies and signature namespace entries registered by your application under the same name take precedence over the defaults from `SAQPlugin`. Also added `TypeDependency` to `SAQConfig.signature_namespace` when available on Litestar 3 ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Routed SAQ static UI assets through `create_static_assets_router` with explicit `allow_symlinks_outside_directory=False` on Litestar 3, and added progressive CLI compatibility preferring `rich-click` and `rich` when installed while falling back to plain `click`, `PlainConsole`, and `FallbackTable` ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Made `ImproperConfigurationError` subclass `litestar.exceptions.ImproperlyConfiguredException` while keeping `str(exc)` unchanged. Handlers for `HTTPException` and `ValueError` now also catch it, and its `repr()` and `args` include the status code ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Removed `__slots__` from `SAQPlugin` for Litestar 3 `CLIPlugin` compatibility ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Removed module-level caching from `build_controller()` (caching on `SAQPlugin` instead) and `get_tracer()` (delegating directly to `litestar_saq.typing.trace.get_tracer`, which still returns a stub when OpenTelemetry is absent) ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Made `hiredis` extra standalone (`redis[hiredis]>=4.2,<8.0`) matching the `redis` extra cap, defaulted `HttpQueue` `json_serialize` to `litestar_saq.config.serializer`, batched PostgreSQL heartbeat updates with `AsyncCursor.executemany()`, ran fallback/HTTP heartbeat updates concurrently via `asyncio.gather()`, and mirrored PostgreSQL `min_size`/`max_size` from `broker_instance_options` into `PostgresQueue` options so pool startup does not overwrite them ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Bumped `actions/upload-pages-artifact` from `5.0.0` to `5.0.1` and `amannn/action-semantic-pull-request` from `6.1.4` to `6.1.5` in CI workflows ([#139](https://github.com/litestar-org/litestar-saq/pull/139)).

### Deprecated
- Raising `ImproperlyConfiguredException` when `SAQConfig(enable_otel=True)` is set without `opentelemetry` installed is deprecated and will change to `MissingDependencyError` in `1.0.0` ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- `QueueConfig.multiprocessing_mode` and `Worker.multiprocessing_mode` have no runtime effect and are deprecated for removal in `1.0.0` ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).

### Fixed
- Supported Litestar 3 in `litestar workers run` and `litestar workers status` by removing direct `litestar.logging` / `app.logging_config` usage on Litestar 3 (keeping Litestar 2 support, including custom subclasses, behind a lazily imported shim) and enabling `DEBUG` on `saq` and `litestar_saq` loggers when `app.debug` is read-only ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Prevented double worker termination and re-entrant console output in `SAQPlugin.server_lifespan` signal handlers, and guarded signal registration when called off the main thread ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Logged failures in `SAQController.health`, `QueueConfig._is_instance_of` (narrowed to `ImportError` and `AttributeError`), and `terminate_worker_processes` ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Rejected bare strings passed to `QueueConfig.tasks` instead of iterating them character by character ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).
- Removed private `litestar.cli._utils._format_is_enabled` usage ([#142](https://github.com/litestar-org/litestar-saq/pull/142)).

## 0.9.1

### Changed
- Migrated `SAQPlugin` from deprecated `InitPluginProtocol` to `InitPlugin` ([#129](https://github.com/litestar-org/litestar-saq/pull/129)).
- Bumped `astral-sh/setup-uv` from `10.4.1` to `10.4.2` in CI workflows ([#127](https://github.com/litestar-org/litestar-saq/pull/127)).

### Fixed
- Scoped `task_queues` to `SAQController` via a `Router` inside `SAQPlugin.on_app_init()` when `web_enabled=True` and `queues_dependency_key` is customized, preventing startup `ImproperlyConfiguredException` under Litestar `>=2.25.0` without colliding with application-level `task_queues` dependencies ([#129](https://github.com/litestar-org/litestar-saq/pull/129)).
- Replaced deprecated `asyncio.get_event_loop()` calls in `run_saq_worker()` with a dedicated `asyncio.new_event_loop()` closed in `finally:`, removing Python `3.12`–`3.13` `DeprecationWarning` messages and unclosed event loop leaks ([#129](https://github.com/litestar-org/litestar-saq/pull/129)).

## 0.9.0

### Added
- `HttpQueueOptions` TypedDict exported from `litestar_saq` for configuring SAQ HTTP queues ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- `QueueConfig.enable_heartbeat_manager` and `QueueConfig.heartbeat_flush_interval` fields ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Non-blocking `HeartbeatManager.astop()` and `Worker.astop_heartbeat_manager()` using `asyncio.to_thread` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Optional owning `loop` parameter on `HeartbeatManager` to keep async broker flushes on the queue's event loop via `asyncio.run_coroutine_threadsafe` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- `plugins=` parameter on `SAQConfig.should_enable_otel()` for automatic `OpenTelemetryPlugin` detection during `on_app_init` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- `offset` and `limit` query pagination (`FromQuery[int]`) on `SAQController.queue_detail` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- `make test-unit` and `make test-integration` targets splitting unit tests (`src/tests/unit/`) from container-backed tests (`src/tests/integration/`) ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).

### Changed
- Dropped Python 3.9 and 3.10 support; targets Python `3.11`–`3.15` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Raised minimum versions to `litestar>=2.25.0` and `saq>=0.26.5`; removed `typing_extensions` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Migrated package and tests to `src/litestar_saq/` and `src/tests/` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Migrated `SAQController` to `NamedDependency[TaskQueues]`, `FromPath`, `FromQuery`, and `saq.web.common.job_dict(job)` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Added `@dataclass(slots=True)` on `TaskQueues`, `SAQConfig`, and `QueueConfig` and `__slots__` on runtime classes ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Switched lifecycle timing hooks (`timing_before_process`, `timing_after_process`) to `time.perf_counter()` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Replaced `pre-commit` with `prek`, added `zizmor` workflow checks, and SHA-pinned GitHub Actions ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Updated canonical repository URLs to `https://github.com/litestar-org/litestar-saq` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).

### Fixed
- Avoided logging `HeartbeatManager thread crashed` during normal shutdown by waking the manager loop with an `asyncio.Event` ([#111](https://github.com/litestar-org/litestar-saq/pull/111)).
- Accepted `postgres://` DSNs alongside `postgresql://` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Fixed bare dotted-path string lifecycle hooks (`startup`, `shutdown`, `before_process`, `after_process`) so strings are no longer iterated character-by-character ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Prevented `HttpQueue` double-wrapping inside `QueueConfig.build_queue()` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Preserved `(alias, callable_or_path)` tuples during task resolution and avoided mutating caller `broker_options` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Defaulted PostgreSQL `manage_pool_lifecycle=True` only when `dsn` is provided ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Injected W3C trace context into shallow-copied `meta` before enqueueing in `InstrumentedQueue` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Started and asynchronously stopped `HeartbeatManager` inside separate-process workers and restricted PostgreSQL batch updates with `AND status = 'active'` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Awaited `self.stop()` and cancelled/awaited background tasks in `Worker.on_app_shutdown()` ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).
- Restored `SIGTERM`/`SIGINT` handlers in `SAQPlugin.server_lifespan` and raised `ImproperConfigurationError` when `workers run --queues` matches no configured queues ([#124](https://github.com/litestar-org/litestar-saq/pull/124)).

## 0.8.0

- Previous PyPI release supporting `PostgresQueueOptions` (`jobs_table`, `stats_table`, `versions_table`), `monitored_job`, `HeartbeatManager`, lifecycle hooks, and optional OpenTelemetry instrumentation.
