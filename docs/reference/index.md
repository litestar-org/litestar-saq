# API Reference

Curated reference for the public `litestar_saq` package (`src/litestar_saq/`). Inherited SAQ base methods are omitted on subclasses; see SAQ's documentation for `saq.Worker`, `saq.Job`, and `saq.Queue` base APIs.

| Page | Primary Symbols |
| --- | --- |
| [Plugin and Top-Level Config](plugin.md) | `SAQPlugin`, `SAQConfig`, `TaskQueues`, `serializer` |
| [Queues and Broker Options](queues.md) | `QueueConfig`, `RedisQueueOptions`, `PostgresQueueOptions`, `HttpQueueOptions` |
| [Workers, Jobs, and Heartbeats](worker-and-jobs.md) | `Worker`, `Job`, `CronJob`, `HeartbeatManager`, `monitored_job`, `ImproperConfigurationError` |
| [Hooks and OpenTelemetry](hooks-and-otel.md) | `startup_logger`, `shutdown_logger`, `before_process_logger`, `after_process_logger`, `timing_before_process`, `timing_after_process`, `InstrumentedQueue`, `get_tracer`, `inject_trace_context`, `extract_trace_context`, `create_process_span`, `end_process_span` |
| [CLI and Web Controller](cli-and-web.md) | `build_cli_app`, `prepare_config_for_spawn`, `prepare_logging_config_for_spawn`, `get_max_shutdown_timeout`, `terminate_worker_processes`, `build_controller`, `get_queue_or_404`, `job_info` |
| [Contributing](contributing.md) | Development workflow, linting, tests, and release process |
| [Changelog](../changelog.md) | Release history |
