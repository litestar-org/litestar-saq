from litestar_saq import HttpQueueOptions, PostgresQueueOptions, QueueConfig, RedisQueueOptions


def build_redis_config() -> QueueConfig:
    """Build a Redis-backed queue configuration."""
    options: RedisQueueOptions = {"max_concurrent_ops": 32, "swept_error_message": "job timed out"}
    return QueueConfig(
        name="redis-jobs",
        dsn="redis://localhost:6379/0",
        broker_options=options,
        broker_instance_options={"max_connections": 50},
    )


def build_postgres_config() -> QueueConfig:
    """Build a PostgreSQL-backed queue using LISTEN/NOTIFY and custom tables."""
    options: PostgresQueueOptions = {
        "jobs_table": "app_saq_jobs",
        "stats_table": "app_saq_stats",
        "versions_table": "app_saq_versions",
        "priorities": (0, 10),
    }
    return QueueConfig(
        name="postgres-jobs",
        dsn="postgresql://app:app@localhost:5432/app",
        poll_interval=0.0,
        broker_options=options,
        broker_instance_options={"min_size": 2, "max_size": 10},
    )


def build_http_config() -> QueueConfig:
    """Build an HTTP-backed queue with retry settings."""
    options: HttpQueueOptions = {"max_retries": 3, "retry_delay": 0.5, "retry_backoff": 2.0, "retry_jitter": True}
    return QueueConfig(name="http-jobs", dsn="http://localhost:8080/queue", broker_options=options)
