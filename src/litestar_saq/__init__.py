"""Litestar integration for SAQ background task queues."""

from litestar_saq.base import CronJob, Job, Worker
from litestar_saq.config import (
    HttpQueueOptions,
    PostgresQueueOptions,
    QueueConfig,
    RedisQueueOptions,
    SAQConfig,
    TaskQueues,
)
from litestar_saq.decorators import monitored_job
from litestar_saq.heartbeat import HeartbeatManager
from litestar_saq.hooks import (
    after_process_logger,
    before_process_logger,
    shutdown_logger,
    startup_logger,
    timing_after_process,
    timing_before_process,
)
from litestar_saq.plugin import SAQPlugin
from litestar_saq.typing import OPENTELEMETRY_INSTALLED

__all__ = (
    "OPENTELEMETRY_INSTALLED",
    "CronJob",
    "HeartbeatManager",
    "HttpQueueOptions",
    "Job",
    "PostgresQueueOptions",
    "QueueConfig",
    "RedisQueueOptions",
    "SAQConfig",
    "SAQPlugin",
    "TaskQueues",
    "Worker",
    "after_process_logger",
    "before_process_logger",
    "monitored_job",
    "shutdown_logger",
    "startup_logger",
    "timing_after_process",
    "timing_before_process",
)
