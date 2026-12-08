"""Example demonstrating default lifecycle hooks.

Run the server with ``litestar --app examples.hooks:app run``.
Start workers with ``litestar --app examples.hooks:app workers run``.
"""

import asyncio

from litestar import Controller, Litestar, get
from litestar.di import NamedDependency
from saq.types import Context, QueueInfo

from litestar_saq import (
    CronJob,
    QueueConfig,
    SAQConfig,
    SAQPlugin,
    TaskQueues,
    shutdown_logger,
    startup_logger,
    timing_after_process,
    timing_before_process,
)


async def example_task(_ctx: Context, *, name: str) -> dict[str, str]:
    """Return a greeting message after a short async delay."""
    await asyncio.sleep(0.5)
    return {"message": f"Hello, {name}."}


async def slow_task(_ctx: Context, *, duration: float = 2.0) -> dict[str, float]:
    """Sleep for ``duration`` seconds to demonstrate timing hooks."""
    await asyncio.sleep(duration)
    return {"slept_for": duration}


async def scheduled_task(_ctx: Context) -> dict[str, str]:
    """Run on a cron schedule."""
    return {"status": "scheduled task executed"}


class TaskController(Controller):
    """Controller exposing task queue info."""

    @get(path="/queue-info")
    async def get_queue_info(self, task_queues: NamedDependency[TaskQueues]) -> QueueInfo:
        """Return information about the default queue."""
        queue = task_queues.get("default")
        return await queue.info()


saq = SAQPlugin(
    config=SAQConfig(
        web_enabled=True,
        use_server_lifespan=True,
        queue_configs=[
            QueueConfig(
                dsn="redis://localhost:6379/0",
                name="default",
                tasks=[example_task, slow_task, scheduled_task],
                scheduled_tasks=[CronJob(function=scheduled_task, cron="*/5 * * * *", timeout=60)],
                startup=[startup_logger],
                shutdown=[shutdown_logger],
                before_process=[timing_before_process],
                after_process=[timing_after_process],
            )
        ],
    )
)

app = Litestar(plugins=[saq], route_handlers=[TaskController])
