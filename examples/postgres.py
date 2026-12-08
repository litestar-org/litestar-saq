"""PostgreSQL example for ``litestar-saq``."""

import asyncio
from logging import getLogger

from litestar import Controller, Litestar, get
from litestar.di import NamedDependency
from saq.types import Context, QueueInfo

from examples import tasks
from litestar_saq import CronJob, QueueConfig, SAQConfig, SAQPlugin, TaskQueues

logger = getLogger(__name__)


async def system_upkeep(_: Context) -> None:
    logger.info("Performing system upkeep operations.")
    await asyncio.sleep(3)
    logger.info("Long running process complete.")


async def background_worker_task(_: Context) -> None:
    logger.info("Performing background worker task.")
    await asyncio.sleep(1)


async def system_task(_: Context) -> None:
    logger.info("Performing simple system task.")
    await asyncio.sleep(2)
    logger.info("System task complete.")


class SampleController(Controller):
    @get(path="/samples")
    async def samples_queue_info(self, task_queues: NamedDependency[TaskQueues]) -> QueueInfo:
        """Return queue information including pending jobs and workers."""
        queue = task_queues.get("samples")
        return await queue.info()


saq = SAQPlugin(
    config=SAQConfig(
        web_enabled=True,
        use_server_lifespan=True,
        queue_configs=[
            QueueConfig(
                dsn="postgresql://app:app@localhost:15432/app",
                name="samples",
                tasks=[tasks.background_worker_task, tasks.system_task, tasks.system_upkeep],
                scheduled_tasks=[CronJob(function=tasks.system_upkeep, cron="* * * * *", timeout=600, ttl=2000)],
            )
        ],
    )
)
app = Litestar(plugins=[saq], route_handlers=[SampleController])
