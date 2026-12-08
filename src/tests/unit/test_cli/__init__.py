"""Shared sample application templates for CLI tests."""

APP_DEFAULT_CONFIG_FILE_CONTENT = """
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


async def background_worker_task(_: Context) -> None:
    logger.info("Performing background worker task.")
    await asyncio.sleep(1)


async def system_task(_: Context) -> None:
    logger.info("Performing simple system task.")
    await asyncio.sleep(2)


class SampleController(Controller):
    @get(path="/samples")
    async def samples_queue_info(self, task_queues: NamedDependency[TaskQueues]) -> QueueInfo:
        queue = task_queues.get("samples")
        return await queue.info()


saq = SAQPlugin(
    config=SAQConfig(
        web_enabled=True,
        use_server_lifespan=True,
        queue_configs=[
            QueueConfig(
                dsn="redis://localhost:6379/0",
                name="samples",
                tasks=[tasks.background_worker_task, tasks.system_task, tasks.system_upkeep],
                scheduled_tasks=[CronJob(function=tasks.system_upkeep, cron="* * * * *", timeout=600, ttl=2000)],
            ),
        ],
    ),
)
app = Litestar(plugins=[saq], route_handlers=[SampleController])
"""
