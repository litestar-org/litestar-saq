"""Basic Redis example for ``litestar-saq``."""

from litestar import Controller, Litestar, get
from litestar.di import NamedDependency
from saq.types import QueueInfo

from examples import tasks
from litestar_saq import CronJob, QueueConfig, SAQConfig, SAQPlugin, TaskQueues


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
                dsn="redis://localhost:6379/0",
                name="samples",
                tasks=[tasks.background_worker_task, tasks.system_task, tasks.system_upkeep],
                scheduled_tasks=[CronJob(function=tasks.system_upkeep, cron="* * * * *", timeout=600, ttl=2000)],
            )
        ],
    )
)
app = Litestar(plugins=[saq], route_handlers=[SampleController])
