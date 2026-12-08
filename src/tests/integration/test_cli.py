"""Redis-backed CLI integration tests for ``litestar workers``."""

from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner
from litestar.cli._utils import LitestarGroup
from redis.asyncio import Redis

from tests.conftest import CreateAppFileFixture

if TYPE_CHECKING:
    from pytest_databases.docker.redis import RedisService

pytestmark = [pytest.mark.anyio, pytest.mark.integration]


def get_app_config_content(redis_port: int) -> str:
    return f"""
from litestar import Controller, Litestar, get
from litestar.di import NamedDependency
from saq.types import QueueInfo

from examples import tasks
from litestar_saq import CronJob, QueueConfig, SAQConfig, SAQPlugin, TaskQueues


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
                dsn="redis://localhost:{redis_port}/0",
                name="samples",
                tasks=[tasks.background_worker_task, tasks.system_task, tasks.system_upkeep],
                scheduled_tasks=[CronJob(function=tasks.system_upkeep, cron="* * * * *", timeout=600, ttl=2000)],
            ),
        ],
    ),
)
app = Litestar(plugins=[saq], route_handlers=[SampleController])
"""


async def test_basic_command(
    runner: CliRunner,
    create_app_file: CreateAppFileFixture,
    root_command: LitestarGroup,
    redis_service: "RedisService",
    redis: Redis,
) -> None:
    app_file = create_app_file("command_test_app.py", content=get_app_config_content(redis_service.port))
    result = runner.invoke(root_command, ["--app", f"{app_file.stem}:app", "workers", "status"])

    assert result.exit_code == 0
    assert "Checking SAQ worker status" in result.output
