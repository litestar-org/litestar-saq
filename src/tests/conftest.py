"""Shared pytest fixtures for ``litestar-saq``."""

import warnings
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

import pytest
from redis.asyncio import Redis

warnings.filterwarnings("ignore", category=PendingDeprecationWarning)

if TYPE_CHECKING:
    from pytest_databases.docker.redis import RedisService

pytestmark = pytest.mark.anyio
pytest_plugins = ["pytest_databases.docker.redis"]


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(name="redis")
async def fx_redis(redis_service: "RedisService") -> AsyncGenerator[Redis, None]:
    client = Redis(host=redis_service.host, port=redis_service.port)
    try:
        yield client
    finally:
        await client.aclose()
