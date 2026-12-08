"""Integration test fixtures registering ``pytest-databases`` Redis containers."""

from collections.abc import AsyncGenerator
from contextlib import suppress
from typing import TYPE_CHECKING

import pytest
from redis.asyncio import Redis

if TYPE_CHECKING:
    from pytest_databases.docker.redis import RedisService

pytestmark = [pytest.mark.anyio, pytest.mark.integration]


def pytest_configure(config: pytest.Config) -> None:
    """Register Redis container fixtures strictly for integration tests."""
    with suppress(ImportError):
        from pytest_databases import register_plugins

        register_plugins(config, "redis", ignore_missing=True)


@pytest.fixture(autouse=True)
def reset_litestar_app_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITESTAR_APP", raising=False)


@pytest.fixture(name="redis")
async def fx_redis(redis_service: "RedisService") -> AsyncGenerator[Redis, None]:
    client = Redis(host=redis_service.host, port=redis_service.port)
    try:
        yield client
    finally:
        await client.aclose()
