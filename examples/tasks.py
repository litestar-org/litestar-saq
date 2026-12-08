"""Shared sample tasks for ``litestar-saq`` examples."""

import asyncio
from logging import getLogger

from saq.types import Context

logger = getLogger(__name__)


async def system_upkeep(_: Context) -> None:
    logger.info("Performing system upkeep operations.")
    await asyncio.sleep(60)
    await asyncio.sleep(120)
    logger.info("Long running process complete.")


async def background_worker_task(_: Context) -> None:
    logger.info("Performing background worker task.")
    await asyncio.sleep(20)


async def system_task(_: Context) -> None:
    logger.info("Performing simple system task.")
    await asyncio.sleep(2)
    logger.info("System task complete.")
