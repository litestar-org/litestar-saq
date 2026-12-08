import asyncio

from litestar import Litestar
from saq.types import Context

from litestar_saq import QueueConfig, SAQConfig, SAQPlugin, monitored_job


@monitored_job()
async def reindex_catalog(_ctx: Context, *, batch_size: int = 500) -> dict[str, int]:
    """Run a long task using the job's configured heartbeat interval."""
    await asyncio.sleep(0)
    return {"batch_size": batch_size}


@monitored_job(interval=15.0)
async def export_report(_ctx: Context, *, report_id: str) -> dict[str, str]:
    """Signal the worker's HeartbeatManager every 15 seconds."""
    await asyncio.sleep(0)
    return {"report_id": report_id, "status": "exported"}


saq = SAQPlugin(
    config=SAQConfig(
        queue_configs=[
            QueueConfig(
                name="reports",
                dsn="redis://localhost:6379/0",
                tasks=[reindex_catalog, export_report],
                enable_heartbeat_manager=True,
                heartbeat_flush_interval=30.0,
            )
        ]
    )
)

app = Litestar(plugins=[saq])
