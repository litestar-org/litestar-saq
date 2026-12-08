from datetime import UTC
from typing import Any

from litestar import Litestar, get
from litestar.di import NamedDependency
from litestar.serialization import decode_json, encode_json
from saq.types import Context, QueueInfo

from litestar_saq import (
    QueueConfig,
    SAQConfig,
    SAQPlugin,
    TaskQueues,
    shutdown_logger,
    timing_after_process,
    timing_before_process,
)


def custom_dumps(value: Any) -> str:
    """Serialize SAQ payloads to UTF-8 JSON strings."""
    return encode_json(value).decode("utf-8")


async def attach_service_name(ctx: Context) -> None:
    """Populate shared resources into the worker context on startup."""
    ctx["service"] = "billing"


async def charge_invoice(_ctx: Context, *, invoice_id: str) -> dict[str, str]:
    """Process a billing invoice."""
    return {"invoice_id": invoice_id, "status": "paid"}


@get("/billing/queue")
async def billing_queue_info(queues: NamedDependency[TaskQueues]) -> QueueInfo:
    """Read queue status using a customized dependency key."""
    return await queues.get("billing").info()


saq = SAQPlugin(
    config=SAQConfig(
        queues_dependency_key="queues",
        worker_processes=2,
        json_serializer=custom_dumps,
        json_deserializer=decode_json,
        queue_configs=[
            QueueConfig(
                name="billing",
                dsn="redis://localhost:6379/0",
                concurrency=16,
                cron_tz=UTC,
                tasks=[("billing.charge", charge_invoice)],
                startup=["litestar_saq.hooks.startup_logger", attach_service_name],
                shutdown=shutdown_logger,
                before_process=[timing_before_process],
                after_process=[timing_after_process],
                timers={"schedule": 1, "worker_info": 5, "sweep": 60, "abort": 1},
                dequeue_timeout=1.0,
                shutdown_grace_period_s=30,
                cancellation_hard_deadline_s=5.0,
                metadata={"service": "billing", "region": "us-central1"},
            )
        ],
    )
)

app = Litestar(route_handlers=[billing_queue_info], plugins=[saq])
