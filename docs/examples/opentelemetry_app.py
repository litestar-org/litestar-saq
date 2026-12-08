from litestar import Litestar, post
from litestar.di import NamedDependency
from litestar.params import FromPath
from saq.types import Context

from litestar_saq import QueueConfig, SAQConfig, SAQPlugin, TaskQueues
from litestar_saq.instrumentation import InstrumentedQueue, get_tracer


async def process_order(_ctx: Context, *, order_id: str) -> dict[str, str]:
    """Handle an order job inside an automatically created CONSUMER span."""
    return {"order_id": order_id, "status": "processed"}


@post("/orders/{order_id:str}")
async def submit_order(order_id: FromPath[str], task_queues: NamedDependency[TaskQueues]) -> dict[str, str | None]:
    """Enqueue an order job while injecting W3C trace context before enqueue."""
    tracer = get_tracer("orders.saq")
    queue = InstrumentedQueue(task_queues.get("orders"), tracer)
    job = await queue.enqueue("process_order", order_id=order_id)
    return {"job_id": job.id if job else None}


saq = SAQPlugin(
    config=SAQConfig(
        enable_otel=None,
        otel_tracer_name="orders.saq",
        queue_configs=[QueueConfig(name="orders", dsn="redis://localhost:6379/0", tasks=[process_order])],
    )
)

app = Litestar(route_handlers=[submit_order], plugins=[saq])
