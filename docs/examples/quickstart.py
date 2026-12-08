from litestar import Litestar, get, post
from litestar.di import NamedDependency
from litestar.params import FromQuery
from saq.types import Context, QueueInfo

from litestar_saq import CronJob, QueueConfig, SAQConfig, SAQPlugin, TaskQueues


async def send_welcome_email(_ctx: Context, *, recipient: str) -> dict[str, str]:
    """Send a welcome email in the background."""
    return {"recipient": recipient, "status": "sent"}


async def prune_expired_sessions(_ctx: Context) -> None:
    """Clean up expired session rows on a schedule."""


@post("/welcome")
async def enqueue_welcome(recipient: FromQuery[str], task_queues: NamedDependency[TaskQueues]) -> dict[str, str | None]:
    """Enqueue the welcome email job."""
    queue = task_queues.get("emails")
    job = await queue.enqueue("send_welcome_email", recipient=recipient)
    return {"job_id": job.id if job else None}


@get("/queues/emails")
async def email_queue_info(task_queues: NamedDependency[TaskQueues]) -> QueueInfo:
    """Return queue counts and active worker information."""
    queue = task_queues.get("emails")
    return await queue.info()


saq = SAQPlugin(
    config=SAQConfig(
        use_server_lifespan=True,
        web_enabled=True,
        queue_configs=[
            QueueConfig(
                name="emails",
                dsn="redis://localhost:6379/0",
                concurrency=10,
                tasks=[send_welcome_email],
                scheduled_tasks=[CronJob(function=prune_expired_sessions, cron="0 * * * *", timeout=300)],
            )
        ],
    )
)

app = Litestar(route_handlers=[enqueue_welcome, email_queue_info], plugins=[saq])
