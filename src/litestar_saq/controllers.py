"""Litestar controller serving the SAQ web UI and JSON monitoring API."""

import html
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

from litestar import Controller, MediaType, Response, get, post
from litestar.di import NamedDependency
from litestar.exceptions import NotFoundException
from litestar.params import FromPath, FromQuery
from litestar.status_codes import HTTP_202_ACCEPTED, HTTP_500_INTERNAL_SERVER_ERROR
from saq.types import QueueInfo
from saq.web.common import job_dict as saq_job_dict  # pyright: ignore[reportUnknownVariableType]

from litestar_saq.config import TaskQueues

if TYPE_CHECKING:
    from litestar.types.callable_types import Guard  # pyright: ignore[reportUnknownVariableType]
    from saq.queue.base import Queue

    from litestar_saq.base import Job

__all__ = ("build_controller", "get_queue_or_404", "job_info")


async def job_info(queue: "Queue", job_id: str) -> "Job":
    """Return a job from ``queue`` or raise ``NotFoundException``."""
    job = await queue.job(job_id)
    if not job:
        msg = f"Could not find job ID {job_id}"
        raise NotFoundException(msg)
    return cast("Job", job)


def get_queue_or_404(task_queues: TaskQueues, queue_id: str) -> "Queue":
    """Return a queue from ``task_queues`` or raise ``NotFoundException``."""
    queue = task_queues.queues.get(queue_id)
    if queue is None:
        msg = f"Could not find the {queue_id} queue"
        raise NotFoundException(msg)
    return queue


def build_controller(
    url_base: str = "/saq",
    controller_guards: "list[Guard] | None" = None,  # pyright: ignore[reportUnknownParameterType]
    include_in_schema_: bool = False,
) -> type[Controller]:
    """Build and cache the ``SAQController`` class for the web UI and API.

    Args:
        url_base: Base URL path where endpoints are mounted.
        controller_guards: Optional Litestar guards applied to every route.
        include_in_schema_: Include JSON API routes in the OpenAPI schema when ``True``.

    Returns:
        Configured ``SAQController`` subclass.
    """
    guards_tuple = tuple(controller_guards) if controller_guards else None  # pyright: ignore[reportUnknownArgumentType,reportUnknownVariableType]
    return _build_controller_cached(url_base, guards_tuple, include_in_schema_)  # pyright: ignore[reportUnknownArgumentType]


@lru_cache(typed=True)
def _build_controller_cached(
    url_base: str,
    controller_guards: "tuple[Guard, ...] | None",  # pyright: ignore[reportUnknownParameterType]
    include_in_schema_: bool,
) -> type[Controller]:
    guards_list = list(controller_guards) if controller_guards else None  # pyright: ignore[reportUnknownArgumentType,reportUnknownVariableType]
    normalized_root = url_base.rstrip("/") or "/saq"
    escaped_root = html.escape(normalized_root)
    html_template = f"""
    <!DOCTYPE html>
    <html>
        <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <link rel="stylesheet" type="text/css" href="{escaped_root}/static/pico.min.css.gz">
            <title>SAQ</title>
        </head>
        <body>
            <div id="app"></div>
            <script>const root_path = "{escaped_root}";</script>
            <script src="{escaped_root}/static/snabbdom.js.gz"></script>
            <script src="{escaped_root}/static/app.js"></script>
        </body>
    </html>
    """.strip()

    class SAQController(Controller):
        tags = ["SAQ"]
        guards = guards_list  # pyright: ignore[reportUnknownVariableType]
        include_in_schema = include_in_schema_

        @get(
            operation_id="WorkerQueueList",
            name="worker:queue-list",
            path=[f"{url_base}/api/queues"],
            media_type=MediaType.JSON,
            cache=False,
            summary="Queue List",
            description="List configured worker queues.",
        )
        async def queue_list(self, task_queues: NamedDependency[TaskQueues]) -> dict[str, list[QueueInfo]]:
            """Return summary information for all configured queues."""
            return {"queues": [await queue.info() for queue in task_queues.queues.values()]}

        @get(
            operation_id="WorkerQueueDetail",
            name="worker:queue-detail",
            path=f"{url_base}/api/queues/{{queue_id:str}}",
            media_type=MediaType.JSON,
            cache=False,
            summary="Queue Detail",
            description="List queue details.",
        )
        async def queue_detail(
            self,
            task_queues: NamedDependency[TaskQueues],
            queue_id: FromPath[str],
            offset: FromQuery[int] = 0,
            limit: FromQuery[int] = 10,
        ) -> dict[str, QueueInfo]:
            """Return queue details and paged job entries."""
            queue = get_queue_or_404(task_queues, queue_id)
            return {"queue": await queue.info(jobs=True, offset=offset, limit=limit)}

        @get(
            operation_id="WorkerJobDetail",
            name="worker:job-detail",
            path=f"{url_base}/api/queues/{{queue_id:str}}/jobs/{{job_id:str}}",
            media_type=MediaType.JSON,
            cache=False,
            summary="Job Details",
            description="List job details.",
        )
        async def job_detail(
            self, task_queues: NamedDependency[TaskQueues], queue_id: FromPath[str], job_id: FromPath[str]
        ) -> dict[str, dict[str, Any]]:
            """Return safe-serialized job details via SAQ's ``job_dict`` helper."""
            queue = get_queue_or_404(task_queues, queue_id)
            job = await job_info(queue, job_id)
            return {"job": cast("dict[str, Any]", saq_job_dict(job))}

        @post(
            operation_id="WorkerJobRetry",
            name="worker:job-retry",
            path=f"{url_base}/api/queues/{{queue_id:str}}/jobs/{{job_id:str}}/retry",
            media_type=MediaType.JSON,
            cache=False,
            summary="Job Retry",
            description="Retry a failed job.",
            status_code=HTTP_202_ACCEPTED,
        )
        async def job_retry(
            self, task_queues: NamedDependency[TaskQueues], queue_id: FromPath[str], job_id: FromPath[str]
        ) -> dict[str, str]:
            """Retry a job from the web UI."""
            queue = get_queue_or_404(task_queues, queue_id)
            job = await job_info(queue, job_id)
            await job.retry("retried from ui")
            return {}

        @post(
            operation_id="WorkerJobAbort",
            name="worker:job-abort",
            path=f"{url_base}/api/queues/{{queue_id:str}}/jobs/{{job_id:str}}/abort",
            media_type=MediaType.JSON,
            cache=False,
            summary="Job Abort",
            description="Abort active job.",
            status_code=HTTP_202_ACCEPTED,
        )
        async def job_abort(
            self, task_queues: NamedDependency[TaskQueues], queue_id: FromPath[str], job_id: FromPath[str]
        ) -> dict[str, str]:
            """Abort an active or pending job from the web UI."""
            queue = get_queue_or_404(task_queues, queue_id)
            job = await job_info(queue, job_id)
            await job.abort("aborted from ui")
            return {}

        @get(
            operation_id="WorkerHealthCheck",
            name="worker:health",
            path=f"{url_base}/health",
            media_type=MediaType.TEXT,
            cache=False,
            summary="Health Check",
            description="Check if queues are accessible.",
        )
        async def health(self, task_queues: NamedDependency[TaskQueues]) -> Response[str]:
            """Return ``200 OK`` when at least one queue responds to ``info()``."""
            try:
                queues_info = [await queue.info() for queue in task_queues.queues.values()]
                if queues_info:
                    return Response(content="OK", media_type=MediaType.TEXT)
            except Exception:  # noqa: BLE001, S110
                pass
            return Response(
                content="Service Unavailable", media_type=MediaType.TEXT, status_code=HTTP_500_INTERNAL_SERVER_ERROR
            )

        @get(
            [
                url_base,
                f"{url_base}/",
                f"{url_base}/queues/{{queue_id:str}}",
                f"{url_base}/queues/{{queue_id:str}}/jobs/{{job_id:str}}",
            ],
            operation_id="WorkerIndex",
            name="worker:index",
            media_type=MediaType.HTML,
            include_in_schema=False,
        )
        async def index(self, queue_id: FromPath[str | None] = None, job_id: FromPath[str | None] = None) -> str:
            """Serve the SAQ single-page web UI shell."""
            return html_template

    return SAQController
