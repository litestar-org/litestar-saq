from litestar import Litestar
from litestar.connection import ASGIConnection
from litestar.exceptions import NotAuthorizedException
from litestar.handlers.base import BaseRouteHandler

from litestar_saq import QueueConfig, SAQConfig, SAQPlugin


def require_admin_token(connection: ASGIConnection[object, object, object, object], _: BaseRouteHandler) -> None:
    """Reject requests missing the expected admin token header."""
    if connection.headers.get("x-admin-token") != "secret-token":
        msg = "Admin token required"
        raise NotAuthorizedException(msg)


saq = SAQPlugin(
    config=SAQConfig(
        web_enabled=True,
        web_path="/admin/queues",
        web_guards=[require_admin_token],
        web_include_in_schema=True,
        queue_configs=[QueueConfig(name="default", dsn="redis://localhost:6379/0")],
    )
)

app = Litestar(plugins=[saq])
