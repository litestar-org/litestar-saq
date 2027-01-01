"""Litestar 2 and 3 feature-detection compatibility helpers."""

import importlib
import inspect
import re
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Final, cast

import litestar.di
from litestar.static_files import create_static_files_router  # pyright: ignore[reportUnknownVariableType]

from litestar_saq.exceptions import MissingDependencyError

if TYPE_CHECKING:
    from pathlib import Path

    from click import Group
    from litestar import Litestar, Router
    from litestar.config.app import AppConfig

    from litestar_saq.config import SAQConfig

__all__ = (
    "TYPE_DEPENDENCY",
    "build_provider",
    "configure_v2_logging",
    "create_static_assets_router",
    "enable_app_debug",
    "get_app_logging_config",
    "get_console",
    "import_litestar_group",
    "is_plain_console",
    "is_v2_logging_config",
    "is_v2_spawn_logging_config",
    "prepare_v2_logging_config",
    "register_type_provider",
    "resolve_outer_scope",
    "resolve_worker_logging_config",
)

TYPE_DEPENDENCY: Final[Any] = getattr(litestar.di, "TypeDependency", None)
_STATIC_ROUTER_PARAMS: Final[frozenset[str]] = frozenset(
    inspect.signature(cast("Callable[..., Any]", create_static_files_router)).parameters
)
_RICH_TAG_RE = re.compile(r"\[(?:/|/?[a-zA-Z][a-zA-Z0-9_ ]*)\]")


class _PlainConsole:
    """Minimal stderr console fallback used when ``rich`` is unavailable."""

    __slots__ = ()

    def print(self, *objects: Any, **_kwargs: Any) -> None:
        """Write plain text with Rich markup tags removed to ``sys.stderr``."""
        text = " ".join(_RICH_TAG_RE.sub("", str(obj)) for obj in objects)
        sys.stderr.write(f"{text}\n")

    def rule(self, title: str = "", **_kwargs: Any) -> None:
        """Write a plain section header to ``sys.stderr``."""
        plain_title = _RICH_TAG_RE.sub("", title)
        line = f"--- {plain_title} ---\n" if plain_title else "--------\n"
        sys.stderr.write(line)


def resolve_outer_scope(app_config: "AppConfig") -> str:
    """Return the outermost configured dependency scope, defaulting to ``'app'``."""
    scopes = getattr(app_config, "dependency_scopes", None)
    if scopes:
        return str(scopes[0])
    return "app"


def build_provider(
    fn: Callable[..., Any],
    *,
    key: str | type[Any],
    scope: str = "app",
    sync_to_thread: bool | None = None,
    use_cache: bool = False,
) -> Any:
    """Build a Litestar 3 ``Provider`` or Litestar 2 ``Provide`` wrapper for ``fn``."""
    provider_cls = getattr(litestar.di, "Provider", None)
    if provider_cls is not None:
        kwargs: dict[str, Any] = {"key": key, "scope": scope}
        if sync_to_thread is not None:
            kwargs["sync_to_thread"] = sync_to_thread
        return provider_cls(fn, **kwargs)

    kwargs = {"use_cache": use_cache}
    if sync_to_thread is not None:
        kwargs["sync_to_thread"] = sync_to_thread
    return litestar.di.Provide(dependency=fn, **kwargs)


def register_type_provider(
    app_config: "AppConfig",
    dep_type: type[Any],
    fn: Callable[..., Any],
    *,
    scope: str,
    sync_to_thread: bool | None = None,
) -> None:
    """Register a type-keyed dependency provider when Litestar supports ``TypeDependency``."""
    if getattr(litestar.di, "Provider", None) is None or getattr(litestar.di, "TypeDependency", None) is None:
        return
    dependencies: Any = app_config.dependencies
    dependencies.setdefault(dep_type, build_provider(fn, key=dep_type, scope=scope, sync_to_thread=sync_to_thread))


def get_app_logging_config(app: "Litestar") -> Any | None:
    """Return ``app.logging_config`` on Litestar 2 or ``None`` on Litestar 3."""
    return getattr(app, "logging_config", None)


def resolve_worker_logging_config(app: "Litestar", config: "SAQConfig") -> Any | None:
    """Return explicit ``config.logging_config`` when set, else ``app.logging_config``."""
    if config.logging_config is not None:
        return config.logging_config
    return get_app_logging_config(app)


def enable_app_debug(app: "Litestar") -> bool:
    """Set ``app.debug = True`` when writable (Litestar 2); return ``False`` on Litestar 3."""
    debug_attr = getattr(type(app), "debug", None)
    if isinstance(debug_attr, property) and debug_attr.fset is None:
        return False
    try:
        setattr(app, "debug", True)
    except AttributeError:
        return False
    return True


def is_v2_logging_config(logging_config: object) -> bool:
    """Return ``True`` when ``logging_config`` is a Litestar 2 logging config instance."""
    if logging_config is None:
        return False
    return type(logging_config).__module__.startswith("litestar.logging")


def is_v2_spawn_logging_config(logging_config: object) -> bool:
    """Return ``True`` when ``logging_config`` is a pickled Litestar 2 spawn snapshot."""
    if logging_config is None:
        return False
    return type(logging_config).__module__ == "litestar_saq._v2"


def prepare_v2_logging_config(logging_config: Any) -> Any:
    """Lazily convert a Litestar 2 logging config into a pickle-safe snapshot."""
    from litestar_saq._v2 import prepare_v2_logging_config as _prepare

    return _prepare(logging_config)


def configure_v2_logging(logging_config: Any) -> None:
    """Lazily apply standard-library logging for a Litestar 2 ``StructLoggingConfig`` or spawn snapshot."""
    from litestar_saq._v2 import configure_v2_logging as _configure

    _configure(logging_config)


def import_litestar_group() -> "type[Group]":
    """Return ``LitestarGroup`` from public ``litestar.cli`` when exported, else ``litestar.cli._utils``."""
    try:
        litestar_cli = importlib.import_module("litestar.cli")
    except ImportError as exc:
        if exc.name == "click":
            raise MissingDependencyError(package="click", extra="cli") from exc
        raise MissingDependencyError(package="litestar[cli]", install_hint="litestar[cli]") from exc

    group_cls: type[Group] | None = getattr(litestar_cli, "LitestarGroup", None)
    if group_cls is not None:
        return group_cls

    try:
        from litestar.cli._utils import LitestarGroup
    except ImportError as exc:
        raise MissingDependencyError(package="litestar[cli]", install_hint="litestar[cli]") from exc
    return LitestarGroup


def create_static_assets_router(
    path: str, directory: "Path", *, name: str, opt: dict[str, Any] | None = None
) -> "Router":
    """Create a static files router with schema exclusion and safe symlink handling."""
    kwargs: dict[str, Any] = {
        "directories": [directory],
        "path": path,
        "name": name,
        "html_mode": False,
        "include_in_schema": False,
    }
    if opt is not None:
        kwargs["opt"] = opt
    if "allow_symlinks_outside_directory" in _STATIC_ROUTER_PARAMS:
        kwargs["allow_symlinks_outside_directory"] = False
    return create_static_files_router(**kwargs)


def get_console() -> Any:
    """Return Rich's shared CLI console, or a plain stderr fallback when ``rich`` is unavailable."""
    try:
        from rich import get_console as rich_get_console
    except ImportError:
        return _PlainConsole()
    return rich_get_console()


def is_plain_console(console: Any) -> bool:
    """Return ``True`` when ``console`` is the plain stderr fallback."""
    return isinstance(console, _PlainConsole)
