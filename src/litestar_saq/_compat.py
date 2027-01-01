"""Litestar 2 and 3 feature-detection and progressive CLI compatibility helpers."""

import importlib
import importlib.util
import inspect
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Final, Protocol, TypeVar, cast

import litestar.di
from litestar.static_files import create_static_files_router  # pyright: ignore[reportUnknownVariableType]

from litestar_saq.exceptions import MissingDependencyError

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

    from click import Group
    from litestar import Litestar, Router
    from litestar.config.app import AppConfig

    from litestar_saq.config import SAQConfig

__all__ = (
    "TYPE_DEPENDENCY",
    "ClickPrimitives",
    "FallbackTable",
    "LazyConsole",
    "LitestarCLIPrimitives",
    "PlainConsole",
    "build_provider",
    "configure_v2_logging",
    "create_console",
    "create_static_assets_router",
    "enable_app_debug",
    "get_app_logging_config",
    "is_v2_logging_config",
    "is_v2_spawn_logging_config",
    "load_click_primitives",
    "load_litestar_cli_primitives",
    "load_table_cls",
    "module_available",
    "prepare_v2_logging_config",
    "register_type_provider",
    "resolve_outer_scope",
    "resolve_worker_logging_config",
    "strip_rich_markup",
)

_F = TypeVar("_F", bound=Callable[..., Any])

TYPE_DEPENDENCY: Final[Any] = getattr(litestar.di, "TypeDependency", None)
_STATIC_ROUTER_PARAMS: Final[frozenset[str]] = frozenset(
    inspect.signature(cast("Callable[..., Any]", create_static_files_router)).parameters
)
_RICH_MARKUP_RE = re.compile(r"(\\*)\[(/?(?:[a-zA-Z][a-zA-Z0-9_ ]*)?)\]|(\\*)\[")


class _IdentityDecorator(Protocol):
    def __call__(self, func: _F) -> _F: ...


@dataclass(frozen=True, slots=True)
class ClickPrimitives:
    """Resolved Click or Rich-Click decorators and parameter types."""

    group: Callable[..., Callable[[Callable[..., Any]], "Group"]]
    int_range: type[Any]
    option: Callable[..., _IdentityDecorator]
    using_rich_click: bool


@dataclass(frozen=True, slots=True)
class LitestarCLIPrimitives:
    """Resolved Litestar CLI base classes."""

    group: "type[Group]"


class PlainConsole:
    """Plain stdout console fallback used when ``rich`` is not installed."""

    __slots__ = ()

    is_terminal: ClassVar[bool] = False

    @staticmethod
    def print(*objects: Any, sep: str = " ", end: str = "\n", markup: bool = True, **kwargs: Any) -> None:
        """Write rendered values to stdout after optionally stripping Rich markup."""
        del kwargs
        rendered = [strip_rich_markup(obj) if markup and isinstance(obj, str) else str(obj) for obj in objects]
        sys.stdout.write(f"{sep.join(rendered)}{end}")
        sys.stdout.flush()

    @staticmethod
    def rule(title: Any = "", **kwargs: Any) -> None:
        """Write a non-empty heading to stdout after stripping Rich markup."""
        del kwargs
        cleaned = strip_rich_markup(str(title)).strip() if title else ""
        if cleaned:
            sys.stdout.write(f"{cleaned}\n")
            sys.stdout.flush()


class LazyConsole:
    """Console proxy that defers importing ``rich`` until first console output."""

    __slots__ = ("_console",)

    def __init__(self) -> None:
        self._console: Any = None

    @property
    def is_terminal(self) -> bool:
        """Return whether the resolved console writes to an interactive terminal."""
        return bool(self._resolve().is_terminal)

    def print(self, *objects: Any, **kwargs: Any) -> None:
        """Render objects through the resolved console."""
        self._resolve().print(*objects, **kwargs)

    def rule(self, title: Any = "", **kwargs: Any) -> None:
        """Render a section heading through the resolved console."""
        self._resolve().rule(title, **kwargs)

    def __getattr__(self, name: str) -> Any:
        """Forward additional attributes to the resolved console."""
        return getattr(self._resolve(), name)

    def _resolve(self) -> Any:
        if self._console is None:
            self._console = self._load_console()
        return self._console

    @staticmethod
    def _load_console() -> Any:
        for module_name in ("litestar.cli", "litestar.cli._utils"):
            cli_module = sys.modules.get(module_name)
            resolved = getattr(cli_module, "console", None) if cli_module is not None else None
            if resolved is not None:
                return resolved

        try:
            from rich import get_console as rich_get_console
        except ImportError:
            return PlainConsole()
        return rich_get_console()


class FallbackTable:
    """Plain-text replacement for ``rich.table.Table``."""

    __slots__ = ("_columns", "_rows", "show_header", "title")

    def __init__(self, *, title: str | None = None, show_header: bool = True, **kwargs: Any) -> None:
        del kwargs
        self.title = title
        self.show_header = show_header
        self._columns: list[str] = []
        self._rows: list[tuple[str, ...]] = []

    def add_column(self, header: str = "", **kwargs: Any) -> None:
        """Register a table column header."""
        del kwargs
        self._columns.append(strip_rich_markup(str(header)))

    def add_row(self, *renderables: Any, **kwargs: Any) -> None:
        """Append a row of plain-text cells."""
        del kwargs
        self._rows.append(tuple(strip_rich_markup(str(cell)) for cell in renderables))

    def __str__(self) -> str:
        col_count = max([len(self._columns), *(len(row) for row in self._rows)], default=0)
        if col_count == 0:
            return strip_rich_markup(self.title) if self.title else ""

        headers = [*self._columns, *([""] * (col_count - len(self._columns)))]
        padded_rows = [(*row, *([""] * (col_count - len(row)))) for row in self._rows]
        show_headers = self.show_header and any(headers)
        grid = [headers, *padded_rows] if show_headers else padded_rows
        widths = [max((len(row[idx]) for row in grid), default=0) for idx in range(col_count)]

        lines: list[str] = []
        if self.title:
            lines.append(strip_rich_markup(self.title))
        if show_headers:
            lines.append("  ".join(headers[idx].ljust(widths[idx]) for idx in range(col_count)).rstrip())
            lines.append("  ".join("-" * widths[idx] for idx in range(col_count)).rstrip())
        lines.extend("  ".join(row[idx].ljust(widths[idx]) for idx in range(col_count)).rstrip() for row in padded_rows)
        return "\n".join(lines)


def module_available(name: str) -> bool:
    """Return whether ``name`` can be imported without loading it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def strip_rich_markup(text: str) -> str:
    """Strip unescaped Rich markup tags and unescape literal brackets."""

    def _replace(match: re.Match[str]) -> str:
        tag_slashes = match.group(1)
        tag_body = match.group(2)
        if tag_body is not None:
            collapsed = "\\" * (len(tag_slashes) // 2)
            if len(tag_slashes) % 2 == 1:
                return f"{collapsed}[{tag_body}]"
            if tag_body == "":
                return f"{collapsed}[]"
            return collapsed
        literal_slashes = match.group(3)
        if len(literal_slashes) % 2 == 1:
            collapsed = "\\" * (len(literal_slashes) // 2)
            return f"{collapsed}["
        return match.group(0)

    return _RICH_MARKUP_RE.sub(_replace, text)


def create_console() -> Any:
    """Return a lazy Rich console when ``rich`` is discoverable, else ``PlainConsole``."""
    return LazyConsole() if module_available("rich") else PlainConsole()


def load_table_cls() -> type[Any]:
    """Return ``rich.table.Table`` when ``rich`` is available, else ``FallbackTable``."""
    try:
        from rich.table import Table
    except ImportError:
        return FallbackTable
    return Table


def load_click_primitives() -> ClickPrimitives:
    """Resolve Click decorators and types, preferring ``rich_click`` over ``click``.

    Raises:
        MissingDependencyError: When neither ``rich_click`` nor ``click`` is installed.
    """
    using_rich_click = False
    try:
        click_ui: Any = importlib.import_module("rich_click")
        using_rich_click = True
    except ImportError:
        try:
            click_ui = importlib.import_module("click")
        except ImportError as exc:
            raise MissingDependencyError(package="click", extra="cli") from exc

    return ClickPrimitives(
        group=click_ui.group, int_range=click_ui.IntRange, option=click_ui.option, using_rich_click=using_rich_click
    )


def load_litestar_cli_primitives() -> LitestarCLIPrimitives:
    """Resolve Litestar CLI base classes, preferring public ``litestar.cli`` exports.

    Checks ``litestar.cli`` first for Litestar 3 public re-exports and falls
    back to ``litestar.cli._utils`` on Litestar 2.25+.

    Raises:
        MissingDependencyError: When Litestar CLI dependencies are unavailable.
    """
    last_error: ImportError | None = None
    for module_name in ("litestar.cli", "litestar.cli._utils"):
        cli_module, last_error = _try_import(module_name, last_error)
        if cli_module is None:
            continue
        group_cls: type[Group] | None = getattr(cli_module, "LitestarGroup", None)
        if group_cls is not None:
            return LitestarCLIPrimitives(group=group_cls)

    package = _missing_package_name(last_error)
    extra = "cli" if package == "click" else None
    install_hint = None if extra is not None else "litestar[cli]"
    if last_error is not None:
        raise MissingDependencyError(package=package, extra=extra, install_hint=install_hint) from last_error
    raise MissingDependencyError(package=package, extra=extra, install_hint=install_hint)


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
    named_key: str | None = None,
) -> None:
    """Register a type-keyed dependency provider when Litestar supports ``TypeDependency``.

    When ``named_key`` is supplied and ``litestar.di.Dependency`` is available,
    the typed provider delegates to the named dependency so user overrides of
    the named key also apply to ``TypeDependency`` injections.
    """
    provider_cls = getattr(litestar.di, "Provider", None)
    if provider_cls is None or getattr(litestar.di, "TypeDependency", None) is None:
        return
    dependencies: Any = app_config.dependencies
    dependency_fn = getattr(litestar.di, "Dependency", None)
    if named_key is not None and dependency_fn is not None:
        provider = _build_type_alias_provider(
            provider_cls, dependency_fn, named_key=named_key, target_type=dep_type, scope=scope
        )
    else:
        provider = build_provider(fn, key=dep_type, scope=scope, sync_to_thread=sync_to_thread)
    dependencies.setdefault(dep_type, provider)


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
    """Return ``True`` when ``logging_config`` is a Litestar 2 logging config or user subclass instance."""
    return any(cls.__module__.startswith("litestar.logging") for cls in type(logging_config).__mro__)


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


def _build_type_alias_provider(
    provider_cls: Any, dependency_fn: Any, *, named_key: str, target_type: type[Any], scope: str
) -> Any:
    target_any: Any = target_type
    value_annotation = Annotated[target_any, dependency_fn(key=named_key, kind="named")]

    def provide_by_type(value: Any) -> Any:
        return value

    provide_by_type.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters=[inspect.Parameter("value", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=value_annotation)],
        return_annotation=target_type,
    )
    provide_by_type.__annotations__ = {"value": value_annotation, "return": target_type}
    return provider_cls(provide_by_type, key=target_type, kind="type", scope=scope, sync_to_thread=False)


def _try_import(module_name: str, last_error: ImportError | None) -> tuple["ModuleType | None", ImportError | None]:
    try:
        return importlib.import_module(module_name), last_error
    except ImportError as exc:
        return None, exc


def _missing_package_name(error: ImportError | None) -> str:
    missing_name = getattr(error, "name", None) if error is not None else None
    if not missing_name and error is not None:
        missing_name = getattr(getattr(error, "__cause__", None), "name", None)
    top_level = missing_name.split(".", 1)[0] if isinstance(missing_name, str) and missing_name else None
    return top_level if top_level and top_level != "litestar" else "click"
