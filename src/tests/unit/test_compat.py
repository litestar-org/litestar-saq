"""Tests for Litestar version compatibility helpers and exception types."""

import importlib
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import click
import litestar.di
import pytest
from litestar.exceptions import ImproperlyConfiguredException

import litestar_saq._compat as compat_module
from litestar_saq._compat import (
    FallbackTable,
    LazyConsole,
    PlainConsole,
    build_provider,
    create_console,
    create_static_assets_router,
    enable_app_debug,
    get_app_logging_config,
    is_v2_logging_config,
    is_v2_spawn_logging_config,
    load_click_primitives,
    load_litestar_cli_primitives,
    load_table_cls,
    module_available,
    register_type_provider,
    resolve_outer_scope,
    strip_rich_markup,
)
from litestar_saq.exceptions import ImproperConfigurationError, LitestarSaqError, MissingDependencyError


def test_improper_configuration_error_inherits_both_bases_and_preserves_str() -> None:
    exc = ImproperConfigurationError("missing queue")

    assert isinstance(exc, LitestarSaqError)
    assert isinstance(exc, ImproperlyConfiguredException)
    assert str(exc) == "missing queue"


@pytest.mark.parametrize(
    ("kwargs", "expected_target"),
    [
        ({"package": "click", "extra": "cli"}, "litestar-saq[cli]"),
        ({"package": "redis", "extra": "redis"}, "litestar-saq[redis]"),
        ({"package": "structlog"}, "structlog"),
        ({"package": "litestar[cli]", "install_hint": "litestar[cli]"}, "litestar[cli]"),
    ],
)
def test_missing_dependency_error_formats_install_hint(kwargs: dict[str, Any], expected_target: str) -> None:
    exc = MissingDependencyError(**kwargs)

    assert isinstance(exc, LitestarSaqError)
    assert isinstance(exc, ImportError)
    assert f"pip install '{expected_target}'" in str(exc)


@pytest.mark.parametrize(
    ("scopes", "expected"),
    [(None, "app"), ([], "app"), (["app", "request", "handler"], "app"), (["request", "handler"], "request")],
)
def test_resolve_outer_scope(scopes: list[str] | None, expected: str) -> None:
    app_config = types.SimpleNamespace(dependency_scopes=scopes)

    assert resolve_outer_scope(app_config) == expected  # type: ignore[arg-type]


def test_build_provider_uses_v3_provider_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[Any, dict[str, Any]]] = []

    class FakeProvider:
        def __init__(self, fn: Any, **kwargs: Any) -> None:
            captured.append((fn, kwargs))

    monkeypatch.setattr(litestar.di, "Provider", FakeProvider, raising=False)
    monkeypatch.setattr(litestar.di, "TypeDependency", object(), raising=False)

    def factory() -> str:
        return "ok"

    provider = build_provider(factory, key="task_queues", scope="request", sync_to_thread=False, use_cache=True)

    assert isinstance(provider, FakeProvider)
    assert captured == [(factory, {"key": "task_queues", "scope": "request", "sync_to_thread": False})]

    app_config = types.SimpleNamespace(dependencies={})
    register_type_provider(app_config, str, factory, scope="request", sync_to_thread=False)  # type: ignore[arg-type]
    assert isinstance(app_config.dependencies[str], FakeProvider)


def test_register_type_provider_preserves_existing_user_override(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeProvider:
        def __init__(self, fn: Any, **kwargs: Any) -> None:
            self.fn = fn
            self.kwargs = kwargs

    monkeypatch.setattr(litestar.di, "Provider", FakeProvider, raising=False)
    monkeypatch.setattr(litestar.di, "TypeDependency", object(), raising=False)

    sentinel = object()
    app_config = types.SimpleNamespace(dependencies={str: sentinel})
    register_type_provider(app_config, str, lambda: "new", scope="app", sync_to_thread=False)  # type: ignore[arg-type]

    assert app_config.dependencies[str] is sentinel


def test_register_type_provider_aliases_named_dependency_when_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeProvider:
        def __init__(self, fn: Any, **kwargs: Any) -> None:
            self.fn = fn
            self.kwargs = kwargs

    def fake_dependency(*, key: str, kind: str) -> tuple[str, str]:
        return (key, kind)

    monkeypatch.setattr(litestar.di, "Provider", FakeProvider, raising=False)
    monkeypatch.setattr(litestar.di, "TypeDependency", object(), raising=False)
    monkeypatch.setattr(litestar.di, "Dependency", fake_dependency, raising=False)

    app_config = types.SimpleNamespace(dependencies={})
    register_type_provider(
        app_config,  # type: ignore[arg-type]
        dict,
        lambda: {},
        scope="handler",
        named_key="task_queues",
    )

    provider = app_config.dependencies[dict]
    assert isinstance(provider, FakeProvider)
    assert provider.kwargs == {"key": dict, "kind": "type", "scope": "handler", "sync_to_thread": False}
    assert provider.fn("delegated") == "delegated"


def test_enable_app_debug_handles_writable_and_readonly_properties() -> None:
    class WritableApp:
        def __init__(self) -> None:
            self._debug = False

        @property
        def debug(self) -> bool:
            return self._debug

        @debug.setter
        def debug(self, value: bool) -> None:
            self._debug = value

    class ReadOnlyApp:
        @property
        def debug(self) -> bool:
            return False

    writable = WritableApp()
    readonly = ReadOnlyApp()

    assert enable_app_debug(writable) is True  # type: ignore[arg-type]
    assert writable.debug is True
    assert enable_app_debug(readonly) is False  # type: ignore[arg-type]
    assert readonly.debug is False


def test_get_app_logging_config_returns_none_when_attribute_missing() -> None:
    assert get_app_logging_config(types.SimpleNamespace()) is None  # type: ignore[arg-type]
    sentinel = object()
    assert get_app_logging_config(types.SimpleNamespace(logging_config=sentinel)) is sentinel  # type: ignore[arg-type]


def test_v2_logging_predicates_do_not_import_v2_module() -> None:
    sys.modules.pop("litestar_saq._v2", None)

    assert is_v2_logging_config(None) is False
    assert is_v2_logging_config({"version": 1}) is False
    assert is_v2_spawn_logging_config(None) is False
    assert is_v2_spawn_logging_config({"version": 1}) is False
    assert "litestar_saq._v2" not in sys.modules


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Starting [yellow]SAQ[/] workers", "Starting SAQ workers"),
        ("[green]Enabled[/]", "Enabled"),
        ("[bold red]Error[/bold red]", "Error"),
        (r"\[literal] value", "[literal] value"),
        (r"\\[blue]tagged[/]", r"\tagged"),
        ("empty [] brackets", "empty [] brackets"),
        (r"dangling \[bracket", "dangling [bracket"),
        ("plain [not:a:tag]", "plain [not:a:tag]"),
    ],
)
def test_strip_rich_markup(raw: str, expected: str) -> None:
    assert strip_rich_markup(raw) == expected


def test_plain_console_writes_print_and_rule(capsys: pytest.CaptureFixture[str]) -> None:
    plain = PlainConsole()

    assert plain.is_terminal is False
    plain.rule("[yellow]Starting SAQ Workers[/]", align="left")
    plain.rule("   ")
    plain.print("[green]Enabled[/]", "workers", [1, 2], sep=" - ")
    plain.print("[yellow]Raw[/]", markup=False)

    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == "Starting SAQ Workers\nEnabled - workers - [1, 2]\n[yellow]Raw[/]\n"


def test_lazy_console_reuses_loaded_litestar_console(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    backing = PlainConsole()
    fake_cli = types.ModuleType("litestar.cli")
    fake_cli.__dict__["console"] = backing
    monkeypatch.setitem(sys.modules, "litestar.cli", fake_cli)

    lazy = LazyConsole()
    lazy.print("[green]ready[/]")
    lazy.rule("[blue]done[/]")

    assert lazy.is_terminal is False
    assert capsys.readouterr().out == "ready\ndone\n"


def test_create_console_and_lazy_console_fall_back_without_rich(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "rich", None)
    monkeypatch.delitem(sys.modules, "litestar.cli", raising=False)
    monkeypatch.delitem(sys.modules, "litestar.cli._utils", raising=False)

    assert module_available("rich") is False
    assert isinstance(create_console(), PlainConsole)

    lazy = LazyConsole()
    assert isinstance(lazy._resolve(), PlainConsole)


def test_fallback_table_and_load_table_cls_without_rich(monkeypatch: pytest.MonkeyPatch) -> None:
    table = FallbackTable(title="[bold]Workers[/]", show_header=True)
    table.add_column("[cyan]Key[/]")
    table.add_column("[blue]Value[/]")
    table.add_row("Debug mode", "[green]Enabled[/]")
    table.add_row("Queues", "2")

    rendered = str(table)
    assert "Workers" in rendered
    assert "Key" in rendered
    assert "Debug mode  Enabled" in rendered
    assert "Queues      2" in rendered
    assert "[green]" not in rendered

    monkeypatch.setitem(sys.modules, "rich", None)
    monkeypatch.setitem(sys.modules, "rich.table", None)
    assert load_table_cls() is FallbackTable


def test_load_click_primitives_prefers_rich_click() -> None:
    primitives = load_click_primitives()

    assert primitives.using_rich_click is True
    assert primitives.int_range is click.IntRange
    assert callable(primitives.group)
    assert callable(primitives.option)


def test_load_click_primitives_falls_back_to_click(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "rich_click", None)

    primitives = load_click_primitives()

    assert primitives.using_rich_click is False
    assert primitives.group is click.group
    assert primitives.option is click.option
    assert primitives.int_range is click.IntRange


def test_load_click_primitives_raises_when_click_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "rich_click", None)
    monkeypatch.setitem(sys.modules, "click", None)

    with pytest.raises(MissingDependencyError, match=r"litestar-saq\[cli\]") as exc_info:
        load_click_primitives()

    assert isinstance(exc_info.value.__cause__, ImportError)


def test_create_static_assets_router_handles_symlink_flag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def fake_create(**kwargs: Any) -> object:
        captured.clear()
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(compat_module, "create_static_files_router", fake_create)
    monkeypatch.setattr(compat_module, "_STATIC_ROUTER_PARAMS", frozenset({"allow_symlinks_outside_directory"}))
    create_static_assets_router("/saq/static", tmp_path, name="saq", opt={"exclude_from_auth": True})
    assert captured["allow_symlinks_outside_directory"] is False
    assert captured["include_in_schema"] is False
    assert captured["opt"] == {"exclude_from_auth": True}

    monkeypatch.setattr(compat_module, "_STATIC_ROUTER_PARAMS", frozenset({"resolve_symlinks"}))
    create_static_assets_router("/saq/static", tmp_path, name="saq")
    assert "allow_symlinks_outside_directory" not in captured
    assert captured["include_in_schema"] is False


def test_load_litestar_cli_primitives_prefers_public_exports_without_importing_utils(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_group = type("PublicLitestarGroup", (), {})
    public_mod = types.ModuleType("litestar.cli")
    public_mod.__dict__["LitestarGroup"] = fake_group

    imported: list[str] = []

    def fake_import(name: str) -> types.ModuleType:
        imported.append(name)
        if name == "litestar.cli":
            return public_mod
        msg = f"unexpected import: {name}"
        raise AssertionError(msg)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    resolved = load_litestar_cli_primitives()

    assert imported == ["litestar.cli"]
    assert resolved.group is fake_group


def test_load_litestar_cli_primitives_falls_back_to_utils(monkeypatch: pytest.MonkeyPatch) -> None:
    public_mod = types.ModuleType("litestar.cli")
    utils_mod = types.ModuleType("litestar.cli._utils")
    utils_group = type("UtilsLitestarGroup", (), {})
    utils_mod.__dict__["LitestarGroup"] = utils_group

    modules = {"litestar.cli": public_mod, "litestar.cli._utils": utils_mod}
    imported: list[str] = []

    def fake_import(name: str) -> types.ModuleType:
        imported.append(name)
        if name in modules:
            return modules[name]
        msg = f"unexpected import: {name}"
        raise AssertionError(msg)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    resolved = load_litestar_cli_primitives()

    assert imported == ["litestar.cli", "litestar.cli._utils"]
    assert resolved.group is utils_group


@pytest.mark.parametrize(
    ("missing_name", "expected_package", "expected_target"),
    [
        ("click", "click", r"litestar-saq\[cli\]"),
        ("litestar.cli._utils", "click", r"litestar-saq\[cli\]"),
        (None, "click", r"litestar-saq\[cli\]"),
        ("rich", "rich", r"litestar\[cli\]"),
        ("rich.table", "rich", r"litestar\[cli\]"),
    ],
)
def test_load_litestar_cli_primitives_wraps_import_errors(
    monkeypatch: pytest.MonkeyPatch, missing_name: str | None, expected_package: str, expected_target: str
) -> None:
    error = ModuleNotFoundError(f"No module named {missing_name!r}", name=missing_name)

    def failing_import(name: str) -> Any:
        del name
        raise error

    monkeypatch.setattr(importlib, "import_module", failing_import)

    with pytest.raises(MissingDependencyError, match=rf"Package '{expected_package}'.*{expected_target}") as exc_info:
        load_litestar_cli_primitives()

    assert exc_info.value.__cause__ is error


def test_plugin_import_and_app_creation_do_not_import_cli_dependencies() -> None:
    script = """
import sys
for blocked in ("click", "rich", "rich_click"):
    sys.modules[blocked] = None

from litestar import Litestar
from litestar_saq import SAQConfig, SAQPlugin

app = Litestar(plugins=[SAQPlugin(SAQConfig(web_enabled=True))])
assert app.plugins.get(SAQPlugin) is not None
assert "litestar_saq._v2" not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
