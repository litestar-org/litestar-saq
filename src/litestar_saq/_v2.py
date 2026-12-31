"""Lazily imported Litestar 2 logging configuration snapshot helpers.

This module is imported only when a Litestar 2 ``LoggingConfig`` or
``StructLoggingConfig`` instance is encountered. On Litestar 3, this module
is never imported.
"""

import copy
import importlib
import logging
import logging.config
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any, cast

from litestar_saq.exceptions import MissingDependencyError

__all__ = ("configure_v2_logging", "prepare_v2_logging_config")

_V2_QUEUE_HANDLER_CLASSES = (
    "litestar.logging.standard.QueueListenerHandler",
    "logging.handlers.QueueHandler",
    "logging.handlers.QueueListener",
)


@dataclass(slots=True)
class _SpawnLoggingConfig:
    """Pickle-safe Litestar 2 logging config snapshot for worker child processes."""

    logging_config: dict[str, Any] | None = None
    logging_module: str = "logging"
    structlog_config: dict[str, Any] | None = None
    standard_lib_logging_config: dict[str, Any] | None = None
    standard_lib_logging_module: str = "logging"

    def configure(self) -> Callable[[str], Any]:
        """Configure structlog and/or standard-library logging in a child process."""
        logger_factory: Callable[[str], Any] | None = None
        if self.structlog_config is not None:
            try:
                import structlog
            except ImportError as exc:
                raise MissingDependencyError(package="structlog") from exc
            logger_factory = structlog.get_logger
            structlog.configure(**self.structlog_config)
        if self.logging_config is not None:
            logger_factory = _configure_logging_dict(self.logging_module, self.logging_config)
        if logger_factory is None:
            logger_factory = logging.getLogger
        return logger_factory

    def configure_standard_lib_logging(self) -> Callable[[str], Any]:
        """Configure the standard-library logger backing a ``StructLoggingConfig`` snapshot."""
        if self.standard_lib_logging_config is not None:
            return _configure_logging_dict(self.standard_lib_logging_module, self.standard_lib_logging_config)
        return logging.getLogger


def prepare_v2_logging_config(logging_config: Any) -> Any:
    """Convert a Litestar 2 ``LoggingConfig`` or ``StructLoggingConfig`` into a pickle-safe snapshot."""
    from litestar.logging.config import LoggingConfig, StructLoggingConfig

    if isinstance(logging_config, LoggingConfig):
        logging_module, log_dictconfig = _logging_config_to_dict(logging_config)
        return _SpawnLoggingConfig(logging_config=log_dictconfig, logging_module=logging_module)

    if isinstance(logging_config, StructLoggingConfig):
        structlog_config = _structlog_config_to_dict(logging_config)
        standard_lib_logging_config = None
        standard_lib_logging_module = "logging"
        if logging_config.standard_lib_logging_config is not None:
            standard_lib_logging_module, standard_lib_logging_config = _logging_config_to_dict(
                logging_config.standard_lib_logging_config
            )
        return _SpawnLoggingConfig(
            structlog_config=structlog_config,
            standard_lib_logging_config=standard_lib_logging_config,
            standard_lib_logging_module=standard_lib_logging_module,
        )

    return logging_config


def configure_v2_logging(logging_config: Any) -> None:
    """Apply standard-library logging for a Litestar 2 ``StructLoggingConfig`` or spawn snapshot."""
    if isinstance(logging_config, _SpawnLoggingConfig):
        logging_config.configure_standard_lib_logging()
        return

    from litestar.logging.config import StructLoggingConfig

    if isinstance(logging_config, StructLoggingConfig) and logging_config.standard_lib_logging_config is not None:
        logging_config.standard_lib_logging_config.configure()


def _configure_logging_dict(logging_module: str, logging_config: dict[str, Any]) -> Callable[[str], Any]:
    if logging_module == "picologging":
        try:
            pico_logging = importlib.import_module("picologging")
            pico_config = importlib.import_module("picologging.config")
        except ImportError as exc:
            raise MissingDependencyError(package="picologging") from exc
        get_logger = cast("Callable[[str], Any]", pico_logging.getLogger)
        dict_config = pico_config.dictConfig
    else:
        get_logger = logging.getLogger
        dict_config = logging.config.dictConfig

    dict_config(copy.deepcopy(logging_config))
    return get_logger


def _is_queue_handler(handler: dict[str, Any]) -> bool:
    handler_class = handler.get("class") or handler.get("()")
    if isinstance(handler_class, str) and any(cls in handler_class for cls in _V2_QUEUE_HANDLER_CLASSES):
        return True
    if isinstance(handler_class, type):
        handler_path = f"{handler_class.__module__}.{handler_class.__qualname__}"
        if any(cls in handler_path for cls in _V2_QUEUE_HANDLER_CLASSES):
            return True
    return "listener" in handler


def _neutralize_queue_handlers_for_spawn(logging_config: dict[str, Any]) -> None:
    handlers = logging_config.get("handlers")
    if not isinstance(handlers, dict):
        return
    typed_handlers = cast("dict[str, Any]", handlers)
    for name, handler in list(typed_handlers.items()):
        if not isinstance(handler, dict):
            continue
        handler_config = cast("dict[str, Any]", handler)
        if not _is_queue_handler(handler_config):
            continue
        replacement: dict[str, Any] = {"class": "logging.StreamHandler"}
        if "formatter" in handler_config:
            replacement["formatter"] = handler_config["formatter"]
        if "level" in handler_config:
            replacement["level"] = handler_config["level"]
        typed_handlers[name] = replacement


def _logging_config_to_dict(logging_config: Any) -> tuple[str, dict[str, Any]]:
    excluded_fields = {
        "logging_module",
        "configure_root_logger",
        "exception_logging_handler",
        "log_exceptions",
        "propagate",
        "traceback_line_limit",
        "disable_stack_trace",
    }
    if not logging_config.configure_root_logger:
        excluded_fields.add("root")
    if logging_config.logging_module == "picologging":
        excluded_fields.add("incremental")

    log_dictconfig = {
        item.name: copy.deepcopy(getattr(logging_config, item.name))
        for item in fields(logging_config)
        if getattr(logging_config, item.name) is not None and item.name not in excluded_fields
    }
    _neutralize_queue_handlers_for_spawn(log_dictconfig)
    return cast("str", logging_config.logging_module), log_dictconfig


def _structlog_config_to_dict(logging_config: Any) -> dict[str, Any]:
    excluded_fields = {
        "standard_lib_logging_config",
        "log_exceptions",
        "traceback_line_limit",
        "exception_logging_handler",
        "pretty_print_tty",
        "disable_stack_trace",
    }
    return {
        item.name: copy.deepcopy(getattr(logging_config, item.name))
        for item in fields(logging_config)
        if getattr(logging_config, item.name) is not None and item.name not in excluded_fields
    }
