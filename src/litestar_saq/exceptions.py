"""Exception hierarchy for ``litestar-saq``."""

from litestar.exceptions import ImproperlyConfiguredException

__all__ = ("ImproperConfigurationError", "LitestarSaqError", "MissingDependencyError")


class LitestarSaqError(Exception):
    """Base exception type for ``litestar-saq``."""


class ImproperConfigurationError(LitestarSaqError, ImproperlyConfiguredException):
    """Raised when plugin, queue, logging, or worker configuration is invalid or missing."""

    def __str__(self) -> str:
        """Return the configuration message without an HTTP status prefix."""
        return self.detail


class MissingDependencyError(LitestarSaqError, ImportError):
    """Raised when an optional dependency required by a ``litestar-saq`` feature is missing."""

    def __init__(self, package: str, extra: str | None = None, *, install_hint: str | None = None) -> None:
        """Initialize the error naming the missing package and install target."""
        target = install_hint or (f"litestar-saq[{extra}]" if extra else package)
        msg = f"Package {package!r} is not installed but required. Install it with: pip install '{target}'"
        super().__init__(msg)
