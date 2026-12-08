"""Exception hierarchy for ``litestar-saq``."""

__all__ = ("ImproperConfigurationError", "LitestarSaqError")


class LitestarSaqError(Exception):
    """Base exception type for ``litestar-saq``."""


class ImproperConfigurationError(LitestarSaqError):
    """Raised when plugin, queue, logging, or worker configuration is invalid or missing."""
