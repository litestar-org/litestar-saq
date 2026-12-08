"""Metadata for the project."""

from importlib.metadata import PackageNotFoundError, metadata, version

__all__ = ("__project__", "__version__")

try:
    __version__ = version("litestar-saq")
    """Version of the project."""
    __project__ = str(metadata("litestar-saq")["Name"])
    """Name of the project."""
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"
    __project__ = "litestar-saq"
finally:
    del version, PackageNotFoundError, metadata
