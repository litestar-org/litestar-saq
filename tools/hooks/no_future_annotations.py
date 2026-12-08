"""Disallow postponed evaluation of annotations in repository Python files."""

import ast
import sys
from pathlib import Path

__all__ = ("main",)


def main(argv: list[str]) -> int:
    """Scan given Python files for disallowed ``from __future__ import annotations`` imports.

    Args:
        argv: Command-line arguments with file paths starting at index 1.

    Returns:
        Zero when no disallowed imports are found, otherwise 1.
    """
    bad_files = [str(path) for raw in argv[1:] if (path := Path(raw)).suffix == ".py" and _has_future_annotations(path)]
    if not bad_files:
        return 0

    sys.stderr.write("Disallowed future import found. Remove `from __future__ import annotations` from:\n")
    for file_name in bad_files:
        sys.stderr.write(f" - {file_name}\n")
    return 1


def _has_future_annotations(path: Path) -> bool:
    """Return True when ``path`` contains ``from __future__ import annotations``."""
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return False
    try:
        tree = ast.parse(content, filename=str(path))
    except SyntaxError:
        return "from __future__ import annotations" in content

    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
