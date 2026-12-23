"""Render the Jinja2 templates that hold the boilerplate of a source file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined


@lru_cache
def environment(directory: Path) -> Environment:
    return Environment(
        loader=FileSystemLoader(str(directory)), undefined=StrictUndefined, keep_trailing_newline=True
    )


def render(directory: Path, name: str, /, **values) -> str:
    """Render the template *name* of *directory*; a value the template names MUST be given."""
    return environment(directory).get_template(name).render(**values)


__all__ = ["render"]
