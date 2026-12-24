"""Default options for evaluations within a caller's scope."""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class Options:
    """Select when evaluation releases the weights it reads."""

    resource: Literal["stream", "resident"] = "stream"

    def __post_init__(self) -> None:
        if self.resource not in ("stream", "resident"):
            raise ValueError(f"evaluator.Options: resource must be 'stream' or 'resident', got {self.resource!r}")


options_var: ContextVar[Options] = ContextVar("tilefoundry_evaluator_options", default=Options())


class Scope:
    """Override evaluation defaults for the current context."""

    def __init__(self, **options) -> None:
        Options(**options)
        self.overrides = options
        self.token: Token[Options] | None = None

    def __enter__(self) -> Scope:
        self.token = options_var.set(replace(current_options(), **self.overrides))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.token is not None:
            options_var.reset(self.token)
            self.token = None


def current_options() -> Options:
    """Return the active scope's evaluation defaults."""
    return options_var.get()


__all__ = ["Options", "Scope", "current_options"]
