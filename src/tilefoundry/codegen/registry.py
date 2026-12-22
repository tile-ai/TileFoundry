"""Code-generation handlers keyed by target class and Op class."""

from collections.abc import Callable

from tilefoundry import dispatch

registry = dispatch.Registry("codegen")


def register(target: type, op: type) -> Callable[[Callable], Callable]:
    """Register how the target writes an Op."""
    return registry.register_for((target, op))


__all__ = ["register", "registry"]
