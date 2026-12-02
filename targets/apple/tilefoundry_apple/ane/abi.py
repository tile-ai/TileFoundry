"""Names shared by ANE library emission and loading."""

from tilefoundry.interfaces import valuation
from tilefoundry.ir import core


def entry_name(owner: core.Module, fn: core.PrimFunction) -> str:
    """The dotted name for the exported entry and its lifecycle registrations."""
    ref = next(
        ref for ref, reading in valuation.collect_functions(owner).items()
        if reading.function is fn
    )
    return f"{owner.name}.{ref.qualified_name}"


__all__ = ["entry_name"]
