"""Opaque target objects identified only by their kind.

See [types](docs/spec/types.md).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ObjectType:
    """An opaque value; the target owns its representation and operations."""

    kind: str

    def __class_getitem__(cls, kind: str) -> "ObjectType":
        return cls(kind)


__all__ = ["ObjectType"]
