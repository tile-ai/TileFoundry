"""Reuse deterministic work within one program while returning isolated IR graphs."""

import copyreg
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType

import isl

from tilefoundry import cli
from tilefoundry.ir import expr

_CURRENT = ContextVar("program_results", default=None)


class _Entries(dict):
    def __init__(self, *, load_only):
        super().__init__()
        self.load_only = load_only


@contextmanager
def scope(*, load_only=False):
    """Discard all cached work at the end of this Program item."""
    token = _CURRENT.set(_Entries(load_only=load_only))
    try:
        yield
    finally:
        _CURRENT.reset(token)


def _clone(value):
    """Copy ISL values without copying native pointers; retain the shared Context."""
    reducers = {
        cls: lambda value: (type(value), (str(value),))
        for cls in vars(isl).values()
        if isinstance(cls, type) and cls.__module__ == "isl"
    }
    reducers[isl.Context] = lambda value: (lambda: value, ())
    reducers[MappingProxyType] = lambda value: (MappingProxyType, (dict(value),))
    previous = {cls: copyreg.dispatch_table[cls] for cls in reducers if cls in copyreg.dispatch_table}
    try:
        copyreg.dispatch_table.update(reducers)
        return deepcopy(value, {id(dtype): dtype for dtype in expr.dtype_members().values()})
    finally:
        for cls in reducers:
            if cls in previous:
                copyreg.dispatch_table[cls] = previous[cls]
            else:
                copyreg.dispatch_table.pop(cls, None)


def reuse(key, compute, *, kind="result"):
    """Retain a private snapshot; callers never receive the retained object."""
    cache = _CURRENT.get()
    if cache is None or (cache.load_only and kind != "load"):
        return compute()
    key = key()
    if key in cache:
        return _clone(cache[key])
    result = compute()
    cache[key] = _clone(result)
    return result


def load_argument(uri):
    """Load a common-function argument, invalidating it when its authored file changes."""
    def key():
        path_text, separator, selector = uri.partition(":")
        path = Path(path_text).expanduser().resolve()
        content = path.read_bytes() if path.is_file() else None
        return "load", str(path), selector if separator else None, content

    return reuse(key, lambda: cli.load_authored_ir(uri), kind="load")
