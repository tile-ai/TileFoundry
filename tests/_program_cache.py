"""Reuse deterministic work within one program while returning isolated IR graphs."""

import copyreg
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from types import MappingProxyType

import isl

from tilefoundry.ir import expr

_CURRENT = ContextVar("program_results", default=None)


@contextmanager
def scope():
    """Discard all cached work at the end of this Program item."""
    token = _CURRENT.set({})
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


def reuse(key, compute, *, read=True):
    """Retain an isolated snapshot; read=False refreshes it without reusing old work."""
    cache = _CURRENT.get()
    if cache is None:
        return compute()
    key = key()
    if read and key in cache:
        return _clone(cache[key])
    result = compute()
    cache[key] = _clone(result)
    return result
