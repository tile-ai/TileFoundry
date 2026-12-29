"""The ``jit`` entry: compile once per module text and options, then reuse."""

from __future__ import annotations

import hashlib
from pathlib import Path

from tilefoundry import inspection, runtime
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core

from .compilation import compile, normalize_to_module, resolve_options
from .options import Options


def canonical_module_text(mod: core.Module) -> str:
    """Print the whole compilation unit, including sibling and child definitions."""
    return inspection.as_script(mod)


def cache_key(mod: core.Module, options: Options) -> str:
    """The key of *mod* compiled with *options*."""
    sources = (getattr(ctx.function, "source_file", None) for ctx in valuation.collect_functions(mod).values())
    texts = (Path(source).read_text() for source in sources if source is not None)
    payload = "\0".join((canonical_module_text(mod), repr(options), *texts))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Jit:
    """Compile a ``hir.Function`` or ``Module`` once per module text and options.

    The cache key is the canonical module text and the ``repr`` of the options,
    which names every stage's option -- no Python object identity participates.
    """

    def __init__(self) -> None:
        self.cache: dict[str, runtime.Module] = {}

    def __call__(
        self,
        fn_or_mod,
        /,
        *,
        target=None,
        options: Options | None = None,
        **kwargs,
    ) -> "runtime.Module":
        """JIT-compile *fn_or_mod* to a ``runtime.Module``.

        A ``Module`` is the compilation unit; a Function becomes a context-free
        single-function Module, so execution context belongs to its owner Module.
        """
        if kwargs:
            bad = ", ".join(kwargs.keys())
            raise TypeError(
                f"tilefoundry.jit: unexpected keyword argument(s): {bad}. "
                f"Accepted parameters are: fn_or_mod, target, options."
            )

        if not isinstance(fn_or_mod, (core.Function, core.Module)):
            raise TypeError(
                f"tilefoundry.jit: expected Function or Module, got {type(fn_or_mod).__name__}"
            )

        mod = normalize_to_module(fn_or_mod)
        options = resolve_options("jit", mod, target, options)
        key = cache_key(mod, options)
        if key not in self.cache:
            self.cache[key] = compile(mod, options=options)
        return self.cache[key]

    def cache_clear(self) -> None:
        """Clear the jit cache (for testing)."""
        self.cache.clear()

    def cache_info(self) -> dict:
        """Return cache stats dict."""
        return {"size": len(self.cache)}


jit = Jit()

__all__ = ["jit"]
