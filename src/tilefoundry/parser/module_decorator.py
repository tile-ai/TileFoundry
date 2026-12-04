"""``@module`` decorator — collect a class body into an IR ``Module``."""

from __future__ import annotations

import inspect
import sys

from tilefoundry import target as tilefoundry_target
from tilefoundry import verifier
from tilefoundry.interfaces import typeinfer, valuation
from tilefoundry.ir import core, types

from .ast_pattern import child_slot, consume_module_context, create_module_context


class Undeclared:
    """Distinguish an omitted topology declaration from an explicit empty one.

    An explicit empty ``topologies`` declares a topology-free execution domain,
    while omitting it declares nothing and inherits from the owning Module. A
    plain ``None`` default cannot express both, because ``None`` is already the
    IR's encoding of "inherit". This applies to both declaration surfaces: the
    ``topologies=`` arguments of ``@module`` and standalone ``@func``.
    """

    def __repr__(self) -> str:
        return "UNDECLARED"


UNDECLARED = Undeclared()


def validate_topologies(topologies) -> tuple:
    if not isinstance(topologies, tuple) or not all(
        isinstance(topology, types.Topology) for topology in topologies
    ):
        raise TypeError(
            f"@module: topologies must be a tuple of Topology, got {topologies!r}"
        )
    return topologies


def validate_metadata(metadata) -> dict[str, str]:
    if not isinstance(metadata, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in metadata.items()
    ):
        raise TypeError("@module: metadata must be a dict of string keys and string values")
    return dict(metadata)


def collect_module(cls, *, entry, target, topologies, metadata) -> core.Module:
    """Collect the members of the class body *cls* into a ``Module``."""
    functions = []
    children = {}
    wrappers = {}
    methods = {}
    metadata = dict(metadata)
    for name, value in vars(cls).items():
        if name == "__call__":
            raise TypeError(
                f"@module {cls.__name__!r}: a class-body __call__ has no "
                f"effect -- Python resolves it on the type, not on the Module "
                f"instance this builds. Name the method `forward`, which "
                f"<module>(...) delegates to."
            )
        if name.startswith("__") and name.endswith("__"):
            continue
        if name == "vjp" and value is None:
            metadata["vjp"] = "none"
            continue
        if isinstance(value, (core.Module, core.ModuleList)):
            children[name] = child_slot(name, value, wrappers)
            continue
        if isinstance(value, (tuple, list)) and value and all(
            isinstance(m, core.Module) for m in value
        ):
            raise TypeError(
                f"@module {cls.__name__!r}: member {name!r} is a list/tuple of Modules; "
                "use ModuleList(definition, N) instead"
            )
        if isinstance(value, (core.Function, core.PrimFunction)):
            functions.append(value)
            continue
        if isinstance(value, types.Mesh):
            continue
        if inspect.isfunction(value):
            methods[name] = value
            continue
        raise TypeError(
            f"@module {cls.__name__!r}: member {name!r} is a "
            f"{type(value).__name__}, not an @func / @prim_func result, a "
            f"Module / ModuleList, a Mesh, or a plain function; a "
            f"@module class body may contain only these member kinds"
        )

    functions = [
        fn
        for fn in functions
        if not getattr(fn, "specializations", ())
        and not any(getattr(other, "reference_fn", None) is fn for other in functions)
    ]
    if not functions and not children and not methods:
        raise TypeError(
            f"@module {cls.__name__!r}: empty class body; a Module must "
            f"declare at least one @func / @prim_func, child Module, or "
            f"orchestration method"
        )
    names = [fn.name for fn in functions]
    if metadata.get("vjp") == "none" and "vjp" in names:
        raise ValueError(
            f"@module {cls.__name__!r}: cannot declare both `vjp = None` and `@func def vjp`"
        )
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(
            f"@module {cls.__name__!r}: duplicate function name(s) "
            f"{dupes} (a class-body alias of a DSL function is not allowed; "
            f"one name maps to one function)"
        )
    if entry is not None and entry not in names:
        raise ValueError(
            f"@module {cls.__name__!r}: entry {entry!r} names no "
            f"collected function (have {names})"
        )
    return core.Module(
        name=cls.__name__,
        functions=tuple(functions),
        entry=entry,
        children=children,
        target=target,
        topologies=topologies,
        metadata=metadata,
        methods=methods,
    )


def module(
    cls=None,
    *,
    entry: str | None = None,
    target=None,
    topologies=UNDECLARED,
    metadata=None,
):
    """Collect a class body into a ``Module``.

    Members may be DSL functions, child modules, ``vjp = None``, or orchestration
    methods. See [parser §3](docs/spec/parser.md#3-implementation-overview).
    ``entry`` names the default step; ``target`` and ``topologies`` declare the
    execution domain (omission inherits; ``topologies=()`` declares none); and
    ``metadata`` preserves string compiler markers.
    """
    if target is not None:
        tilefoundry_target.instance(target)
    declared_topologies = None if topologies is UNDECLARED else validate_topologies(topologies)
    metadata = {} if metadata is None else validate_metadata(metadata)
    if cls is not None:
        return collect_module(
            cls,
            entry=entry,
            target=target,
            topologies=declared_topologies,
            metadata=metadata,
        )
    owner_frame = sys._getframe(1)
    context = create_module_context(
        entry=entry,
        target=target,
        topologies=declared_topologies,
        metadata=metadata,
        owner_frame=owner_frame,
        source_filename=owner_frame.f_code.co_filename,
    )

    def wrap_with_context(cls_inner):
        try:
            result = context.finalize(cls_inner)
            for function in result.functions:
                if isinstance(function, core.Function):
                    typeinfer.infer_function(
                        function,
                        typeinfer.TypeInferContext(module=result, function=function),
                    )
                    verifier.verify_function(function, module=result)
                    if function.reference_fn is not None:
                        typeinfer.infer_function(
                            function.reference_fn,
                            typeinfer.TypeInferContext(
                                module=result, function=function.reference_fn
                            ),
                        )
                        verifier.verify_function(function.reference_fn, module=result)
                elif isinstance(function, core.PrimFunction):
                    verifier.verify_prim_function(function, ctx=valuation.Context(result, function))
            return result
        except Exception:
            consume_module_context(context)
            raise

    return wrap_with_context


__all__ = ["UNDECLARED", "module"]
