"""Build the compile-wide code-generation context before source emission."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from tilefoundry import target
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr, tir
from tilefoundry.target import cpu

from .options import Options
from .signature import CallableSignature, UnitIdSignature, tensor_signature_of, unit_id_params


def function_paths(module: core.Module, prefix: tuple[str, ...] = ()):
    """Root-relative paths for every declared function, using instance slot keys."""
    for ref, ctx in valuation.collect_functions(module).items():
        yield (*prefix, *ref.path, ref.name), ctx.function


def function_path(root: core.Module, fn) -> tuple[str, ...]:
    """Use definition call paths for prototypes and their specialization labels."""
    matches = []
    for path, function in function_paths(root):
        if function is fn:
            matches.append((root.name, *path))
        for index, variant in enumerate(function.variants or ()):
            if variant is fn:
                matches.append((root.name, *path, valuation.display_name(variant) or f"v{index}"))
    if len(matches) != 1:
        raise ValueError(f"codegen: function {fn.name!r} has no unique path in {root.name!r}")
    return matches[0]


def mangle(root: core.Module, fn) -> str:
    """Encode identifiers by length and decimal indices with a distinct I tag."""
    path = function_path(root, fn)
    for segment in path:
        if isinstance(segment, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", segment) is None:
            raise ValueError(f"codegen: invalid path segment {segment!r} in {'.'.join(map(str, path))!r}")
    return "tilefoundry_" + "".join(
        f"I{len(str(segment))}_{segment}" if isinstance(segment, int) else f"{len(segment)}{segment}"
        for segment in path
    )


def export_name(root: core.Module, fn) -> str:
    """The dotted TVM FFI registration name corresponding to a call path."""
    return ".".join(map(str, function_path(root, fn)))


@dataclass(frozen=True)
class FunctionSymbol:
    """Resolved IR identity and generated ABI names for one callable function."""

    function: core.PrimFunction | core.Function
    symbol: str
    export_name: str
    owner: core.Module
    target: target.Target
    params: tuple[expr.Var, ...]
    callable: CallableSignature | None


@dataclass(frozen=True)
class FunctionSymbolTable:
    """Separate IR and generated-name namespaces shared by every emitter."""

    by_function: Mapping[int, FunctionSymbol]


@dataclass(frozen=True)
class LaunchEdge:
    """A resolved host-to-device Launch and its launch geometry."""

    launch: core.Evaluate
    caller: core.PrimFunction
    callee: core.PrimFunction | core.Function
    grid_x: object
    block_x: object


@dataclass(frozen=True)
class EmissionGroup:
    owner: core.Module
    target: target.Target
    functions: tuple[core.PrimFunction | core.Function, ...]


@dataclass(frozen=True)
class Context:
    """Complete compile-wide resolution performed once before emission."""

    module: core.Module
    options: Options
    functions: tuple[core.PrimFunction | core.Function, ...]
    ownership: Mapping[int, core.Module]
    targets: Mapping[int, target.Target]
    symbols: FunctionSymbolTable
    launch_edges: tuple[LaunchEdge, ...]
    topology_domains: Mapping[int, valuation.Context]
    unit_ids: tuple[UnitIdSignature, ...]
    groups: tuple[EmissionGroup, ...]


def domains(root: core.Module):
    """Group definitions by their first call path's effective topology declaration."""
    rows = {}
    for ctx in valuation.collect_functions(root).values():
        key = (id(ctx.topologies), ctx.target)
        row = rows.setdefault(key, (ctx, []))
        row[1].append(ctx.function)
    return tuple((ctx, tuple(functions)) for ctx, functions in rows.values())


def hir_domains(root: core.Module):
    """Coalesce first-call-path contexts with equal effective hierarchy."""
    rows = []
    for ctx, functions in domains(root):
        row = next((row for row in rows if row[0].topologies == ctx.topologies and row[0].target == ctx.target), None)
        if row is None:
            rows.append((ctx, list(functions)))
        else:
            row[1].extend(functions)
    return tuple((ctx, tuple(functions)) for ctx, functions in rows)


def product_of(values: tuple[object, ...]) -> object:
    result: object = 1
    for value in values:
        if value is None:
            raise ValueError(
                "codegen: topology extent cannot be None; use a DimVar-backed "
                "CPU-computable launch expression"
            )
        result = result * value
    return result


def launch_extents(ctx: valuation.Context) -> tuple[object, object]:
    """Derive one-dimensional grid/block extents from declared topologies."""
    ctas = tuple(
        topology.size for topology in ctx.topologies if topology.name == "cta"
    )
    threads = tuple(
        topology.size for topology in ctx.topologies if topology.name == "thread"
    )
    return product_of(ctas), product_of(threads)


def launch_statements(function: core.PrimFunction | core.Function) -> tuple[core.Evaluate, ...]:
    body = function.body
    if not isinstance(body, core.Sequential):
        return ()
    return tuple(
        stmt
        for stmt in body.body
        if isinstance(stmt, core.Evaluate) and isinstance(stmt.callable, tir.launch.Launch)
    )


def build_context(
    module: core.Module, options: Options = Options()
) -> Context:
    """Resolve functions, symbols, Launch edges, domains, and groups once.

    An HIR function enters codegen only as the callee a Launch names, and takes
    the arguments that Launch binds; Python wraps any other one.
    """
    functions = tuple(ctx.function for ctx in valuation.collect_functions(module).values())
    for function in functions:
        if isinstance(function, core.Function) and options.emit != "skeleton":
            raise ValueError(
                f"codegen: HIR function {export_name(module, function)!r} requires "
                'emit="skeleton" or lowering to TIR first'
            )
    selected = tuple((path, ctx.function) for path, ctx in valuation.collect_functions(module).items() if isinstance(ctx.function, core.Function))
    contexts = {
        id(each): (path, ctx)
        for path, ctx in valuation.collect_functions(module).items()
        for each in (ctx.function, *ctx.function.variants)
    }
    launched = {
        id(
            core.resolve(contexts[id(caller)][1].module, stmt.args[0])[1]
        ): stmt.args[7:]
        for caller in functions
        for stmt in launch_statements(caller)
    }
    launch_args = {
        id(each): launched[id(function)]
        for _, function in selected
        if id(function) in launched
        for each in (function, *function.variants)
    }
    functions = tuple(
        function
        for function in functions
        if not isinstance(function, core.Function) or id(function) in launch_args
    )
    expanded_list: list[core.PrimFunction] = []
    seen_expanded: set[int] = set()
    for function in functions:
        for variant in function.variants or (function,):
            if id(variant) not in seen_expanded:
                seen_expanded.add(id(variant))
                expanded_list.append(variant)
    expanded = tuple(expanded_list)
    identities = {id(fn): fn for fn in (*functions, *expanded)}
    ownership: dict[int, core.Module] = {}
    targets: dict[int, target.Target] = {}
    for function in identities.values():
        _, ctx = contexts[id(function)]
        owner = ctx.module
        tgt = function.target if isinstance(function, core.PrimFunction) else ctx.target
        if tgt is None:
            raise ValueError(f"codegen: function {function.name!r} has no resolved Target")
        ownership[id(function)] = owner
        targets[id(function)] = tgt

    device_targets = tuple(
        dict.fromkeys(
            targets[id(function)]
            for function in identities.values()
            if not isinstance(targets[id(function)], cpu.Target)
        )
    )
    if len(device_targets) != 1:
        raise ValueError(f"codegen: expected one device Target, found {len(device_targets)}")
    unit_ids = unit_id_params(module, device_targets[0])
    by_function: dict[int, FunctionSymbol] = {}
    device_functions = tuple(
        fn for fn in identities.values() if not isinstance(targets[id(fn)], cpu.Target)
    )
    cpu_functions = tuple(
        fn for fn in identities.values() if isinstance(targets[id(fn)], cpu.Target)
    )
    for function in (*device_functions, *cpu_functions):
        launches = launch_statements(function)
        launched = (
            by_function.get(id(core.resolve(ownership[id(function)], launches[0].args[0])[1]))
            if len(launches) == 1 else None
        )
        if launched is not None and isinstance(launched.function, core.Function):
            mangled = launched.symbol
            registered_name = launched.export_name
        else:
            mangled = mangle(module, function)
            registered_name = export_name(module, function)
        params = launch_args[id(function)] if isinstance(function, core.Function) else function.params
        signature = None
        if isinstance(function, core.PrimFunction) and isinstance(targets[id(function)], cpu.Target):
            signature = CallableSignature(
                name=mangled,
                params=tuple(tensor_signature_of(param) for param in params),
                output_count=function.output_count,
                leading=unit_ids,
            )
        symbol = FunctionSymbol(
            function=function,
            symbol=mangled,
            export_name=registered_name,
            owner=ownership[id(function)],
            target=targets[id(function)],
            params=params,
            callable=signature,
        )
        by_function[id(function)] = symbol

    table = FunctionSymbolTable(
        MappingProxyType(by_function),
    )
    edges: list[LaunchEdge] = []
    for caller in functions:
        for stmt in launch_statements(caller):
            callee = core.resolve(contexts[id(caller)][1].module, stmt.args[0])[1]
            grid_x, block_x = launch_extents(contexts[id(callee)][1])
            edges.append(
                LaunchEdge(
                    stmt,
                    caller,
                    callee,
                    grid_x,
                    block_x,
                )
            )

    domain_rows = tuple(
        (ctx, tuple(function for function in owned if id(function) in identities))
        for ctx, owned in (
            hir_domains(module)
            if any(isinstance(fn, core.Function) for fn in functions)
            else domains(module)
        )
    )
    topology_domains = {id(function): ctx for ctx, owned in domain_rows for function in owned}
    groups: list[EmissionGroup] = []
    for ctx, owned in domain_rows:
        by_target: dict[target.Target, list[core.PrimFunction]] = {}
        for function in owned:
            by_target.setdefault(targets[id(function)], []).append(function)
        for tgt, grouped in by_target.items():
            if not isinstance(tgt, cpu.Target) and not any(
                edge.callee in grouped for edge in edges
            ):
                missing = ", ".join(function.name for function in grouped)
                raise ValueError(f"codegen: no Launch states geometry for {missing}")
            groups.append(EmissionGroup(ctx.module, tgt, tuple(grouped)))

    return Context(
        module=module,
        options=options,
        functions=functions,
        ownership=MappingProxyType(ownership),
        targets=MappingProxyType(targets),
        symbols=table,
        launch_edges=tuple(edges),
        topology_domains=MappingProxyType(topology_domains),
        unit_ids=unit_ids,
        groups=tuple(groups),
    )


__all__ = [
    "Context",
    "EmissionGroup",
    "FunctionSymbol",
    "FunctionSymbolTable",
    "LaunchEdge",
    "build_context",
    "function_path",
    "mangle",
    "export_name",
]
