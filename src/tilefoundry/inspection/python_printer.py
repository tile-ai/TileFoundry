"""Canonical Python DSL printer for HIR Functions.

Converts a ``hir.Function`` to executable Python source using the
``@func`` DSL. Shard layout sugar names only explicit mesh-scope bindings;
otherwise the verbose ``ShardLayout(...)`` form is used.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial

from tilefoundry import services, utils
from tilefoundry.interfaces import valuation
from tilefoundry.ir import clause, core, dim, expr, types
from tilefoundry.ir import utils as ir_utils
from tilefoundry.ir.expr import op_registry
from tilefoundry.ir.hir import tensor

from .print_context import HirPrintContext, MeshBinding, identifier, with_dim_names
from .printer_base import INDENT, LINE_LENGTH, PARTS, PythonPrinter, call_head
from .tir_printer import TirPrinter, function_bindings, function_block, tir_function_to_python


class HirPrinter(PythonPrinter):
    """Canonical HIR expression, type, and function printer."""

    def __init__(self) -> None:
        super().__init__()
        self.names: dict[int, str] = {}
        self.definitions: dict[int, HirPrinter] = {}
        self.function: core.Function | None = None
        self.statements: dict[int, PrintedStatement] = {}
        self.param_alias: dict[int, expr.Expr] = {}
        self.moved_window = lambda start, size, stride: None
        self.slice_arithmetic_indices = lambda call: ()
        self.in_slice_arithmetic = False

    def print(self, value, ctx=None, indent: str = "", *, options=None) -> str:
        """A whole HIR function under *options*; any other value as ``PythonPrinter`` does."""
        if isinstance(value, core.SSAValue):
            text = self.print(value.expr, ctx, indent)
            owner = self.definitions.get(id(value.expr))
            if owner is not None and (statement := owner.statements.get(id(value.expr))) is not None:
                if tuple(owner.names.values()).count(owner.names[id(value.expr)]) > 1:
                    text += f":{statement.line}"
            return text if len(ir_utils.leaves_of(value.expr.type)) == 1 else f"{text}[{value.index}]"
        if isinstance(value, core.Function):
            return self.render(value, options=options).source
        if isinstance(value, expr.Expr) and id(value) in self.definitions:
            owner = self.definitions[id(value)]
            text = owner.reference(value, ctx)
            return text if owner.function is self.function else f"{owner.function.name}::{text}"
        return super().print(value, ctx, indent)

    def render(self, fn: core.Function, *, options=None, target=None, module=None) -> PythonRendering:
        if options is not None and options.comment_metadata_types:
            render_hir_function(fn, printer=self, target=target, module=module)
        return render_hir_function(fn, options=options, printer=self, target=target, module=module)

    def bind_def(
        self,
        names: dict[int, str],
        param_alias: dict[int, expr.Expr],
        moved_window,
        slice_indices,
    ) -> None:
        """Install the value-naming environment for one function definition."""
        self.names = names
        self.param_alias = param_alias
        self.moved_window = moved_window
        self.slice_arithmetic_indices = slice_indices

    def define(self, printer: HirPrinter, fn: core.Function, names: dict[int, str]) -> None:
        """Record *printer* as the owner of *fn* and of every value named in *names*."""
        self.definitions[id(fn)] = printer
        self.definitions.update({identity: printer for identity in names})

    def share(self, fn: core.Function, shared: HirPrinter) -> None:
        """Print *fn* while reading and recording definitions through *shared*."""
        self.function = fn
        self.definitions = shared.definitions
        self.statements = shared.statements

    def definition_printer(self, node) -> HirPrinter:
        """The printer that rendered the definition holding *node*."""
        return self.definitions[id(node)]

    def add_statements(self, statements: dict[int, PrintedStatement]) -> None:
        """Record the Call statements a rendering located."""
        self.statements.update(statements)

    def tuple_reference(self, elements, ctx=None) -> str:
        inner = ", ".join(
            self.print(element.value, ctx) if isinstance(element, expr.Constant) else self.reference(element, ctx)
            for element in elements
        )
        return f"({inner}{',' if len(elements) == 1 else ''})"

    def visit_Var(self, value: expr.Var, ctx=None) -> str:
        """The one name of a Var, wherever it is printed: a capture by what it captures."""
        if id(value) in self.param_alias:
            return self.reference(self.param_alias[id(value)], ctx)
        return self.names.get(id(value)) or expr.binding_name(value) or value.name

    def reference(self, node: expr.Expr, ctx=None) -> str:
        """Return the binding that denotes one value in the current definition."""
        if isinstance(node, expr.Var):
            return self.visit_Var(node, ctx)
        if isinstance(node, expr.Tuple):
            return self.tuple_reference(node.elements, ctx)
        projection = region_projection(node)
        if isinstance(projection, core.LoopRegion):
            return self.reference(projection.params[projection_index(node)], ctx)
        if isinstance(node, core.LoopRegion):
            carried = tuple(
                self.reference(carry, ctx) for carry in node.params[: len(node.yield_values)]
            )
            return carried[0] if len(carried) == 1 else "(" + ", ".join(carried) + ")"
        if isinstance(projection, core.MeshRegion):
            return self.reference(projection.body.elements[projection_index(node)], ctx)
        if isinstance(node, core.MeshRegion):
            return self.reference(node.body, ctx)
        return self.names.get(id(node)) or expr.binding_name(node) or self.visit(node, ctx)

    def tuple_get_item_text(self, node: expr.Call, ctx=None) -> str:
        if region_projection(node) is not None:
            return self.reference(node, ctx)
        held, index = node.args
        return f"{self.reference(held)}[{self.visit(index, ctx)}]"

    def dim_entry(self, value, ctx=None, *, nested: bool = False) -> str:
        if (
            self.in_slice_arithmetic
            and isinstance(value, expr.Call)
            and not isinstance(value.target, dim.MeshCoord)
            and not expr.is_dim_op_call(value)
        ):
            return self.reference(value, ctx)
        return super().dim_entry(value, ctx, nested=nested)

    def slice_arithmetic_text(self, start, ctx) -> str:
        self.in_slice_arithmetic = True
        try:
            return self.visit(start, ctx)
        finally:
            self.in_slice_arithmetic = False

    def slice_start(self, start, size, stride) -> str:
        moved = self.moved_window(start, size, stride)
        if moved is None:
            return repr(start.value) if isinstance(start, expr.Constant) else self.reference(start)
        window, offset, scale = moved
        name = self.reference(window)
        if scale is not None:
            name = f"{name} * {scale}"
        return moved_window_ref(name, offset)

    def visit_program_call(self, node: expr.Call, ctx=None) -> str:
        """Render one HIR call after expression-level dispatch selected it."""
        target = node.target
        if isinstance(target, core.FunctionRef):
            head = call_head(target, target.indices(node.args), lambda index: self.visit(index, ctx))
            return f"{head}({', '.join(self.reference(arg) for arg in target.arguments(node.args))})"
        if isinstance(target, tensor.Slice):
            starts = node.args[1]
            if not isinstance(starts, expr.Tuple):
                raise ValueError("canonical_source: Slice starts must be a Tuple")
            arithmetic_indices = self.slice_arithmetic_indices(node)
            indexers: list[str] = []
            runtime_starts = False
            for axis, (start, size, stride) in enumerate(
                zip(starts.elements, target.sizes, target.strides)
            ):
                if self.moved_window(start, size, stride) is not None:
                    indexers.append(self.slice_start(start, size, stride))
                    continue
                extent = node.args[0].type.shape[axis]
                if isinstance(start, expr.Constant) and start.value == 0 and size == extent and stride == 1:
                    indexers.append(":")
                    continue
                if arithmetic_indices and not isinstance(start, expr.Constant):
                    begin = (
                        self.slice_arithmetic_text(start, ctx)
                        if axis in arithmetic_indices else self.reference(start, ctx)
                    )
                    stop = f"({begin}) + {size * stride}"
                    indexers.append(f"{begin}:{stop}" if stride == 1 else f"{begin}:{stop}:{stride}")
                    continue
                if not (
                    isinstance(start, expr.Constant)
                    and isinstance(start.value, int)
                    and isinstance(size, int)
                    and isinstance(stride, int)
                ):
                    runtime_starts = True
                    break
                begin = int(start.value)
                stop = begin + size * stride
                indexers.append(f"{begin}:{stop}" if stride == 1 else f"{begin}:{stop}:{stride}")
            if runtime_starts:
                start_refs = ", ".join(
                    self.slice_start(start, size, stride)
                    for start, size, stride in zip(starts.elements, target.sizes, target.strides)
                )
                if len(starts.elements) == 1:
                    start_refs += ","
                return (
                    f"tf.slice({self.reference(node.args[0])}, ({start_refs}), "
                    f"sizes={attr_tuple_str(target.sizes, self, ctx)}, "
                    f"strides={attr_tuple_str(target.strides, self, ctx)})"
                )
            return f"{self.reference(node.args[0])}[{', '.join(indexers)}]"

        registered_name = expr.get_registered_name(target)
        dialect, *path, name = registered_name.split(".")
        selected = op_registry.lookup(dialect, tuple(path), name)
        suppressed = frozenset(selected.fixed_attrs)
        attrs = self.op_attributes(
            target,
            ctx,
            self.type_indent + INDENT,
            suppressed=suppressed,
            storage=getattr(node.type, "storage", None),
        )
        schema = expr.schema_of(type(target))
        inputs = tuple(param for param in schema.signature if param.kind == "input") if schema else ()
        arguments = (
            [self.tuple_reference(node.args, ctx)]
            if len(inputs) == 1 and expr.variadic_item_annotation(inputs[0]) is not None
            else [self.reference(arg) for arg in node.args]
        )
        return f"{registered_name}({', '.join([*arguments, *attrs])})"


@dataclass(frozen=True)
class PythonPrintOptions:
    """Optional non-canonical annotations for inspection output."""

    show_types: bool = False
    comment_metadata_types: tuple[type[expr.IRMetadata], ...] = ()
    comment_opt_in: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PrintedStatement:
    """The left-hand side and physical start line of an emitted value definition."""

    value: str
    line: int


@dataclass(frozen=True)
class PythonRendering:
    """Rendered source and the Call statements produced in that same pass."""

    source: str
    statements: dict[int, PrintedStatement]


def physical_line_count(lines: list[str]) -> int:
    return sum(line.count("\n") + 1 for line in lines)


def compact_type(ty: object, printer: PythonPrinter, ctx) -> str:
    """One physical-line, DSL-shaped type annotation for inspection output."""
    if isinstance(ty, (types.TensorType, types.TupleType, types.ObjectType)):
        with printer.type_surface():
            rendered = printer.visit(ty, ctx)
        return " ".join(rendered.split())
    return repr(ty)


def metadata_comments(node: expr.Expr, options: PythonPrintOptions, printer: PythonPrinter, ctx) -> str:
    """Return same-line annotations for one printed statement.

    Omit the binding because the left-hand side already carries its emitted name
    and importing recovers it there. Emit types as annotation fragments without
    a redundant ``type=`` key.

    Part zero is the value's own type, which carries no key: it is not a
    measurement of the value, it is the value, and it is DSL text that can be
    pasted back. Every later part is what a record measured, and ``PARTS`` is
    the boundary between those two languages.
    """
    comments: list[str] = []
    if options.show_types and not isinstance(node, (core.LoopRegion, core.MeshRegion)):
        comments.append(compact_type(node.type, printer, ctx))
    for metadata_type in options.comment_metadata_types:
        metadata = expr.get_metadata(node, metadata_type)
        if metadata is None:
            continue
        comment = printer.comment(metadata, opt_in=options.comment_opt_in)
        if comment is not None:
            comments.append(comment)
    return f"  # {PARTS.join(comments)}" if comments else ""


def moved_window_ref(name: str, offset: int) -> str:
    """A tile-window indexer, carrying the compile-time offset that moves it."""
    if offset == 0:
        return name
    return f"{name} + {offset}" if offset > 0 else f"{name} - {-offset}"


def attr_tuple_str(value: tuple, printer: PythonPrinter, ctx) -> str:
    """Render an attribute's tuple value as a Python tuple literal.

    A shape-valued attribute -- `new_shape`, a tile's extents -- can hold a
    `DimVar` or dim arithmetic, and the tuple's own `str` would render those as
    dataclass reprs. Printing them the way the annotations do keeps one program
    described one way, and keeps the printed source importable: the declaration
    the header emits binds the name, not the repr.
    """
    rendered = tuple(
        printer.visit(entry, ctx) if is_dim_entry(entry) else repr(entry) for entry in value
    )
    if len(rendered) == 1:
        return f"({rendered[0]},)"
    return "(" + ", ".join(rendered) + ")"


def is_dim_entry(entry: object) -> bool:
    """Whether *entry* is a dimension rather than a plain attribute value."""
    return isinstance(entry, (expr.DimVar, expr.Var, expr.Constant, expr.Call))


def sanitize_name(name: str) -> str:
    """Make a Python-safe identifier from a loc string."""
    safe = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    if safe and safe[0].isdigit():
        safe = "_" + safe
    return safe or "v"


def constraint_value_str(value: object) -> str:
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", value):
        return value
    return repr(value)


def layout_constraint_str(constraint: clause.Layout, printer: PythonPrinter, ctx: HirPrintContext) -> str:
    split_bindings = {
        attr.axis: (topology, attr)
        for topology, attr in constraint.bindings
        if isinstance(attr, types.Split)
    }
    dims: list[str] = []
    for index, extent in enumerate(constraint.layout.shape):
        text = "_" if clause.is_layout_wildcard(extent) else printer.dim_entry(extent, ctx)
        if index in split_bindings:
            topology, _ = split_bindings[index]
            text = f"{text} @ {constraint_value_str(topology)}"
        dims.append(text)
    dims_str = "(" + ", ".join(dims) + ("," if len(dims) == 1 else "") + ")"
    bindings = [
        (topology, attr) for topology, attr in constraint.bindings if not isinstance(attr, types.Split)
    ]
    if not bindings:
        return dims_str
    binding_str = []
    for topology, attr in bindings:
        if isinstance(attr, types.Broadcast):
            binding_str.append(f"{constraint_value_str(topology)} @ B()")
        elif isinstance(attr, types.Partial):
            binding_str.append(f"{constraint_value_str(topology)} @ {printer.visit(attr, ctx)}")
        else:
            raise TypeError(f"unsupported layout binding {type(attr).__name__}")
    return f"{dims_str} @ {{{', '.join(binding_str)}}}"


def where_str(metadata: clause.WhereMetadata, printer: PythonPrinter, ctx: HirPrintContext, bound) -> str:
    """The ``where(...)`` of one value; *ctx* or *bound* names the mesh in it."""
    fields: list[str] = []
    for item in metadata.constraints:
        if isinstance(item, clause.Layout):
            fields.append(f"layout={layout_constraint_str(item, printer, ctx)}")
        elif isinstance(item, clause.Mesh):
            local = (binding.name for binding in bound if binding.mesh == item.mesh)
            fields.append(f"mesh={ctx.mesh_alias(item.mesh) or next(local)}")
        elif isinstance(item, clause.Storage):
            fields.append(f'storage="{item.storage.name.lower()}"')
    return "where(" + ", ".join(fields) + ")"


def authored_names(functions) -> set[str]:
    """The names *functions* state for themselves, their callees, parameters and values."""
    found: set[str] = set()
    for fn in functions:
        found.add(identifier(fn.name))
        for definition in (fn, *fn.variants):
            if isinstance(fn, core.PrimFunction):
                found.update(binding.name for binding in function_bindings(definition))
                continue
            values = [*definition.params, *iter_exprs(definition.body)]
            values.extend(
                param for value in values if isinstance(value, (core.LoopRegion, core.MeshRegion))
                for param in value.params
            )
            for value in values:
                if isinstance(value, expr.Call) and isinstance(value.target, core.FunctionRef):
                    found.add(str((*value.target.path, value.target.name)[0]))
                if name := value.name if isinstance(value, expr.Var) else expr.binding_name(value):
                    found.add(sanitize_name(name))
    return found


def iter_exprs(root: expr.Expr | None, seen: set[int] | None = None) -> Iterator[expr.Expr]:
    """Iter exprs.

    Post-order traversal of *root* and its descendants via
    ``tilefoundry.ir.core.visitor.expr_children`` (which, unlike the hand-rolled
    walkers this replaces, descends into ``LoopRegion``). Each node is
    yielded exactly once by object identity; *seen* lets callers share dedup
    state across repeated calls (e.g. one per function param).
    """
    if root is None:
        return
    if seen is None:
        seen = set()
    key = id(root)
    if key in seen:
        return
    seen.add(key)
    for child in core.expr_children(root):
        yield from iter_exprs(child, seen)
    yield root


def statement_order(root: expr.Expr | None, seen: set[int]) -> tuple[list[expr.Expr], dict[int, int]]:
    """The values of ``iter_exprs`` in print order, and the position where each loop body starts."""
    order: list[expr.Expr] = []
    entries: dict[int, int] = {}

    def visit(node: expr.Expr) -> None:
        if id(node) in seen:
            return
        if isinstance(node, core.LoopRegion):
            for arg in node.args:
                visit(arg)
            entries[id(node)] = len(order)
        seen.add(id(node))
        for child in core.expr_children(node):
            visit(child)
        order.append(node)

    if root is not None:
        visit(root)
    return order, entries


def live_ranges(order, entries, result, param_alias, inlined) -> dict[int, list[tuple[float, float]]]:
    """Where the name of each value holds it: from its definition to its last read in *order*.

    The name of a loop carry holds two values: the parameter in the body and the
    result after the loop. Between them, the body may use the name again. A loop
    reads its captures until it ends, and a value that prints in place is read
    where its reader prints.
    """
    last: dict[int, float] = defaultdict(lambda: -1)
    results: dict[int, float] = defaultdict(lambda: -1)

    def read(node: expr.Expr, at: float) -> None:
        last[id(node)] = max(last[id(node)], at)

    if result is not None:
        read(result, len(order))
    positions = {id(node): position for position, node in enumerate(order)}
    for node in reversed(order):
        at, read_at = positions[id(node)], last[id(node)]
        projection = region_projection(node)
        if isinstance(projection, core.LoopRegion):
            carry = id(projection.params[projection_index(node)])
            results[carry] = max(results[carry], read_at)
        elif projection is not None:
            read(projection.body.elements[projection_index(node)], max(positions[id(projection)], read_at))
        elif isinstance(node, core.LoopRegion):
            for carry, init, value in node.carries():
                results[id(carry)] = max(results[id(carry)], read_at)
                read(init, entries[id(node)] - 0.5)
                read(value, at)
            for _, captured in node.captures():
                read(captured, at)
            read(node.body, at)
        elif isinstance(node, core.MeshRegion):
            read(node.body, max(at, read_at))
        elif id(node) in param_alias:
            read(param_alias[id(node)], read_at)
        else:
            in_place = isinstance(node, expr.Tuple) or id(node) in inlined
            for child in core.expr_children(node):
                read(child, read_at if in_place else at)

    ranges = {}
    for node in order:
        start = -1 if isinstance(node, expr.Var) else positions[id(node)]
        unnamed = (
            id(node) in param_alias or isinstance(node, (core.LoopRegion, core.MeshRegion))
            or region_projection(node) is not None
        )
        ranges[id(node)] = [] if unnamed else [(start, last[id(node)])]
    for node in order:
        if isinstance(node, core.LoopRegion):
            start = entries[id(node)] - 0.5
            ranges[id(node.induction_var)] = [(start, positions[id(node)])]
            for carry, _, _ in node.carries():
                ranges[id(carry)] = [
                    (start, last[id(carry)]), (positions[id(node)], results[id(carry)])
                ]
    return {
        key: [(start, max(end, start + 0.5)) for start, end in spans] for key, spans in ranges.items()
    }


def disjoint(spans, others) -> bool:
    """Whether no range of *spans* overlaps a range of *others*."""
    return all(start >= end2 or start2 >= end for start, end in spans for start2, end2 in others)


def region_projection(node: expr.Expr) -> core.LoopRegion | core.MeshRegion | None:
    """Return the region projected by a constant-index ``TupleGetItem``."""
    if not (
        isinstance(node, expr.Call)
        and isinstance(node.target, tensor.TupleGetItem)
        and len(node.args) == 2
        and isinstance(node.args[1], expr.Constant)
        and isinstance(node.args[1].value, int)
    ):
        return None
    region = node.args[0]
    if isinstance(region, core.LoopRegion) and len(region.yield_values) > 1:
        return region
    if isinstance(region, core.MeshRegion) and isinstance(region.body, expr.Tuple):
        return region
    return None


def projection_index(node: expr.Call) -> int:
    """The literal field selected by a region projection."""
    index = node.args[1]
    assert isinstance(index, expr.Constant) and isinstance(index.value, int)
    return index.value


def slice_arithmetic_definitions(order, slice_indices) -> set[int]:
    """Omit arithmetic definitions whose only uses are rendered in slice bounds."""
    uses = Counter(id(child) for node in order for child in core.expr_children(node))
    starts = {}
    for node in order:
        if (
            isinstance(node, expr.Call)
            and isinstance(node.target, tensor.Slice)
            and isinstance(node.args[1], expr.Tuple)
        ):
            for axis in slice_indices(node):
                starts[id(node.args[1]), axis] = node.args[1].elements[axis]
    pending = list(starts.values())
    inlined = set()
    while pending:
        node = pending.pop()
        key = id(node)
        uses[key] -= 1
        if uses[key] or not (
            isinstance(node, expr.Constant) or expr.is_dim_op_call(node)
        ):
            continue
        inlined.add(key)
        pending.extend(core.expr_children(node))
    return inlined


def capture_root(value, param_alias):
    while id(value) in param_alias:
        value = param_alias[id(value)]
    return value


def in_slice_bound(value, param_alias, tile_window_steps):
    if isinstance(value, expr.Var):
        return id(capture_root(value, param_alias)) not in tile_window_steps
    if expr.is_dim_op_call(value):
        return all(in_slice_bound(operand, param_alias, tile_window_steps) for operand in value.args)
    return isinstance(value, expr.Constant) or (
        isinstance(value, expr.Call)
        and isinstance(value.type, types.TensorType)
        and value.type.shape == ()
        and isinstance(value.type.dtype, expr.IntegerDType)
    )


def slice_arithmetic_indices(call, *, moved_window, param_alias, tile_window_steps):
    """Keep arithmetic in slice bounds when every axis has a valid index form."""
    if not all(isinstance(value, int) for value in (*call.target.sizes, *call.target.strides)):
        return ()
    arithmetic = []
    for axis, (start, size, stride) in enumerate(
        zip(call.args[1].elements, call.target.sizes, call.target.strides, strict=True)
    ):
        if moved_window(start, size, stride) is not None:
            continue
        if not in_slice_bound(start, param_alias, tile_window_steps):
            return ()
        if expr.is_dim_op_call(start):
            arithmetic.append(axis)
    return tuple(arithmetic)


def window_base(start, stride, param_alias):
    """Recognize an induction window, optionally scaled and shifted by integers."""
    if (value := expr.static_dim_value(start)) is not None:
        return None, value, None
    window, offset = capture_root(start, param_alias), 0
    while isinstance(window, expr.Call) and isinstance(window.target, (expr.DimAdd, expr.DimSub)):
        left, right = window.args
        shift = expr.static_dim_value(services.normalize_dim(capture_root(right, param_alias)))
        if shift is None:
            shift = expr.static_dim_value(services.normalize_dim(capture_root(left, param_alias)))
            if shift is None or not isinstance(window.target, expr.DimAdd):
                break
            left = right
        offset += shift if isinstance(window.target, expr.DimAdd) else -shift
        window = capture_root(left, param_alias)
    if isinstance(window, expr.Var) and stride == 1:
        return window, offset, None
    if isinstance(window, expr.Call) and isinstance(window.target, expr.DimMul):
        for value, coefficient in (window.args, window.args[::-1]):
            root = capture_root(value, param_alias)
            scale = expr.static_dim_value(capture_root(coefficient, param_alias))
            if isinstance(root, expr.Var) and scale is not None and scale == stride:
                return root, offset, scale
    return None


def emit_def(
    fn: core.Function,
    def_name: str,
    ctx: HirPrintContext,
    indent: str,
    options: PythonPrintOptions,
    *,
    line_offset: int = 0,
    statements: dict[int, PrintedStatement] | None = None,
) -> list[str]:
    """Render one function ``def`` block: signature + body (or ``pass`` for a prototype).

    Render one function ``def`` block: signature + body (or ``pass`` for a
    prototype). The caller prepends the decorator line(s). Each call builds its
    own SSA name scope, so a base and its variants do not share names.
    """
    lines: list[str] = []
    printer = HirPrinter()

    names: dict[int, str] = {}

    seen: set[int] = set()
    order, entries = statement_order(fn.body, seen)
    for p in fn.params:
        order.extend(iter_exprs(p, seen))
    region_types = (core.LoopRegion, core.MeshRegion)
    for scope in tuple(node for node in order if isinstance(node, region_types)):
        for param in scope.params:
            order.extend(iter_exprs(param, seen))
    param_alias = {
        id(param): arg
        for scope in tuple(node for node in order if isinstance(node, region_types))
        for param, arg in scope.captures()
    }

    op_names_set: set[str] = set()
    for node2 in order:
        if isinstance(node2, expr.Call):
            target = node2.target
            if isinstance(target, core.FunctionRef) and target.name is not None:
                op_names_set.add(target.name)
            elif isinstance(target, expr.Op) and not expr.is_dim_op_call(node2):
                op_names_set.add(expr.get_registered_name(target).split(".")[-1])

    forced_names: dict[int, str] = {}
    tile_window_steps: dict[int, object] = {}
    collapsed_slice_ids = {
        id(node.args[0])
        for node in order
        if isinstance(node, expr.Call)
        and isinstance(node.target, tensor.Reshape)
        and len(node.args) == 1
        and isinstance(node.args[0], expr.Call)
        and isinstance(node.args[0].target, tensor.Slice)
        and isinstance(node.args[0].type, types.TensorType)
        and isinstance(node.type, types.TensorType)
        and len(node.type.shape) < len(node.args[0].type.shape)
    }

    grid_internal_ids: set[int] = set()
    enclosing_meshes: dict[int, list[types.Mesh]] = {}
    nested_grid_ids: set[int] = set()
    for node2 in order:
        if not isinstance(node2, core.LoopRegion):
            continue
        if any(
            isinstance(candidate, expr.Call)
            and isinstance(candidate.target, tensor.Slice)
            and id(candidate) not in collapsed_slice_ids
            and len(candidate.args) == 2
            and isinstance(candidate.args[1], expr.Tuple)
            and any(
                (window := window_base(start, stride, param_alias)) is not None
                and window[0] is node2.induction_var
                and size == node2.step
                for start, size, stride in zip(
                    candidate.args[1].elements,
                    candidate.target.sizes,
                    candidate.target.strides,
                )
            )
            for candidate in order
        ):
            tile_window_steps[id(node2.induction_var)] = node2.step
        for carry, _, _ in node2.carries():
            forced_names[id(carry)] = sanitize_name(carry.name)
        for _ in iter_exprs(node2.body, grid_internal_ids):
            pass
        for value in node2.yield_values:
            for _ in iter_exprs(value, grid_internal_ids):
                pass
        for nested in iter_exprs(node2.body, set()):
            if isinstance(nested, core.LoopRegion) and nested is not node2:
                nested_grid_ids.add(id(nested))
        for value in node2.yield_values:
            for nested in iter_exprs(value, set()):
                if isinstance(nested, core.LoopRegion) and nested is not node2:
                    nested_grid_ids.add(id(nested))

    root_grid_init_ids: set[int] = set()
    for node2 in order:
        if not isinstance(node2, core.LoopRegion) or id(node2) in nested_grid_ids:
            continue
        for init in node2.args:
            pending = [init]
            while pending:
                value = pending.pop()
                if id(value) in root_grid_init_ids:
                    continue
                root_grid_init_ids.add(id(value))
                pending.extend(value.args if isinstance(value, region_types) else core.expr_children(value))
    grid_internal_ids.difference_update(root_grid_init_ids)

    for node2 in order:
        if isinstance(node2, core.MeshRegion):
            for inner in iter_exprs(node2.body, set()):
                enclosing_meshes.setdefault(id(inner), []).append(node2.mesh)

    def moved_window(start, size, stride):
        """The tile window and offset *start* moves it by, else ``None``."""
        window = window_base(start, stride, param_alias)
        if window is not None and tile_window_steps.get(id(window[0])) == size:
            return window
        return None

    scalar_inductions = set()
    for node in order:
        if not isinstance(node, expr.Call) or not isinstance(node.target, tensor.Slice):
            continue
        for start, size, stride in zip(node.args[1].elements, node.target.sizes, node.target.strides):
            if expr.is_dim_op_call(start) and moved_window(start, size, stride) is None:
                scalar_inductions.update(
                    id(capture_root(operand, param_alias))
                    for operand in iter_exprs(start)
                    if isinstance(operand, expr.Var)
                )
    for key in scalar_inductions:
        tile_window_steps.pop(key, None)

    slice_indices = partial(
        slice_arithmetic_indices,
        moved_window=moved_window,
        param_alias=param_alias,
        tile_window_steps=tile_window_steps,
    )
    inlined_start_ids = {
        id(start)
        for node in order
        if isinstance(node, expr.Call)
        and isinstance(node.target, tensor.Slice)
        and len(node.args) == 2
        and isinstance(node.args[1], expr.Tuple)
        for start, size, stride in zip(
            node.args[1].elements, node.target.sizes, node.target.strides
        )
        if moved_window(start, size, stride) is not None
    }
    inlined_arithmetic_ids = slice_arithmetic_definitions(order, slice_indices)
    inlined_start_ids.update(inlined_arithmetic_ids)
    window_start_call_ids = {
        id(node)
        for node3 in order
        if isinstance(node3, expr.Call) and isinstance(node3.target, tensor.Slice)
        and isinstance(node3.args[1], expr.Tuple)
        for start, size, stride in zip(
            node3.args[1].elements, node3.target.sizes, node3.target.strides
        )
        if moved_window(start, size, stride) is not None
        for node in iter_exprs(start, set())
        if isinstance(node, expr.Call)
    }
    tuple_index_ids: set[int] = set()
    for node2 in order:
        if isinstance(node2, expr.Call) and isinstance(node2.target, tensor.TupleGetItem):
            for nested in iter_exprs(node2.args[1], set()):
                if not isinstance(nested, expr.Var):
                    tuple_index_ids.add(id(nested))
    inlined_start_ids.update(tuple_index_ids)

    def preferred_name(node: expr.Expr) -> str | None:
        key = id(node)
        if key in forced_names:
            return forced_names[key]
        if isinstance(node, expr.Var) and node.name:
            return sanitize_name(node.name)
        if key not in window_start_call_ids and (authored_name := expr.binding_name(node)):
            return sanitize_name(authored_name)
        return None

    positions = {
        id(node): position
        for position, node in enumerate(node3 for node3 in order if not isinstance(node3, expr.Var) or not node3.name)
    }
    ranges = live_ranges(order, entries, fn.body, param_alias, inlined_start_ids)
    holders: dict[str, list[tuple[float, float]]] = defaultdict(list)

    entered_carries: dict[int, expr.Var] = {}
    for node2 in order:
        for carry, init, _ in node2.carries() if isinstance(node2, core.LoopRegion) else ():
            named = not isinstance(init, (expr.Var, *region_types)) and region_projection(init) is None
            if named and disjoint(ranges[id(init)], ranges[id(carry)]):
                entered_carries[id(init)] = carry
                forced_names[id(init)] = forced_names[id(carry)]
    reserved_names = {
        name for node in order
        if id(node) not in param_alias and (name := preferred_name(node)) is not None
    }

    def assign_name(node: expr.Expr) -> str:
        """Use definition positions independent of import-supplied binding names.

        Named Vars declare parameters; other values occupy definition positions.
        Reserve authored identifiers before generating names or suffixes. A loop
        carry takes a name in use only when no holder of that name is live at the
        same time, and shares its name with an entry value that nothing reads later.
        """
        key = id(node)
        if key in names:
            return names[key]
        preferred = preferred_name(node)
        name = preferred if preferred is not None else f"v{positions[key]}"
        entered = entered_carries.get(key)
        spans = ranges[key] + (ranges[id(entered)] if entered is not None else [])
        shared = key in forced_names and disjoint(spans, holders[name])
        base = name
        n = 2
        while not shared and (
            name in names.values() or (name in reserved_names and name != preferred)
        ):
            name = f"{base}_{n}"
            n += 1
        names[key] = name
        if entered is not None:
            names[id(entered)] = name
        holders[name].extend(spans)
        return name

    loops = {id(node): node for node in order if id(node) in entries}
    entered_at: dict[int, list[core.LoopRegion]] = defaultdict(list)
    for key, position in entries.items():
        entered_at[position].append(loops[key])
    for position, node2 in enumerate(order):
        for region in entered_at[position]:
            for carry, _, _ in region.carries():
                assign_name(carry)
        if id(node2) not in tuple_index_ids:
            assign_name(node2)
    for node2 in order:
        if isinstance(node2, core.LoopRegion):
            assign_name(node2.induction_var)
    used_names = reserved_names | set(names.values())
    printer.bind_def(names, param_alias, moved_window, slice_indices)
    shared = getattr(ctx, "value_printer", None) or printer
    shared.define(printer, fn, names)
    printer.share(fn, shared)

    return_type = fn.return_type
    arrow = ""
    if isinstance(return_type, types.TensorType) or fn.body is None or fn.specializations or return_type == types.TupleType.Void:
        with printer.type_surface(indent=indent):
            arrow = " -> " + printer.visit(return_type, ctx)
    elif not isinstance(return_type, types.TupleType):
        arrow = " -> None"

    lines.append(f"def {def_name}(")
    params: list[str] = []
    for param in fn.params:
        name = names[id(param)]
        if isinstance(param.type, (types.TensorType, types.TupleType, types.ObjectType)):
            with printer.type_surface(indent=indent, const=param.is_const):
                annotation = printer.visit(param.annotation, ctx)
            params.append(f"{indent}{name}: {annotation}")
        else:
            params.append(f"{indent}{name}")
    for index, text in enumerate(params):
        suffix = "," if index < len(params) - 1 else ""
        lines.extend((text + suffix).split("\n"))
    lines.append(f"){arrow}:")

    bound: list[MeshBinding] = []
    for node2 in order:
        for item in getattr(clause.metadata(node2), "constraints", ()):
            if (
                isinstance(item, clause.Mesh)
                and item.mesh not in enclosing_meshes.get(id(node2), ())
                and ctx.mesh_alias(item.mesh) is None
                and all(binding.mesh != item.mesh for binding in bound)
            ):
                name = ctx.mesh_name(item.mesh)
                lines.append(f"{indent}{name} = {printer.mesh_text(item.mesh, ctx)}")
                bound.append(MeshBinding(item.mesh, name))

    def defined(node: expr.Expr) -> str:
        """What the line that defines *node* assigns to: its name, and its ``where(...)`` if any."""
        metadata = clause.metadata(node)
        name = names[id(node)]
        return name if metadata is None else f"{name}: {where_str(metadata, printer, ctx, bound)}"

    for param in fn.params:
        if clause.metadata(param) is not None:
            lines.append(f"{indent}{defined(param)} = {names[id(param)]}")
    if fn.body is None:
        lines.append(f"{indent}pass")
        return lines

    printed: set[int] = {id(param) for param in fn.params}

    def emit_inline_call(node: expr.Call, prefix: str) -> None:
        name = names[id(node)]
        if statements is not None:
            statements[id(node)] = PrintedStatement(
                value=name,
                line=line_offset + physical_line_count(lines) + 1,
            )
        with printer.type_surface(indent=prefix):
            rendered = printer.visit(node, ctx)
        lines.append(f"{prefix}{defined(node)} = {rendered}{metadata_comments(node, options, printer, ctx)}")
        printed.add(id(node))

    def emit_expr(node: expr.Expr, prefix: str) -> None:
        key = id(node)
        if key in printed:
            return
        if key in inlined_start_ids:
            if key in inlined_arithmetic_ids and isinstance(node, expr.Call):
                for operand in node.args:
                    if (
                        isinstance(operand, expr.Call)
                        and not isinstance(operand.target, dim.MeshCoord)
                    ):
                        emit_expr(operand, prefix)
            printed.add(key)
            return
        if isinstance(node, expr.Var):
            printed.add(key)
            return
        if isinstance(node, expr.Constant):
            lines.append(
                f"{prefix}{defined(node)} = {printer.print(node.value, ctx)}"
                f"{metadata_comments(node, options, printer, ctx)}"
            )
            printed.add(key)
            return
        if isinstance(node, expr.Tuple):
            for element in node.elements:
                if not isinstance(element, expr.Constant):
                    emit_expr(element, prefix)
            printed.add(key)
            return
        if isinstance(node, core.LoopRegion):
            emit_loop_region(node, prefix)
            return
        if isinstance(node, core.MeshRegion):
            emit_mesh_region(node, prefix)
            return
        if isinstance(node, expr.Call):
            projection = region_projection(node)
            if isinstance(projection, core.LoopRegion):
                emit_loop_region(projection, prefix)
                printed.add(key)
                return
            if isinstance(projection, core.MeshRegion):
                emit_mesh_region(projection, prefix)
                printed.add(key)
                return
            for arg in node.args:
                emit_expr(arg, prefix)
            emit_inline_call(node, prefix)
            return
        printed.add(key)

    def yield_reads(value: expr.Expr) -> Iterator[str]:
        """List the names referenced when printing a loop's entry value or yield."""
        if isinstance(value, expr.Tuple):
            for element in value.elements:
                if not isinstance(element, expr.Constant):
                    yield from yield_reads(element)
        else:
            yield printer.reference(value)

    def emit_copies(copies: list[tuple[str, expr.Expr]], prefix: str) -> None:
        """Assign all names at once: a value that an earlier copy would overwrite is saved first."""
        updated = set()
        updates = []
        for name, value in copies:
            source = printer.reference(value)
            if any(reference in updated for reference in yield_reads(value)):
                base = f"{name}_yield"
                saved = base
                suffix = 2
                while (
                    saved in used_names or saved in ctx.used_mesh_names
                    or (ctx.dims is not None and saved in ctx.dims.variables)
                ):
                    saved = f"{base}_{suffix}"
                    suffix += 1
                used_names.add(saved)
                ctx.take((saved,))
                lines.append(f"{prefix}{saved} = {source}")
                source = saved
            updates.append(f"{prefix}{name} = {source}")
            updated.add(name)
        lines.extend(updates)

    def emit_loop_region(region: core.LoopRegion, prefix: str) -> None:
        key = id(region)
        if key in printed:
            return
        for init in region.args:
            emit_expr(init, prefix)
        carries = region.carries()
        printed.update(id(carry) for carry, _, _ in carries)
        emit_copies(
            [
                (names[id(carry)], init) for carry, init, _ in carries
                if names[id(carry)] != printer.reference(init)
            ],
            prefix,
        )
        extent = printer.visit(region.extent, ctx)
        step = printer.visit(region.step, ctx)
        start = printer.visit(region.start, ctx)
        if id(region.induction_var) in tile_window_steps:
            loop = (
                f"tf.tile({extent}, {step})"
                if region.start == 0
                else f"tf.tile({start}, {extent}, {step})"
            )
        elif region.start == 0 and region.step == 1:
            loop = f"range({extent})"
        else:
            loop = f"range({start}, {extent}, {step})"
        lines.append(
            f"{prefix}for {names[id(region.induction_var)]} in {loop}:{metadata_comments(region, options, printer, ctx)}"
        )
        if statements is not None:
            for carry in region.params[: len(region.yield_values)]:
                statements[id(carry)] = PrintedStatement(
                    value=names[id(carry)], line=line_offset + physical_line_count(lines)
                )
        printed.add(key)
        inner = prefix + INDENT
        emit_expr(region.body, inner)
        for value in region.yield_values:
            emit_expr(value, inner)
        emit_copies([(names[id(carry)], value) for carry, _, value in carries], inner)

    def emit_mesh_region(region: core.MeshRegion, prefix: str, *, terminal: bool = False) -> None:
        key = id(region)
        if key in printed:
            return
        for arg in region.args:
            emit_expr(arg, prefix)
        bound = ctx.mesh_alias(region.mesh)
        sliced = ctx.reads_as_slice(region.mesh)
        comments = metadata_comments(region, options, printer, ctx)
        if bound is not None:
            lines.append(f"{prefix}with {bound}:{comments}")
        else:
            mesh_text = printer.mesh_context(region.mesh, ctx)
            bound = ctx.mesh_name(region.mesh)
            lines.append(f"{prefix}with {mesh_text} as {bound}:{comments}")
        printed.add(key)
        inner = prefix + INDENT
        ctx.push_mesh(region.mesh, bound, sliced=sliced)
        try:
            if terminal and isinstance(region.body, core.MeshRegion):
                emit_mesh_region(region.body, inner, terminal=True)
                return
            body_start = len(lines)
            emit_expr(region.body, inner)
            if terminal:
                lines.append(f"{inner}return {printer.reference(region.body, ctx)}")
            elif len(lines) == body_start:
                lines.pop()
        finally:
            ctx.pop_mesh()

    for node2 in order:
        if (
            isinstance(node2, expr.Var)
            or id(node2) in grid_internal_ids
            or id(node2) in enclosing_meshes
        ):
            continue
        if id(node2) in inlined_start_ids:
            printed.add(id(node2))
            continue
        if isinstance(node2, core.LoopRegion):
            emit_loop_region(node2, indent)
            continue
        if isinstance(node2, core.MeshRegion):
            emit_mesh_region(node2, indent, terminal=node2 is fn.body)
            continue
        if region_projection(node2) is not None:
            printed.add(id(node2))
            continue
        if isinstance(node2, expr.Constant):
            emit_expr(node2, indent)
            continue
        if isinstance(node2, expr.Tuple):
            continue
        if isinstance(node2, expr.Call):
            emit_inline_call(node2, indent)

    if not isinstance(fn.body, core.MeshRegion):
        if isinstance(fn.body, expr.Tuple):
            lines.append(f"{indent}return {printer.tuple_reference(fn.body.elements, ctx)}")
        elif isinstance(fn.body, core.LoopRegion):
            values = tuple(
                names[id(carry)] for carry in fn.body.params[: len(fn.body.yield_values)]
            )
            result = values[0] if len(values) == 1 else "(" + ", ".join(values) + ")"
            lines.append(f"{indent}return {result}")
        else:
            body_name = printer.reference(fn.body)
            lines.append(f"{indent}return {body_name}")
    return lines


def new_hir_context(*, target=None, dims=None) -> HirPrintContext:
    """Create a HIR context with imports owned by the surrounding file."""
    ctx = HirPrintContext(target=target, dims=dims)
    if target is not None:
        rendered = target.to_python()
        ctx.imports.update(rendered.imports)
    return ctx


def variant_binding_name(variant: core.Function) -> str:
    """Return a valid source binding for a variant without display metadata."""
    label = valuation.display_name(variant)
    if label is not None:
        return label
    signature = valuation.canonical_specialization_signature(variant.specializations)
    return "variant_" + re.sub(r"[^0-9A-Za-z_]", "_", signature)


def emit_decorated_defs(
    fn: core.Function,
    ctx: HirPrintContext,
    indent: str,
    options: PythonPrintOptions,
    *,
    line_offset: int = 0,
    statements: dict[int, PrintedStatement] | None = None,
) -> list[str]:
    """Emit decorated defs.

    Emit a base ``@func`` definition followed by one specialization block per
    variant. Standalone and module output share this path so dispatch prototypes
    render identically.
    See [inspection §2.6](docs/spec/inspection.md#26-specialization-printing).
    """
    lines: list[str] = ["@func"]
    lines.extend(
        emit_def(
            fn,
            fn.name,
            ctx,
            indent,
            options,
            line_offset=line_offset + physical_line_count(lines),
            statements=statements,
        )
    )

    for variant in fn.variants:
        lines.append("")
        lines.append(
            f"@{fn.name}.specialize({HirPrinter().render_pattern(variant.specializations[0], ctx)})"
        )
        lines.extend(
            emit_def(
                variant,
                variant_binding_name(variant),
                ctx,
                indent,
                options,
                line_offset=line_offset + physical_line_count(lines),
                statements=statements,
            )
        )
    for weight, converter in fn.converters:
        lines.extend(("", f"@{fn.name}.converter({weight!r})"))
        lines.extend(
            emit_def(
                converter,
                identifier(f"_{fn.name}_converter_{weight}"),
                ctx,
                indent,
                options,
                line_offset=line_offset + physical_line_count(lines),
                statements=statements,
            )
        )
    return lines


def render_hir_function(
    fn: core.Function,
    *,
    options: PythonPrintOptions | None = None,
    printer: HirPrinter | None = None,
    target=None,
    module: core.Module | None = None,
) -> PythonRendering:
    """Render a HIR Function and locate every Call equation in the same pass.

    A normal function prints as a single ``@func``. A dispatch prototype
    (``variants != ()``) prints as a ``pass``-bodied ``@func`` base followed by
    one ``@<name>.specialize(pattern)`` block per variant. Shard layout sugar is
    emitted only where an explicit mesh-scope binding dominates its use. When its
    types name a mesh and *module* owns it, the Module's class header and mesh
    declarations come first and the function prints inside the class.
    """
    return with_dim_names(hir_function_rendering, fn, options, printer or HirPrinter(), target, module)


def hir_function_rendering(fn, options, printer, target, module, dims) -> PythonRendering:
    ctx = HirPrintContext(target=target, value_printer=printer, dims=dims)
    ctx.take(authored_names((fn,)))
    statements: dict[int, PrintedStatement] = {}
    meshes = class_meshes((fn,)) if module is not None else []
    prefix: list[str] = []
    if meshes:
        ctx.enter_module(module.target, module.topologies)
        try:
            decorator = module_decorator_lines(module, module.entry, ctx)
        except TypeError:
            decorator = ["@module()" if module.entry is None else f'@module(entry="{module.entry}")']
        prefix = [*decorator, f"class {module.name}:", *(INDENT + line for line in declare_meshes(meshes, ctx)), ""]
    lines = emit_decorated_defs(
        fn,
        ctx,
        INDENT,
        options or PythonPrintOptions(),
        line_offset=len(prefix),
        statements=statements,
    )
    if meshes:
        lines = prefix + [f"{INDENT}{line}" if line else line for line in lines]
    header = ctx.header()
    header_lines = physical_line_count(header)
    statements = {
        identity: PrintedStatement(value=item.value, line=item.line + header_lines)
        for identity, item in statements.items()
    }
    ctx.value_printer.add_statements(statements)
    return PythonRendering("\n".join(header + lines) + "\n", statements)


def hir_function_to_python(
    fn: core.Function,
    *,
    options: PythonPrintOptions | None = None,
) -> str:
    """Convert a HIR Function to canonical Python DSL source."""
    return HirPrinter().print(fn, options=options)


def as_script(
    fn: core.Function | core.PrimFunction | core.Module | tuple[core.Module, ...],
    *,
    module: str | None = None,
    options: PythonPrintOptions | None = None,
) -> str:
    """Convert an HIR function or module to Python DSL source.

    Without *module*, emit a standalone decorated function. With *module*, emit
    a named module-class wrapper with entry and mesh definitions. A tuple of
    Modules is emitted as one file. *options* controls canonical-source rendering.
    """
    if isinstance(fn, tuple):
        return modules_source(tuple((each, each.name) for each in fn), options)
    if isinstance(fn, core.Module):
        return modules_source(((fn, module or fn.name),), options)
    if module is not None:
        return modules_source(((core.Module(name=module, functions=(fn,), entry=fn.name), module),), options)
    if isinstance(fn, core.PrimFunction):
        return tir_function_to_python(fn)
    return hir_function_to_python(fn, options=options)


def module_to_python(fn: core.Function, module_name: str = "M") -> str:
    """Backward-compat alias for ``as_script(fn, module=module_name)``."""
    return as_script(fn, module=module_name)


class ModulePrinter(expr.Functor[list[str]]):
    """Write Module trees as one file: each Module once, its children before it.

    A class body holds the child slots, the meshes its signatures name, then the functions.
    The printer of its dialect writes each function.
    """

    def __init__(self, named_roots, options: PythonPrintOptions | None, dims) -> None:
        super().__init__()
        self.roots = tuple(root for root, _ in named_roots)
        self.names = definition_names(named_roots)
        self.options = options or PythonPrintOptions()
        self.ctx = new_hir_context(target=self.roots[0].target, dims=dims)
        self.ctx.take(self.names.values())
        for node in core.module_definition_order(*self.roots):
            self.ctx.take((*node.children, *authored_names(node.functions)))
        self.printed: dict[int, core.Module] = {}

    def file(self) -> str:
        """The header, the class of every Module, and the removal of the child names."""
        lines = [line for root in self.roots for line in self.visit(root)]
        children = [self.names[id(node)] for node in self.printed.values() if not self.is_root(node)]
        if children:
            lines.extend((f"del {', '.join(children)}", ""))
        return "\n".join([*self.ctx.header(), "", *lines[:-1]]) + "\n"

    def is_root(self, node: core.Module) -> bool:
        return any(node is root for root in self.roots)

    def visit_Module(self, node: core.Module, ctx=None) -> list[str]:
        """The classes of *node* and of the Modules under it that the file does not hold yet."""
        if id(node) in self.printed:
            return []
        lines = [
            line
            for slot in node.children.values() for child in core.instances(slot)
            for line in self.visit(child)
        ]
        self.printed[id(node)] = node
        name = self.names[id(node)]
        previous = self.ctx.enter_module(node.target, node.topologies)
        lines.extend((*module_decorator_lines(node, node.entry, self.ctx), f"class {name}:"))
        functions = emission_order(node)
        slots = [f"{key} = {self.slot_text(slot)}" for key, slot in node.children.items()]
        meshes = declare_meshes(
            class_meshes(fn for fn in functions if isinstance(fn, core.Function)), self.ctx
        )
        for block in (slots, meshes, *(self.visit(fn, node) for fn in functions)):
            if block:
                lines.extend((*(INDENT + line if line else line for line in block), ""))
        self.ctx.class_bindings.clear()
        self.ctx.leave_module(previous)
        if not self.is_root(node) and name != node.name:
            lines[-1:] = (f"{name}.name = {node.name!r}", "")
        return lines

    def visit_Function(self, fn: core.Function, owner: core.Module) -> list[str]:
        return emit_decorated_defs(fn, self.ctx, INDENT, self.options)

    def visit_PrimFunction(self, fn: core.PrimFunction, owner: core.Module) -> list[str]:
        block = function_block(fn, self.ctx.dims, ctx=valuation.Context(owner, fn))
        self.ctx.imports.update(block.imports)
        return block

    def slot_text(self, slot) -> str:
        """The class a child slot holds, or the ``ModuleList`` of its instances."""
        classes = [self.names[id(element)] for element in core.instances(slot)]
        if not isinstance(slot, tuple):
            return classes[0]
        if all(element is slot[0] for element in slot):
            return f"ModuleList({classes[0]}, {len(slot)})"
        return f"ModuleList(({', '.join(classes)},))"


def definition_names(named_roots) -> dict[int, str]:
    """A class name per Module: a root keeps the name given for it, a child takes a free one."""
    names = {id(root): name for root, name in named_roots}
    taken = set(names.values())
    for node in core.module_definition_order(*(root for root, _ in named_roots), before_children=True):
        if id(node) in names:
            continue
        name, suffix = node.name, 2
        while name in taken:
            name = f"{node.name}_{suffix}"
            suffix += 1
        taken.add(name)
        names[id(node)] = name
    return names


def emission_order(mod: core.Module) -> tuple:
    """A Module's functions in the order the printed class body binds them.

    Prefer the entry last. Keep the declaration order when a sibling calls
    the entry, since its class attribute must already be bound by that point.
    """
    functions = mod.functions
    entry = mod.entry_function() if functions and mod.entry is not None else None
    ordered = tuple(fn for fn in functions if fn is not entry)
    if entry is None or functions[-1] is entry:
        return functions
    for fn in ordered:
        if isinstance(fn, core.Function) and any(
            isinstance(node, expr.Call) and node.target == core.FunctionRef((), entry.name)
            for definition in (fn, *fn.variants) for node in iter_exprs(definition.body)
        ):
            return functions
    return (*ordered, entry)


def module_decorator_lines(mod: core.Module, entry_name: str | None, ctx: HirPrintContext) -> list[str]:
    """Render the context this Module declares as an ``@module(...)`` line, wrapped past the limit.

    Always the called form. A bare decorator has not run while the class body
    is evaluated, so a body naming a child call could not resolve it. A dimension is
    named as in TIR when every function is a ``PrimFunction``, and as in HIR otherwise.
    """
    kwargs: list[str] = [] if entry_name is None else [f'entry="{identifier(entry_name)}"']
    tir = mod.functions and all(isinstance(fn, core.PrimFunction) for fn in mod.functions)
    printer = TirPrinter(context=ctx) if tir else HirPrinter()
    if mod.target is not None:
        rendered: utils.PythonExpr = mod.target.to_python()
        ctx.imports.update(rendered.imports)
        kwargs.append(f"target={rendered.text}")
    if mod.topologies is not None:
        topo_strs = [f"Topology({utils.string_literal(t.name)}, {printer.visit(t.size, ctx)})" for t in mod.topologies]
        rendered_topologies = f"({', '.join(topo_strs)},)" if topo_strs else "()"
        kwargs.append(f"topologies={rendered_topologies}")
    line = f"@module({', '.join(kwargs)})"
    if len(line) <= LINE_LENGTH:
        return [line]
    packed = INDENT + ", ".join(kwargs)
    fields = [packed] if len(packed) <= LINE_LENGTH else [f"{INDENT}{item}," for item in kwargs]
    return ["@module(", *fields, ")"]


def declare_meshes(meshes, ctx) -> list[str]:
    """One ``name = Mesh(...)`` line per class mesh, each bound in *ctx* for the class body."""
    lines = []
    for mesh in meshes:
        name = ctx.mesh_name(mesh)
        lines.append(f"{name} = {HirPrinter().mesh_text(mesh, ctx)}")
        ctx.class_bindings.append(MeshBinding(mesh, name))
    return lines


def class_meshes(functions) -> list[types.Mesh]:
    """The meshes a Module's signatures name, a slice by its parent, first written first.

    The class body declares each once, so every signature and body refers to it by name.
    """
    found: list[types.Mesh] = []
    for fn in functions:
        for variant in (fn, *getattr(fn, "variants", ())):
            for param_type in (*(param.type for param in variant.params), getattr(variant, "return_type", None)):
                for leaf in ir_utils.tensor_types(param_type):
                    shard = types.shard_layout_of(leaf.layout)
                    if shard is None:
                        continue
                    mesh = shard.mesh if shard.mesh.parent is None else shard.mesh.parent
                    if not isinstance(mesh.layout, types.ComposedLayout) and mesh not in found:
                        found.append(mesh)
    return found


def modules_source(
    named_roots: tuple[tuple[core.Module, str], ...], options: PythonPrintOptions | None = None
) -> str:
    """Render Module trees as one file: one header, and each definition once."""
    roots = tuple(root for root, _ in named_roots)
    if not any(node.functions for node in core.module_definition_order(*roots)):
        raise TypeError("Module printer requires at least one function")
    for root in roots:
        entry = root.entry_function() if root.entry is not None else None
        if entry is not None and not isinstance(entry, (core.Function, core.PrimFunction)):
            raise TypeError("Module printer requires a function entry")
    return with_dim_names(lambda dims: ModulePrinter(named_roots, options, dims).file())


__all__ = [
    "HirPrinter",
    "PythonPrintOptions",
    "as_script",
    "hir_function_to_python",
    "module_to_python",
]
