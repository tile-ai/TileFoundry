"""Compare lowered operand byte addresses with aligned tiles of the authored HIR."""

from collections import Counter
from itertools import product
from math import prod

from tests.nvidia.cuda.schedule._support import _RetainedStatements
from tilefoundry import analysis
from tilefoundry.interfaces import access, valuation
from tilefoundry.ir import core, dim, expr, hir, tir, types
from tilefoundry.ir.hir import tensor
from tilefoundry.ir.tir import memory
from tilefoundry.ir.types import int_tuple
from tilefoundry_nvidia.cuda.ir.tir import memory as cuda_memory
from tilefoundry_nvidia.cuda.ir.tir import nn


class _Addresses:
    """The old guard's dimension, pointer and layout evaluation, with bound mesh axes."""

    def __init__(self, function):
        self.statements = _RetainedStatements()
        self.statements.visit(function.body)
        self.bindings = self.statements.bindings
        self.readers = {}
        self.pointers = {}
        self.labels = {}
        counts = Counter()
        for value in (*function.params, *self.bindings.values()):
            if isinstance(value, core.Allocate):
                name = value.var.name
            elif isinstance(value, expr.Var):
                name = value.name
            else:
                continue
            ordinal = counts[name]
            counts[name] += 1
            self.labels[id(value)] = name if ordinal == 0 else f"{name}#{ordinal}"

    def root(self, value):
        if isinstance(value, expr.Var) and id(value) in self.bindings:
            return self.root(self.bindings[id(value)])
        if isinstance(value, expr.Call) and isinstance(value.target, (memory.TensorView, memory.PtrOf, tensor.Slice)):
            return self.root(value.args[0])
        return value

    def root_name(self, value):
        root = self.root(value)
        if isinstance(root, expr.Constant):
            return root.value
        return self.labels[id(root)]

    def dimension(self, value, units):
        if (literal := expr.static_dim_value(value)) is not None:
            return literal
        if isinstance(value, expr.Var):
            return self.dimension(self.bindings[id(value)], units)
        if isinstance(value, expr.Call):
            if isinstance(value.target, dim.MeshCoord):
                return units[value.target.mesh, expr.static_dim_value(value.args[0])]
            a, b = (self.dimension(arg, units) for arg in value.args)
            if isinstance(value.target, expr.DimAdd):
                return a + b
            if isinstance(value.target, expr.DimMul):
                return a * b
        raise ValueError(f"unsupported address dimension {type(value).__name__}")

    def axes(self, *values):
        axes, seen = {}, set()

        def visit(value):
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, expr.Var):
                if id(value) in self.bindings:
                    visit(self.bindings[id(value)])
            elif isinstance(value, expr.Call):
                if isinstance(value.target, dim.MeshCoord):
                    mesh, axis = value.target.mesh, expr.static_dim_value(value.args[0])
                    axes[mesh, axis] = types.flatten_to_tuple(types.plain_layout(mesh.layout).shape)[axis]
                else:
                    for arg in value.args:
                        visit(arg)
            elif isinstance(value, expr.Tuple):
                for element in value.elements:
                    visit(element)
            elif isinstance(value, types.ShardLayout):
                visit(value.layout)
            elif isinstance(value, types.ComposedLayout):
                visit(value.offset)
                visit(value.outer)
            if isinstance(value, expr.Expr) and isinstance(value.type, types.TensorType):
                visit(value.type.layout)

        for value in values:
            visit(value)
        return axes

    def address(self, type_, coordinates, units):
        key = id(type_), tuple(units.items())
        if key not in self.readers:
            element_bytes = type_.dtype.bit_width // 8

            def reader(layout):
                if isinstance(layout, types.ShardLayout):
                    return reader(layout.layout)
                if isinstance(layout, types.ComposedLayout):
                    outer = reader(layout.outer)
                    offset = self.dimension(layout.offset, units) * element_bytes
                    if isinstance(layout.inner, types.Swizzle):
                        return lambda linear: layout.inner(outer(linear) + offset)
                    return lambda linear: outer(linear) + offset
                flat = types.flatten(layout)
                grouped = types.unflatten(flat, int_tuple.compatible_profile(flat.shape, type_.shape))
                return lambda linear: types.crd2idx(linear, grouped.shape, grouped.strides) * element_bytes

            self.readers[key] = reader(type_.layout)
        linear = sum(value * prod(type_.shape[axis + 1:]) for axis, value in enumerate(coordinates))
        return self.readers[key](linear)

    def pointer(self, value, units):
        key = id(value), tuple(units.items())
        if key not in self.pointers:
            if isinstance(value, expr.Var):
                result = self.pointer(self.bindings[id(value)], units) if id(value) in self.bindings else 0
            elif isinstance(value, expr.Constant):
                result = value.value
            elif isinstance(value, expr.Call) and isinstance(value.target, (memory.TensorView, memory.PtrOf)):
                result = self.pointer(value.args[0], units)
            elif isinstance(value, expr.Call) and isinstance(value.target, tensor.Slice):
                base = value.args[0]
                layout = base.type.layout
                layout = layout.layout if isinstance(layout, types.ShardLayout) else layout
                result = self.pointer(base, units)
                if not isinstance(layout, types.ComposedLayout):
                    starts = tuple(self.dimension(start, units) for start in value.args[1].elements)
                    result += self.address(base.type, starts, units)
            elif isinstance(value, core.Allocate):
                result = 0
            else:
                raise ValueError(f"unsupported address pointer {type(value).__name__}")
            self.pointers[key] = result
        return self.pointers[key]


def _input(value, context):
    """Find the source parameter behind a view or a scheduled copy."""
    if isinstance(value, expr.Var):
        captured = context.capture_root(value)
        return value if captured is value else _input(captured, context)
    if isinstance(value, expr.Call):
        if isinstance(value.target, tensor.TupleGetItem):
            held = value.args[0]
            if isinstance(held, expr.Var):
                held = context.capture_root(held)
            if isinstance(held, core.MeshRegion):
                context = context.with_captures(held.captures())
                held = held.body
            index = expr.static_dim_value(value.args[1])
            if isinstance(held, expr.Tuple) and index is not None:
                return _input(held.elements[index], context)
        if isinstance(value.target, hir.schedule.ScheduleOp) and isinstance(
            value.target.op, (memory.Copy, tir.async_copy.CopyAsync, cuda_memory.CopyAsyncTensor)
        ):
            return _input(value.args[0], context)
        index = access.aliased_operand(value, context.target.storage_owners)
        if index is not None:
            return _input(value.args[index], context)
    return None


def operand_tiles(lowered, result):
    """Expose exact full-view tile matches; a missing match is null, never a best fit."""
    function = lowered.lookup(result.function.name)
    model = _Addresses(function)
    context = valuation.Context(result.module, result.function)
    contexts = valuation.index_contexts(result.function, context)
    sources = [
        node for node in core.collect_exprs(result.function.body)
        if isinstance(node, expr.Call) and isinstance(node.target, hir.schedule.ScheduleOp)
        and isinstance(node.target.op, nn.TiledMma)
    ]
    copies = {
        stmt.args[0].name: model.root_name(stmt.args[2])
        for stmt in model.statements.statements
        if isinstance(stmt.callable, cuda_memory.CopyAsyncTensorTx)
    }
    copied_types = {
        model.root_name(stmt.args[2]): stmt.args[2].type
        for stmt in model.statements.statements
        if isinstance(stmt.callable, cuda_memory.CopyAsyncTensorTx)
    }
    indices = {}

    def match(original, view, units, root):
        shape = view.type.shape
        key = id(original), shape, tuple(units.items()), model.root_name(view)
        if key not in indices:
            table = {}
            base = model.pointer(root, units)
            for tile in product(*(range(whole // part) for whole, part in zip(original.type.shape, shape, strict=True))):
                addresses = tuple(
                    base + model.address(original.type, tuple(t * s + c for t, s, c in zip(tile, shape, coordinates, strict=True)), units)
                    for coordinates in product(*(range(size) for size in shape))
                )
                table.setdefault(addresses, tile)
            indices[key] = table
        actual = tuple(
            model.pointer(view, units) + model.address(view.type, coordinates, units)
            for coordinates in product(*(range(size) for size in shape))
        )
        return indices[key].get(actual)

    facts = []
    for issue in model.statements.statements:
        if not isinstance(issue.callable, nn.TiledMma):
            continue
        views = {"c": issue.args[0], "b": issue.args[2]}
        axes = model.axes(*views.values())
        groups = []
        for values in product(*(range(size) for size in axes.values())):
            units = dict(zip(axes, values, strict=True))
            group = {}
            for name, view in views.items():
                root = model.root(view)
                root_type = root.var.type if isinstance(root, core.Allocate) else copied_types.get(model.root_name(root), root.type)
                observed = {
                    "root": model.root_name(view), "shape": view.type.shape,
                    "storage": view.type.storage.name.lower(),
                    "root_shape": getattr(root_type, "shape", None),
                    "root_storage": root_type.storage.name.lower() if root_type is not None else None,
                    "tile": None,
                }
                for source in sources:
                    if type(source.target.op.atom) is not type(issue.callable.atom):
                        continue
                    original = source.args[0 if name == "c" else 2]
                    source_input = _input(original, contexts[id(source)])
                    if isinstance(root, core.Allocate):
                        same_root = root.var.type.shape == original.type.shape and root.var.type.storage == original.type.storage
                    elif source_input is not None:
                        same_root = observed["root"] in {
                            address for descriptor, address in copies.items()
                            if descriptor.startswith(source_input.name + "_map")
                        }
                    else:
                        same_root = False
                    if same_root:
                        observed["tile"] = match(original, view, units, root)
                        if observed["tile"] is not None:
                            break
                group[name] = observed
            groups.append(group)
        facts.append({"group": groups})
    return {"copies": copies, "mma": facts}


def physical_slots(lowered, result):
    """The exact byte-set count, alignment, disjointness and peak bounds of shared views."""
    statements = _RetainedStatements()
    statements.visit(lowered.lookup(result.function.name).body)
    slots, aligned = [], True
    for value in statements.bindings.values():
        for slot in value.elements if isinstance(value, expr.Tuple) else (value,):
            if not (
                isinstance(slot, expr.Call) and isinstance(slot.target, memory.TensorView)
                and slot.target.storage is expr.StorageKind.SMEM
                and isinstance(slot.args[0], expr.Constant)
            ):
                continue
            offset, held = slot.args[0].value, slot.type
            aligned &= offset % 16 == 0
            placed = {
                offset + (held.layout(index) * held.dtype.bit_width + bit) // 8
                for index in range(prod(types.flatten(held.layout).shape))
                for bit in range(held.dtype.bit_width)
            }
            if placed not in slots:
                slots.append(placed)
    peak = expr.get_metadata(result.function, analysis.RegionMemoryMetadata).peak_for("smem").peak_bytes
    return {
        "slot_count": len(slots), "aligned": aligned,
        "disjoint": all(left.isdisjoint(right) for i, left in enumerate(slots) for right in slots[i + 1:]),
        "within_peak": all(min(slot) >= 0 and max(slot) < peak for slot in slots),
    }
