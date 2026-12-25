"""Lower scheduled HIR for CUDA with the ``sync`` steps at each node that has them.

See [passes §7.1](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/passes.md#71-converthirtotir).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import prod
from types import MappingProxyType

from tilefoundry import services, target
from tilefoundry.interfaces import schedule, valuation
from tilefoundry.ir import core, dim, expr, hir, tir, types, utils
from tilefoundry.ir.tir import memory
from tilefoundry.passes import transforms
from tilefoundry.passes.transforms import convert_hir_to_tir
from tilefoundry_nvidia.cuda import analysis
from tilefoundry_nvidia.cuda import target as cuda_target
from tilefoundry_nvidia.cuda.ir.tir import memory as cuda_memory
from tilefoundry_nvidia.cuda.ir.tir import nn, sync

STEPS = MappingProxyType({
    (analysis.StepKind.COMMIT, analysis.Group.CP_ASYNC): lambda step: tir.async_copy.CpAsyncCommit(),
    (analysis.StepKind.COMMIT, analysis.Group.WGMMA): lambda step: sync.WgmmaCommitGroup(),
    (analysis.StepKind.WAIT, analysis.Group.CP_ASYNC): lambda step: tir.async_copy.CpAsyncWait(n=step.n),
    (analysis.StepKind.WAIT, analysis.Group.WGMMA): lambda step: sync.WgmmaWaitGroup(n=step.n),
    (analysis.StepKind.FENCE, analysis.Group.WGMMA): lambda step: sync.WgmmaFence(),
})


def tensor_layout(type_):
    """The element-address layout underlying a tensor's shard declaration."""
    layout = type_.layout
    while isinstance(layout, types.ShardLayout):
        layout = layout.layout
    return layout


def layout_offset(value):
    """The element displacement carried by a composed tensor layout, else zero."""
    layout = tensor_layout(value.type) if isinstance(value.type, types.TensorType) else None
    return layout.offset if isinstance(layout, types.ComposedLayout) else 0


def staged_scalar(type_) -> bool:
    """Whether lowering first fills an operand of *type_* into a register scalar."""
    return (
        isinstance(type_, types.TensorType) and type_.shape == () and type_.storage is expr.StorageKind.UMAT
    )


@dataclass(frozen=True)
class Issue:
    """What ``default_visit_T`` issues an instruction with, before it issues it.

    ``operands`` pairs each parameter's name with its value, in parameter
    order; ``types`` are the types the instruction is issued with.
    """

    plan: schedule.Projection
    types: tuple
    operands: tuple[tuple[str, expr.Expr], ...]
    read_values: dict[str, expr.Expr]
    written: expr.Expr | None
    mesh_scope: types.Mesh | None
    execution_mesh: types.Mesh | None


@dataclass
class Issuing:
    """A loop whose ``PipelineMetadata`` copies lowering issues ahead, while its body lowers.

    ``templates`` holds, per copy region, the statements lowering wrote for it in this
    iteration; they are issued again with the induction variable moved.
    """

    metadata: analysis.PipelineMetadata
    induction: expr.Var
    start: int
    stop: int
    step: int
    templates: list = field(default_factory=list)


class Moved(core.StmtExprMutator):
    """Statements with *induction* replaced by *value* and each Var they bind renamed."""

    def __init__(self, induction: expr.Var, value: expr.Expr, names) -> None:
        self.values = {id(induction): value}
        self.names = names

    def rebound(self, var: expr.Var) -> expr.Var:
        fresh = expr.Var(self.names.fresh(var.name), type=var.type, is_const=var.is_const)
        self.values[id(var)] = fresh
        return fresh

    def visit_Var(self, node: expr.Var, ctx=None) -> expr.Expr:
        return self.values.get(id(node), node)

    def visit_LetStmt(self, stmt: core.LetStmt) -> core.LetStmt:
        value = self.visit_expr(stmt.value)
        return core.LetStmt(self.rebound(stmt.var), value)

    def visit_Allocate(self, stmt: core.Allocate) -> core.Allocate:
        return core.Allocate(self.rebound(stmt.var))

    def visit_MeshScope(self, stmt: core.MeshScope) -> core.MeshScope:
        binding = self.rebound(stmt.binding)
        return core.MeshScope(stmt.mesh, binding, self.visit(stmt.body))

    def visit_For(self, stmt: core.For) -> core.For:
        bounds = tuple(self.visit_expr(bound) for bound in (stmt.start, stmt.stop, stmt.step))
        return core.For(self.rebound(stmt.induction_var), *bounds, self.visit(stmt.body))


@dataclass(frozen=True)
class TensorMapBinding:
    """One kernel object parameter and the tensor parameter its host map encodes."""

    parameter: expr.Var
    root: expr.Var
    layout: types.Layout
    box: tuple[int, ...]
    swizzle: types.Swizzle | None


@dataclass(frozen=True)
class TensorMapBindings(expr.IRMetadata):
    """Lowering-only handoff to the module step that rewrites host launches."""

    bindings: tuple[tuple[int, TensorMapBinding], ...]


class CudaLowering(transforms.Lowering):
    """The core lowering, emitting the steps the ``sync`` analysis attached to each node."""

    def run(self) -> core.PrimFunction:
        function = self.context.function
        if expr.get_metadata(function, analysis.SyncPlanMetadata) is None:
            raise transforms.LoweringError(
                f"{function.name!r}: needs the result of analyze(..., analysis=('sync',))"
            )
        self.issuing: dict[int, Issuing] = {}
        self.map_bindings: list[TensorMapBinding] = []
        lowered = super().run()
        if self.map_bindings:
            lowered = replace(lowered, params=(*lowered.params, *(binding.parameter for binding in self.map_bindings)))
            lowered.attach_metadata(TensorMapBindings(tuple(
                (next(index for index, param in enumerate(lowered.params) if param is binding.root), binding)
                for binding in self.map_bindings
            )))
            self.lowered = lowered
        return lowered

    def moved(self, template, induction, value, ctx) -> tuple:
        """*template*'s statements, issued for the iteration where the induction is *value*."""
        mover = Moved(induction, value, ctx.names)
        return tuple(
            mover.visit(core.LetStmt(*entry) if isinstance(entry, tuple) else entry)
            for entry in template
        )

    def issue_ahead(self, issuing: Issuing, ctx) -> None:
        """Issue the copies ``lead`` iterations ahead when that iteration exists, then commit."""
        metadata = issuing.metadata
        later = services.simplify_dim(
            "add", (issuing.induction, dim.i64_const(metadata.lead * issuing.step))
        )
        flag = types.TensorType.from_shape((), expr.DType.from_name("bool"), storage="umat")
        exists = expr.Call(
            hir.math.Binary(kind=expr.BinaryKind.LT), (later, dim.i64_const(issuing.stop)), type=flag
        )
        issued = []
        for copy, template in zip(metadata.copies, issuing.templates, strict=True):
            self.emit_steps(copy.expr, "ahead", ctx)
            issued.extend(self.moved(template, issuing.induction, later, ctx))
        ctx.builder.add(core.If(exists, core.Sequential(tuple(issued)), core.Sequential(())))
        ctx.builder.add(core.Evaluate(tir.async_copy.CpAsyncCommit(), ()))

    def issue_prologue(self, issuing: Issuing, ctx) -> None:
        """Issue the first ``lead`` iterations' copies before the loop, committing each batch."""
        for batch in range(issuing.metadata.lead):
            first = issuing.start + batch * issuing.step
            for copy, template in zip(issuing.metadata.copies, issuing.templates, strict=True):
                self.emit_steps(copy.expr, ("prologue", batch), ctx)
                if first < issuing.stop:
                    for stmt in self.moved(template, issuing.induction, dim.i64_const(first), ctx):
                        ctx.builder.add(stmt)
            ctx.builder.add(core.Evaluate(tir.async_copy.CpAsyncCommit(), ()))

    def visit_Call(self, call: expr.Call, ctx) -> expr.Expr:
        result = super().visit_Call(call, ctx)
        for issuing in self.issuing.values():
            if issuing.metadata.anchor.expr is call:
                self.issue_ahead(issuing, ctx)
        return result

    def emit_steps(self, owner: expr.Expr, tag, ctx) -> None:
        """Emit the steps *owner*'s ``SyncMetadata`` holds for *tag*, in order."""
        record = expr.get_metadata(owner, analysis.SyncMetadata)
        for step in () if record is None else record.at(tag):
            if step.kind is analysis.StepKind.BARRIER:
                ctx.builder.add(core.Evaluate(tir.sync.Sync(mesh=step.mesh), ()))
            elif step.kind is analysis.StepKind.PROXY_FENCE:
                ctx.builder.add(core.Evaluate(sync.FenceProxyAsync(storage=step.storage), ()))
            else:
                ctx.builder.add(core.Evaluate(STEPS[step.kind, step.group](step), ()))

    def visit_MeshRegion(self, region: core.MeshRegion, ctx):
        self.emit_steps(region, None, ctx)
        issuing = next(
            (item for item in self.issuing.values() if any(held.expr is region for held in item.metadata.regions)),
            None,
        )
        if issuing is None:
            return super().visit_MeshRegion(region, ctx)
        count = len(ctx.builder.blocks[-1].entries)
        result = super().visit_MeshRegion(region, ctx)
        issuing.templates.append(ctx.builder.blocks[-1].take(count))
        return result

    def visit_callee(self, call: expr.Call, operands, ctx) -> expr.Expr | transforms.View:
        self.emit_steps(call, None, ctx)
        return super().visit_callee(call, operands, ctx)

    def visit_T(self, call: expr.Call, operands, ctx) -> expr.Expr | transforms.View:
        self.emit_steps(call, None, ctx)
        return super().visit_T(call, operands, ctx)

    def scalar_cell(self, param, value, ctx) -> expr.Var:
        """A register holding *value*, for the loop-carried scalar *param*."""
        cell_type = replace(param.type, storage=expr.StorageKind.RMEM)
        cell = ctx.builder.allocate(expr.Var(ctx.names.fresh(param.name), type=cell_type))
        ctx.builder.add(core.Evaluate(memory.Fill(), (cell, value)))
        return cell

    def visit_LoopRegion(self, loop: core.LoopRegion, ctx) -> expr.Expr:
        """Lower *loop*, keeping each rank-0 ``UMAT`` ``i64`` slot it carries in a register.

        With more than one such slot, each yielded value first fills a register
        of its own, so each reads the registers as the iteration leaves them.
        """
        carried_values = []
        for slot, param in enumerate(loop.params[: len(loop.yield_values)]):
            if staged_scalar(param.type):
                if param.type.dtype != transforms.INDEX.dtype:
                    raise transforms.LoweringError(
                        f"{transforms.label(loop)} cannot carry the {param.type.dtype.name} scalar "
                        f"{param.name!r}: a loop carries only i64 scalars"
                        f"{expr.diagnostic_suffix(loop)}"
                    )
                initial = self.visit(loop.args[slot], ctx=ctx, dimension=True)
                self.emit_steps(loop, ("entry", slot), ctx)
                carried = self.scalar_cell(param, initial, ctx)
                self.memo[id(param)] = (param, carried)
                carried_values.append(carried)
                continue
            initial = self.visit(loop.args[slot], ctx=ctx)
            carried = ctx.result(param)
            if analysis.copies_carry_entry(loop, slot, ctx.storage.aliases_of):
                self.emit_steps(loop, ("entry", slot), ctx)
                ctx.builder.transfer(initial, carried, ctx=ctx, source_type=loop.args[slot].type)
            self.memo[id(param)] = (param, carried)
            carried_values.append(carried)
        init = tuple(carried_values)
        induction = expr.Var(loop.induction_var.name, type=transforms.INDEX)
        self.memo[id(loop.induction_var)] = (loop.induction_var, induction)
        metadata = expr.get_metadata(loop, analysis.PipelineMetadata)
        if metadata is None:
            self.emit_steps(loop, None, ctx)
        else:
            self.issuing[id(loop)] = Issuing(
                metadata, induction,
                *(expr.static_dim_value(bound) for bound in (loop.start, loop.extent, loop.step)),
            )
        with ctx.builder.region(
            loop=(
                induction,
                self.visit(loop.start, ctx=ctx, dimension=True),
                self.visit(loop.extent, ctx=ctx, dimension=True),
                self.visit(loop.step, ctx=ctx, dimension=True),
            ),
            owner=loop,
        ) as scope:
            inner = self.on_region_start(loop, ctx)
            self.visit(loop.body, inner)
            scalar = [staged_scalar(param.type) for param in loop.params[: len(init)]]
            yielded = [
                self.visit(value, inner, dimension=scalar[slot])
                for slot, value in enumerate(loop.yield_values)
            ]
            for slot, (source, carried, value) in enumerate(
                zip(loop.yield_values, init, yielded, strict=False)
            ):
                if scalar[slot]:
                    continue
                if analysis.copies_carry_backedge(loop, slot, ctx.storage.aliases_of):
                    self.emit_steps(loop, ("backedge", slot), ctx)
                    ctx.builder.transfer(value, carried, ctx=ctx, source_type=source.type)
            scalars = [slot for slot in range(len(init)) if scalar[slot]]
            if len(scalars) > 1:
                yielded = [
                    self.scalar_cell(loop.params[slot], value, ctx) if scalar[slot] else value
                    for slot, value in enumerate(yielded)
                ]
            for slot in scalars:
                self.emit_steps(loop, ("backedge", slot), ctx)
                ctx.builder.add(core.Evaluate(memory.Fill(), (init[slot], yielded[slot])))
            for counter, one in (
                values for key, values in ctx.builder.stage_counters.items() if key[-1] == id(loop)
            ):
                ctx.builder.add(core.Evaluate(tir.arith.Binary(kind=expr.BinaryKind.ADD), (counter, one, counter)))
            scope.yield_value(
                init[0]
                if len(init) == 1
                else expr.Tuple(init, type=types.TupleType(tuple(value.type for value in init)))
            )
        issuing = self.issuing.pop(id(loop), None)
        if issuing is not None:
            block = ctx.builder.blocks[-1]
            (lowered,) = block.take(len(block.entries) - 1)
            self.issue_prologue(issuing, ctx)
            self.emit_steps(loop, None, ctx)
            ctx.builder.add(lowered)
        return scope.result

    def visit_InsertSlice(self, call: expr.Call, operands, ctx) -> expr.Expr:
        tgt, update = operands[:2]
        result = ctx.result(call)
        if analysis.copies_insert_slice_base(call, ctx.storage.aliases_of):
            self.emit_steps(call, "base", ctx)
            ctx.builder.transfer(tgt, result, ctx=ctx, source_type=call.args[0].type)
        if not analysis.copies_insert_slice_update(call, ctx.storage.aliases_of):
            return result
        starts, desired = ctx.storage.window(
            result,
            update.type,
            tuple(
                self.visit(value, ctx=ctx, dimension=True)
                for value in (
                    call.args[2].elements
                    if isinstance(call.args[2], expr.Tuple)
                    else (call.args[2], *(dim.i64_const(0) for _ in result.type.shape[1:]))
                )
            ),
        )
        self.emit_steps(call, "update", ctx)
        ctx.builder.transfer(
            update,
            result,
            starts=starts,
            sizes=tuple(update.type.shape),
            desired=desired,
            ctx=ctx,
            source_type=call.args[1].type,
        )
        return result

    def fill(self, call: expr.Call, ctx) -> expr.Expr:
        """Declare *call*'s result and fill it with the call's value, else zero."""
        result = ctx.result(call)
        scalar = expr.Constant(
            getattr(call.target, "value", 0.0), type=types.TensorType.from_scalar(call.type.dtype)
        )
        self.emit_steps(call, None, ctx)
        ctx.builder.transfer(scalar, result, op=memory.Fill(), ctx=ctx)
        return result

    def visit_Zeros(self, call: expr.Call, operands, ctx) -> expr.Expr | transforms.View:
        return self.fill(call, ctx)

    def visit_FullLike(self, call: expr.Call, operands, ctx) -> expr.Expr | transforms.View:
        return self.fill(call, ctx)

    def default_visit_T(self, call: expr.Call, op, operands, ctx, emit=None) -> expr.Expr:
        """Issue *op* once in its owner region, or once at each serial tile on its execution mesh.

        *emit* adds one issue from the op and its operands in place of a bare
        ``Evaluate``.
        """
        emit = emit or (lambda issued_op, issued: ctx.builder.add(core.Evaluate(issued_op, issued)))
        issue = self.prepare_operands(call, op, operands, ctx)
        if analysis.required_execution_mesh(op) is None:
            self.issue_in_owner(call, op, issue, ctx, emit)
        else:
            locals_ = self.local_operands(op, issue, ctx)
            self.issue_at_points(call, op, issue, locals_, ctx, emit)
        return self.result_value(call, issue)

    def visit_T_TiledMma(self, call, op, operands, ctx):
        def emit(issued_op, issued):
            if isinstance(op.atom, nn.wgmma.Wgmma):
                for value in issued[1:3]:
                    if value.type.storage is expr.StorageKind.SMEM:
                        self.check_shared_alignment(value, 16, "WGMMA", ctx)
            ctx.builder.add(core.Evaluate(issued_op, issued))

        return self.default_visit_T(call, op, operands, ctx, emit)

    def origin(self, value, ctx):
        """The storage root and complete element displacement of one address recipe.

        PtrOf strips a composed layout's offset because its data pointer stays
        at the base. TensorView restores the new layout's offset. Plain Slice
        moves the pointer; composed Slice replaces the complete layout offset.
        """
        if isinstance(value, transforms.View):
            root, offset = self.origin(value.base, ctx)
            layout = tensor_layout(value.base.type)
            if isinstance(layout, types.ComposedLayout):
                offset = services.simplify_dim("sub", (offset, layout.offset))
            elif not value.whole_tensor:
                offset = services.simplify_dim("add", (offset, layout(value.starts)))
            return root, services.simplify_dim("add", (offset, layout_offset(value)))
        if isinstance(value, expr.Var):
            for block in reversed(ctx.builder.blocks):
                for entry in reversed(block.entries):
                    if isinstance(entry, tuple) and entry[0] is value:
                        return self.origin(entry[1], ctx)
            return value, layout_offset(value)
        if isinstance(value, expr.Constant):
            return value, 0
        if isinstance(value, expr.Tuple):
            origins = tuple(self.origin(item, ctx) for item in value.elements)
            if origins:
                offset = services.normalize_dim(origins[0][1])
                if all(services.normalize_dim(other) == offset for _, other in origins):
                    root = origins[0][0]
                    return (root if all(other is root for other, _ in origins) else value), offset
        if isinstance(value, expr.Call):
            if isinstance(value.target, hir.tensor.TupleGetItem):
                return self.origin(value.args[0], ctx)
            if isinstance(value.target, memory.TensorView):
                root, offset = self.origin(value.args[0], ctx)
                return root, services.simplify_dim("add", (offset, layout_offset(value)))
            if isinstance(value.target, memory.PtrOf):
                root, offset = self.origin(value.args[0], ctx)
                return root, services.simplify_dim("sub", (offset, layout_offset(value.args[0])))
            if isinstance(value.target, hir.tensor.Slice):
                base = value.args[0]
                root, offset = self.origin(base, ctx)
                layout = tensor_layout(base.type)
                if isinstance(layout, types.ComposedLayout):
                    offset = services.simplify_dim("sub", (offset, layout.offset))
                    delta = layout_offset(value)
                else:
                    delta = layout(tuple(value.args[1].elements))
                return root, services.simplify_dim("add", (offset, delta))
        raise transforms.LoweringError("cannot resolve tensor storage origin")

    def tensor_map_operand(self, global_, global_type, shared_type, ctx):
        """Check the selected box and record the host descriptor, keeping element units."""
        if ctx.function is not convert_hir_to_tir.device_root(ctx.module):
            raise transforms.LoweringError("TMA in a callee is unsupported: global provenance root must be a kernel parameter")
        try:
            root, start = self.origin(global_, ctx)
        except transforms.LoweringError as error:
            raise transforms.LoweringError("TMA global operand provenance root must be a kernel parameter") from error
        parameters = (*ctx.parameters.values(), *ctx.storage.scratch[0], *(output for _, output in ctx.outputs))
        if not any(root is parameter for parameter in parameters):
            raise transforms.LoweringError("TMA global operand provenance root must be a kernel parameter")
        start = dim.as_dimension(services.normalize_dim(start))
        root_layout = types.plain_layout(tensor_layout(root.type))
        while isinstance(root_layout, types.ShardLayout):
            root_layout = root_layout.layout
        if not isinstance(root_layout, types.Layout):
            raise transforms.LoweringError(f"TMA global root must have a plain strided layout, got {root_layout}")
        root_extents = types.flatten_to_tuple(root_layout.shape)
        root_strides = types.flatten_to_tuple(root_layout.strides)
        if any(
            expr.static_dim_value(extent) != 1
            and (static_stride := expr.static_dim_value(stride)) is not None
            and static_stride < 0
            for extent, stride in zip(root_extents, root_strides, strict=True)
        ):
            raise transforms.LoweringError(f"TMA global strides must be nonnegative, got {root_layout.strides}")
        if any(expr.static_dim_value(extent) == 0 for extent in root_extents):
            elements = 0
        else:
            root_span = types.cosize(root_layout)
            root_offset = layout_offset(root)
            if root_offset == 0:
                elements = root_span
            elif isinstance(root_offset, int) and isinstance(root_span, int):
                elements = root_offset + root_span
            else:
                elements = services.simplify_dim("add", (root_offset, root_span))
            elements = services.normalize_dim(elements)
        bounds = services.dim_range(elements)
        if bounds is None:
            raise transforms.LoweringError("TMA kernel parameter element span has no upper bound")
        if bounds[1] - 1 > 2**31 - 1:
            raise transforms.LoweringError("TMA kernel parameter element span exceeds INT_MAX")
        start_bounds = services.dim_range(start)
        if start_bounds is not None and (start_bounds[0] < -(2**31) or start_bounds[1] - 1 > 2**31 - 1):
            raise transforms.LoweringError("TMA start does not fit in 32 bits")
        runs, swizzle = cuda_memory.copy_async_tensor.tensor_map_box(shared_type)
        global_layout = types.plain_layout(tensor_layout(global_type))
        inner, steps = {}, {}
        for run in sorted(runs, key=lambda run: (run.axis, -run.mode)):
            coordinate = [0] * len(global_type.shape)
            coordinate[run.axis] = inner.get(run.axis, 1)
            steps[id(run)] = global_layout(tuple(coordinate)) - global_layout((0,) * len(coordinate))
            inner[run.axis] = coordinate[run.axis] * run.extent
        box = tuple(run.extent for run in runs)
        strides = tuple(steps[id(run)] for run in runs)
        if strides[0] != 1:
            raise transforms.LoweringError(f"TMA leading global stride must be 1, got {strides[0]}")
        if any(
            (static_stride := expr.static_dim_value(stride)) is not None and static_stride < 0
            for stride in strides[1:]
        ):
            raise transforms.LoweringError(f"TMA global strides must be nonnegative, got {strides}")
        span = sum((extent - 1) * stride for extent, stride in zip(box[1:], strides[1:], strict=True))
        leading = (
            elements - span
            if isinstance(elements, int) and isinstance(span, int)
            else services.normalize_dim(services.simplify_dim("sub", (elements, span)))
        )
        leading_bounds = services.dim_range(leading)
        if leading_bounds is not None and leading_bounds[1] - 1 < 1:
            raise transforms.LoweringError(f"TMA leading global dimension must be positive, got {leading}")
        layout = types.Layout((leading, *box[1:]), (1, *strides[1:]))
        for binding in self.map_bindings:
            if binding.root is root and (binding.layout, binding.box, binding.swizzle) == (layout, box, swizzle):
                return binding.parameter, dim.as_dimension(start)
        parameter = expr.Var(ctx.names.fresh(f"{root.name}_map"), type=types.ObjectType("cuda.tensor_map"))
        self.map_bindings.append(TensorMapBinding(parameter, root, layout, box, swizzle))
        return parameter, dim.as_dimension(start)

    def visit_T_CopyAsyncTensor(self, call: expr.Call, op, operands, ctx) -> expr.Expr:
        return self.issue_tensor_map(call, op, operands, ctx)

    def visit_T_CopyReduceAsyncTensor(self, call: expr.Call, op, operands, ctx) -> expr.Expr:
        return self.issue_tensor_map(call, op, operands, ctx)

    def check_shared_alignment(self, value, alignment, instruction, ctx):
        """Refuse a shared window unless its full byte displacement is aligned."""
        _, offset = self.origin(value, ctx)
        offset = services.normalize_dim(offset)
        byte_offset = services.simplify_dim("mul", (offset, value.type.dtype.bit_width // 8))
        remainder = services.normalize_dim(services.simplify_dim("mod", (byte_offset, alignment)))
        if expr.static_dim_value(dim.as_dimension(remainder)) != 0:
            raise transforms.LoweringError(
                f"{instruction} shared window element offset {offset} requires {alignment}-byte alignment"
            )

    def issue_tensor_map(self, call, op, operands, ctx):
        """Replace the scheduled global operand by an explicit map and linear start."""
        issue = self.prepare_operands(call, op, operands, ctx)
        if issue.mesh_scope is None:
            raise transforms.LoweringError(f"{transforms.label(call)} instruction issue has no lexical mesh")
        load = issue.types[0].storage is expr.StorageKind.GMEM
        global_index, shared_index = (0, 1) if load else (1, 0)
        global_ = ctx.storage.operand(issue.operands[global_index][1], issue.types[global_index])
        map_, start = self.tensor_map_operand(global_, global_.type, issue.types[shared_index], ctx)
        with ctx.builder.region(mesh=issue.execution_mesh, binding=expr.Var(ctx.names.fresh("threads"), type=transforms.BINDING)):
            shared = ctx.builder.value(ctx.storage.operand(issue.operands[shared_index][1], issue.types[shared_index], stem="shared_view"), ctx=ctx)
            self.check_shared_alignment(shared, 128, "TMA", ctx)
            args = (map_, start, shared)
            if load:
                plan = expr.get_metadata(self.context.function, analysis.SyncPlanMetadata)
                if plan is None or plan.barriers is None:
                    raise transforms.LoweringError(f"{transforms.label(call)} has no mbarrier words to complete on")
                offset, count = plan.barriers
                type_ = sync.mbarrier_words(count)
                words = ctx.builder.bind(expr.Var(ctx.names.fresh("mbarriers"), type=type_), ctx.storage.view(offset, None, type_))
                lowered = cuda_memory.CopyAsyncTensorTx()
                args = (*args, words)
            elif isinstance(op, cuda_memory.CopyReduceAsyncTensor):
                lowered = cuda_memory.CopyReduceAsyncTensorStore(kind=op.kind)
            else:
                lowered = cuda_memory.CopyAsyncTensorStore()
            self.emit_steps(call, "issue", ctx)
            ctx.builder.add(core.Evaluate(lowered, args))
            self.emit_steps(call, "after", ctx)
        return self.result_value(call, issue)

    def result_value(self, call: expr.Call, issue: Issue) -> expr.Expr:
        """The value lowering gives *call*: the operand written in place, else its result."""
        result = analysis.result_param(issue.plan.params)
        if result.effect & expr.MemoryEffect.READ:
            return issue.read_values[result.name]
        if issue.written is None:
            raise transforms.LoweringError(f"{transforms.label(call)} produced no addressable result")
        return issue.written

    def prepare_operands(self, call: expr.Call, op, operands, ctx) -> Issue:
        """Project *op*, lower the operands it takes and stage each scalar in a register."""
        mesh = ctx.innermost_mesh()
        plan, type_list, owner = ctx.issues.plan(call, op, mesh)
        params = plan.params
        supplied, produced = analysis.operand_roles(call, params)
        destination_operand = (
            call.args[params.index(produced[0])]
            if isinstance(call.target, hir.schedule.ScheduleOp) and produced
            else None
        )

        written = ctx.result(call) if produced else None
        read_values = {}
        for index, (param, operand) in enumerate(zip(supplied, call.args, strict=True)):
            value = written if operand is destination_operand else operands[index]
            if (
                not isinstance(call.target, hir.schedule.ScheduleOp)
                and operand.type != type_list[params.index(param)]
            ):
                value = ctx.storage.operand(value, type_list[params.index(param)], whole_tensor=True)
            if staged_scalar(value.type):
                scalar_type = replace(value.type, storage=expr.StorageKind.RMEM)
                scalar = expr.Var(ctx.names.fresh("scalar"), type=scalar_type)
                with ctx.builder.region():
                    ctx.builder.allocate(scalar)
                ctx.builder.add(core.Evaluate(memory.Fill(), (scalar, ctx.builder.value(value, ctx=ctx))))
                value = scalar
            read_values[param.name] = value
        issued_operands: list[tuple[str, expr.Expr | None]] = []
        for param in params:
            value = (
                read_values[param.name]
                if isinstance(call.target, hir.schedule.ScheduleOp) or param.effect & expr.MemoryEffect.READ
                else written
            )
            if value is None:
                raise transforms.LoweringError(f"{transforms.label(call)} has no storage for {param.name}")
            issued_operands.append((param.name, value))

        type_list = tuple(
            replace(type_, storage=expr.StorageKind.RMEM)
            if type_.shape == () and type_.storage is expr.StorageKind.UMAT
            else type_
            for type_ in type_list
        )
        execution_mesh = analysis.execution_mesh_of(op, owner, mesh)
        return Issue(plan, type_list, tuple(issued_operands), read_values, written, mesh, execution_mesh)

    def issue_in_owner(self, call: expr.Call, op, issue: Issue, ctx, emit) -> None:
        """Issue *op* once with its attributes through *emit*, in the region of its owner mesh."""
        if issue.mesh_scope is None:
            raise transforms.LoweringError(f"{transforms.label(call)} instruction issue has no lexical mesh")
        params, type_list = issue.plan.params, issue.types
        with ctx.builder.region(
            mesh=issue.execution_mesh, binding=expr.Var(ctx.names.fresh("threads"), type=transforms.BINDING)
        ):
            issued = []
            for param, (role, value) in zip(params, issue.operands, strict=True):
                desired = type_list[params.index(param)]
                issued.append(
                    ctx.builder.value(
                        ctx.storage.operand(value, desired, stem=f"{role}_view"), ctx=ctx
                    )
                )
            attributes = {
                param.name: getattr(op, param.name)
                for param in expr.schema_of(type(op)).signature
                if param.kind == "attribute"
                and (
                    not param.has_default
                    or getattr(op, param.name) != param.default
                    or param.name == "fill"
                )
            }
            self.emit_steps(call, "issue", ctx)
            emit(type(op)(**attributes), tuple(issued))
            self.emit_steps(call, "after", ctx)

    def local_operands(self, op, issue: Issue, ctx) -> list:
        """Each operand as a unit of *op*'s execution mesh holds it, in parameter order.

        An operand is read physically: a topology where it is only Varying is omitted.
        One the first group's lanes hold is held by each group on an issue mesh of
        several groups, ``over_groups``. A local view's type, and the TensorView
        that states it, keep every dimension in normal form. The unit's coordinate
        such a view starts from is a dimension, so it is bound in the rank-0
        unmaterialized type ([types §10](docs/spec/types.md#10-unmaterialized-values)).
        """
        plan, type_list = issue.plan, issue.types
        required = analysis.required_execution_mesh(op)
        execution_mesh, _ = utils.find_execution_mesh(issue.execution_mesh, required)
        for region in ctx.builder.blocks[:-1]:
            for key, value in region.views.items():
                ctx.builder.blocks[-1].views.setdefault(key, value)
        locals_ = []
        mesh_coordinates = {}
        for (role, value), type_, rest in zip(issue.operands, type_list, plan.rests, strict=True):
            base = ctx.builder.value(ctx.storage.operand(value, type_, whole_tensor=True), ctx=ctx)
            binding_mesh = rest.mesh if isinstance(rest, types.ShardLayout) else execution_mesh
            _, dropped = utils.find_execution_mesh(binding_mesh, required)
            held = types.shard_layout_of(base.type.layout)
            source = None if held is None else types.shard_layout_of(utils.physical_layout(held))
            attrs = (
                list(source.attrs)
                if source is not None
                else [types.Broadcast()] * len(utils.axis_keys(binding_mesh))
            )
            coords = [None] * len(attrs)
            for mesh_axis, (topology, name) in enumerate(utils.axis_keys(binding_mesh)[:dropped]):
                attr = rest.attrs[mesh_axis]
                attrs[mesh_axis] = attr
                coordinate = 0
                if isinstance(attr, types.Split) and not ctx.target.storage_owners.private(
                    type_.storage, topology
                ):
                    key = id(binding_mesh), mesh_axis
                    if key not in mesh_coordinates:
                        index = types.TensorType.from_umat_scalar()
                        axis = (dim.i64_const(mesh_axis),)
                        coord = expr.Call(dim.MeshCoord(mesh=binding_mesh), axis, type=index)
                        mesh_coordinates[key] = ctx.builder.bind(
                            expr.Var(ctx.names.fresh("coord"), type=index), coord
                        )
                    coordinate = mesh_coordinates[key]
                coords[mesh_axis] = coordinate
            address = source.layout if source is not None else utils.address_layout(base.type.layout)
            local, offset = types.local_layout(
                types.ShardLayout(address, tuple(attrs), binding_mesh), base.type.shape, tuple(coords)
            )
            if any(isinstance(attr, types.Split) for attr in attrs[:dropped]):
                primitive = local.layout if isinstance(local, types.ShardLayout) else local
                outer = types.plain_layout(primitive)
                local_shape = tuple(prod(types.flatten_to_tuple(mode)) for mode in outer.shape)
                if not any(isinstance(mode, tuple) for mode in types.plain_layout(address).shape):
                    flat = types.flatten(outer)
                    primitive = (
                        replace(primitive, outer=flat)
                        if isinstance(primitive, types.ComposedLayout)
                        else flat
                    )
                if offset:
                    primitive = types.make_composed_layout(None, offset, primitive)
                local = (
                    analysis.over_groups(replace(local, layout=primitive), issue.execution_mesh)
                    if source is not None and isinstance(local, types.ShardLayout)
                    else primitive
                )
                local_type = dim.canonicalize_dims(replace(base.type, shape=local_shape, layout=local))
                pointer_type = types.PointerType(base.type.dtype, base.type.storage)
                pointer = ctx.builder.bind(
                    expr.Var(ctx.names.fresh(f"{role}_pointer"), type=pointer_type),
                    expr.Call(memory.PtrOf(), (base,), type=pointer_type),
                )
                base = transforms.tensor_view(pointer, local_type)
            locals_.append(base)
        return locals_

    def issue_at_points(self, call: expr.Call, op, issue: Issue, locals_, ctx, emit) -> None:
        """Issue *op* through *emit* at each serial tile ``IssuePlan.points`` gives.

        The issue runs in the issuing region. A point is the operand windows of
        one serial tile, not a unit of the execution mesh. Each window is held as
        ``local_operands`` holds its operand.
        """
        with ctx.builder.region(
            mesh=issue.execution_mesh, binding=expr.Var(ctx.names.fresh("threads"), type=transforms.BINDING)
        ):
            locals_ = [
                ctx.builder.bind(expr.Var(ctx.names.fresh(f"{role}_local"), type=base.type), base)
                if isinstance(base, expr.Call) and isinstance(base.target, memory.TensorView)
                else base
                for (role, _), base in zip(issue.operands, locals_, strict=True)
            ]
            for windows in ctx.issues.points(issue.plan):
                issued = []
                for (role, _), base, desired, starts in zip(
                    issue.operands, locals_, issue.plan.tiles, windows, strict=True
                ):
                    if isinstance(desired, types.TensorType):
                        desired = replace(desired, layout=analysis.over_groups(desired.layout, issue.execution_mesh))
                    item = ctx.storage.issue_window(base, desired, starts, ctx.builder.loops)
                    issued.append(
                        ctx.builder.bind(expr.Var(ctx.names.fresh(f"{role}_view"), type=item.type), item)
                        if isinstance(item, expr.Call)
                        else item
                    )
                self.emit_steps(call, "issue", ctx)
                emit(op, tuple(issued))
            self.emit_steps(call, "after", ctx)


@target.bind(cuda_target.Target, transforms.ConvertHIRToTIR)
class CudaConvertHIRToTIR(transforms.ConvertHIRToTIR):
    """Lower scheduled HIR with the visitor that emits the sync steps."""

    visitor = CudaLowering
    analyses = ("memory", "sync")

    def run(self, module):
        module = super().run(module)
        contexts = valuation.collect_functions(module)
        if not any(expr.get_metadata(ctx.function, TensorMapBindings) is not None for ctx in contexts.values()):
            return module
        rewritten = {}
        for ctx in contexts.values():
            function = ctx.function
            if not isinstance(function, core.PrimFunction):
                continue
            statements = []
            names = convert_hir_to_tir.Names({parameter.name for parameter in function.params})
            for stmt in function.body.body:
                if not isinstance(stmt, core.Evaluate) or not isinstance(stmt.callable, tir.launch.Launch):
                    statements.append(stmt)
                    continue
                kernel = core.resolve(ctx.module, stmt.args[0])[1]
                record = expr.get_metadata(kernel, TensorMapBindings)
                maps = []
                for tensor_index, binding in () if record is None else record.bindings:
                    tensor = stmt.args[7 + tensor_index]
                    map_ = expr.Var(names.fresh(binding.parameter.name), type=binding.parameter.type)
                    sources = {}
                    for parameter, actual in zip(kernel.params, stmt.args[7:]):
                        if isinstance(parameter.type, types.TensorType):
                            for axis, dimension in enumerate(parameter.type.shape):
                                if isinstance(dimension, expr.DimVar):
                                    sources[id(dimension)] = (actual, axis)
                    mutator = tir.launch.LaunchExtentMutator(sources, tir.launch.DIM_OPS, transforms.INDEX, core.ShapeOf)
                    layout = types.Layout(
                        tuple(
                            mutator.visit(dimension) if isinstance(dimension, (expr.Expr, expr.DimVar)) else dimension
                            for dimension in binding.layout.shape
                        ),
                        binding.layout.strides,
                    )
                    call = expr.Call(cuda_memory.TensorMap(layout=layout, box=binding.box, swizzle=binding.swizzle), (tensor,), type=map_.type)
                    call.attach_metadata(expr.BindingMetadata(map_.name))
                    statements.append(core.LetStmt(map_, call))
                    maps.append(map_)
                statements.append(replace(stmt, args=(*stmt.args, *maps)))
            rewritten[id(function)] = replace(function, body=core.Sequential(tuple(statements)))
        for node in core.module_definition_order(module):
            node.replace_functions(rewritten.get(id(fn), fn) for fn in node.functions)
        for ctx in valuation.collect_functions(module).values():
            ctx.function.detach_metadata(TensorMapBindings)
        return module


__all__ = ["CudaConvertHIRToTIR", "CudaLowering"]
