"""Issue ANE instructions: the target half of HIR-to-TIR lowering."""

from dataclasses import dataclass, replace

from tilefoundry import analysis, target
from tilefoundry.ir import core, expr, hir
from tilefoundry.passes import transforms
from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane import target as ane_target


@dataclass(frozen=True)
class L2Offset(expr.IRMetadata):
    """A scheduled HIR allocation's byte offset in the ANE's L2."""

    offset: int


@dataclass(frozen=True)
class OutputNames(expr.IRMetadata):
    """Names of the ordered DMA outputs, for callers binding them by name."""

    names: tuple[str, ...]


class Lowering(transforms.Lowering):
    """The core lowering, issuing each ANE instruction once in the engine's region."""

    def __post_init__(self) -> None:
        """Apply pinned L2 offsets before codegen validates the encoded accesses."""
        super().__post_init__()
        answers = self.context.storage.answers
        placed = {}
        for leaf, answer in answers.items():
            pin = expr.get_metadata(leaf.expr, L2Offset)
            if pin is None:
                continue
            root = answer.chain[-1]
            if leaf != root or leaf.expr.type.storage is not expr.StorageKind.SMEM or len(answer.offsets) != 1:
                raise transforms.LoweringError("ANE L2 offsets require a single SMEM allocation root")
            if type(pin.offset) is not int or not 0 <= pin.offset < isa.dma.L2_CAPACITY or pin.offset % isa.L2_ROW_ALIGN:
                raise transforms.LoweringError("ANE L2 offset must be aligned and inside L2")
            placed[leaf] = replace(answer, offsets=(pin.offset,))
        answers.update(placed)

    def run(self):
        lowered = super().run()
        outputs = expr.get_metadata(self.context.function, OutputNames)
        if outputs is not None:
            split = len(lowered.params) - lowered.output_count
            names = (*(param.name for param in lowered.params[:split]), *outputs.names)
            if len(names) != len(lowered.params) or len(set(names)) != len(names):
                raise transforms.LoweringError("ANE output names must be distinct from each other and the inputs")
            for param, name in zip(lowered.params[split:], outputs.names, strict=True):
                param.relabel(name)
        return lowered

    def default_visit_T(self, call: expr.Call, op, operands, ctx) -> expr.Expr:
        if not expr.get_registered_name(type(op)).startswith("T.ane."):
            return super().default_visit_T(call, op, operands, ctx)
        mesh = ctx.innermost_mesh()
        if mesh is None:
            raise transforms.LoweringError(
                f"{transforms.label(call)} instruction issue has no lexical mesh"
            )
        plan, type_list, owner = ctx.issues.plan(call, op, mesh)
        params = plan.params
        (destination,) = (param for param in params if param.effect & expr.MemoryEffect.WRITE)
        scheduled = isinstance(call.target, hir.schedule.ScheduleOp)
        supplied = (
            params if scheduled else tuple(p for p in params if p.effect & expr.MemoryEffect.READ)
        )
        values = {param.name: value for param, value in zip(supplied, operands, strict=True)}
        if destination.name not in values:
            values[destination.name] = ctx.result(call)
        with ctx.builder.region(
            mesh=owner, binding=expr.Var(ctx.names.fresh("engine"), type=transforms.BINDING)
        ):
            issued = tuple(
                ctx.builder.value(
                    ctx.storage.operand(values[param.name], type_, stem=f"{param.name}_view"),
                    ctx=ctx,
                )
                for param, type_ in zip(params, type_list, strict=True)
            )
            ctx.builder.add(core.Evaluate(op, issued))
        return values[destination.name]

    def visit_LoopRegion(self, loop: core.LoopRegion, ctx):
        """Lower the loop body once, using the storage assigned to its carried tensors."""
        carried = []
        for param, initial, yielded in loop.carries():
            self.visit(initial, ctx)
            edges = (
                (param, analysis.AliasKind.CARRY_INIT, initial),
                (yielded, analysis.AliasKind.CARRY_YIELD, param),
            )
            if not all(
                any(alias.kind is kind and alias.target == core.SSAValue(owner)
                    for alias in ctx.storage.aliases_of(core.SSAValue(source)))
                for source, kind, owner in edges
            ):
                raise transforms.LoweringError("ANE loop carries require in-place updates")
            value = ctx.result(param)
            self.memo[id(param)] = (param, value)
            carried.append(value)
        induction = expr.Var(loop.induction_var.name, type=transforms.INDEX)
        self.memo[id(loop.induction_var)] = (loop.induction_var, induction)
        bounds = tuple(self.visit(bound, ctx=ctx, dimension=True) for bound in (loop.start, loop.extent, loop.step))
        with ctx.builder.region(loop=(induction, *bounds), owner=loop) as scope:
            inner = self.on_region_start(loop, ctx)
            body = self.visit(loop.body, inner)
            for value in loop.yield_values:
                self.visit(value, inner)
            if not carried:
                scope.yield_value(body)
            elif len(carried) == 1:
                scope.yield_value(carried[0])
            else:
                scope.yield_value(hir.tensor.pack(tuple(carried)))
        return scope.result

    def visit_InsertSlice(self, call: expr.Call, operands, ctx) -> expr.Expr:
        """Return the destination a ``T.ane.store`` already wrote the update's window of.

        The engine copies nothing, so the result must share the destination's storage
        and the update must sit in the result's window.
        """
        result = core.SSAValue(call)
        placed = (
            (result, analysis.AliasKind.INSERT_SLICE, core.SSAValue(call.args[0])),
            (core.SSAValue(call.args[1]), analysis.AliasKind.WINDOW, result),
        )
        if not all(
            any(alias.kind is kind and alias.target == owner for alias in ctx.storage.aliases_of(value))
            for value, kind, owner in placed
        ):
            raise transforms.LoweringError(
                f"{transforms.label(call)} needs a copy; store the update into the window instead"
            )
        return ctx.result(call)


@target.bind(ane_target.Target, transforms.ConvertHIRToTIR)
class ConvertHIRToTIR(transforms.ConvertHIRToTIR):
    """Lower scheduled HIR with the visitor that issues ANE instructions."""

    visitor = Lowering


__all__ = ["ConvertHIRToTIR", "L2Offset", "Lowering", "OutputNames"]
