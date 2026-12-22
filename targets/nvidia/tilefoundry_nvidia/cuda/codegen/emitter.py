"""Write CUDA kernels, device functions, and launchers for one group."""

from __future__ import annotations

from collections.abc import Callable

from tilefoundry import codegen
from tilefoundry import target as tilefoundry_target
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr, types
from tilefoundry_nvidia.cuda import target as cuda_target

from .abi import check_parameter_names, dtype_to_cpp, materialised_layout
from .context import Context
from .hir import device_function
from .launcher import PLACEMENT, PLACEMENT_CTYPE, CudaLauncherEmitter, kernel_symbol
from .module import CudaLinkableModule, preamble
from .tir import emit_range_dispatch, memory, stmts, wrap_buffer


def reject_omitted_child_weights(module: core.Module) -> None:
    """Reject device calls that depend on implicit child-owner weight injection."""
    contexts = valuation.collect_functions(module)
    selectors = {id(ctx.function): ref.qualified_name for ref, ctx in contexts.items()}

    class Check(core.ExprVisitor[None]):
        def default_visit_leaf(self, node, operands, ctx):
            return None

        def visit_Call(self, call, ctx):
            self.visit_operands(call, ctx)
            inner = ctx.callee_context(call) if ctx is not None else None
            if inner is None or call.target.name is not None:
                return
            callee = inner.function
            weights = [param.name for param in callee.params if param.is_const]
            if weights:
                raise ValueError(
                    f"CUDA skeleton: {selectors[id(ctx.function)]} calls "
                    f"{selectors[id(callee)]} with omitted weights {weights}; "
                    "declare the weights as parameters or call from orchestration"
                )

    for ctx in contexts.values():
        if isinstance(ctx.function, core.Function):
            for function in (ctx.function, *ctx.function.variants):
                if function.body is not None:
                    Check().visit(function.body, ctx)


@tilefoundry_target.bind(cuda_target.Target, codegen.CppEmitter)
class CudaEmitter(codegen.CppEmitter):
    """Write CUDA function bodies and assemble their translation unit."""

    def __init__(self, target, program=None, group=None) -> None:
        super().__init__(target, program, group)
        self.needs_grid_barrier_state = False
        self.device_functions: list[codegen.LinkableFunction] = []
        if program is None:
            return
        emit = program.options.emit
        if emit not in {"full", "skeleton"}:
            raise tilefoundry_target.UnsupportedCapabilityError(
                f"{tilefoundry_target.summary(target)}: code generator does not support emit={emit!r}"
            )
        for symbol in program.symbols.by_function.values():
            if symbol.target == target:
                check_parameter_names(symbol.export_name, symbol.params)
        if emit == "skeleton":
            if target.device_count is not None:
                raise tilefoundry_target.UnsupportedCapabilityError(
                    f"{tilefoundry_target.summary(target)}: skeleton emission supports only single-device CUDA "
                    "targets without device_count"
                )
            reject_omitted_child_weights(group.owner)
        if not group.functions:
            raise ValueError(f"emit_cuda_module: module {group.owner.name!r} has no CUDA device kernels")

    def context(self) -> Context:
        return Context(self, self.program)

    def visit_PrimFunction(self, node: core.PrimFunction, ctx: Context | None = None) -> None:
        self.write_kernel(node, self.write_prim_body)

    def write_prim_body(self, fn: core.PrimFunction, ctx: Context) -> None:
        ctx.bind_extents(fn.params)
        if fn.variants:
            emit_range_dispatch(fn, ctx, self.write_prim_body)
            return
        for param in fn.params:
            ctx.register_kernel_param(param)
        for param in fn.params:
            wrap_buffer(param, ctx)
        if self.program.options.emit == "skeleton":
            ctx.emit(f"// TODO: {fn.name}")
        else:
            self.visit(fn.body, ctx)

    def visit_Function(self, node: core.Function, ctx: Context | None = None) -> None:
        for fn in (node, *node.variants):
            definition = self.context()
            device_function(fn, definition)
            self.device_functions.append(codegen.LinkableFunction(fn.name, "", definition.source()))
        self.write_kernel(node, self.write_hir_body)

    def write_hir_body(self, fn: core.Function, ctx: Context) -> None:
        symbols = self.program.symbols.by_function
        params = symbols[id(fn)].params
        ctx.bind_extents(params)
        for param in params:
            wrap_buffer(param, ctx)
        arguments = ", ".join(f"{param.name}_tensor" for param in params)
        if fn.variants:
            emit_range_dispatch(
                fn, ctx, lambda variant, inner: inner.emit(f"{symbols[id(variant)].symbol}({arguments});")
            )
        else:
            ctx.emit(f"{symbols[id(fn)].symbol}({arguments});")

    def write_kernel(self, fn: core.ModuleFunction, write_body: Callable) -> None:
        ctx = self.context()
        symbol = self.program.symbols.by_function[id(fn)]
        declared = [f"{PLACEMENT_CTYPE} {PLACEMENT}"] if self.program.unit_ids else []
        for param in symbol.params:
            declared.append(f"{dtype_to_cpp(param.type.dtype.name)}* {param.name}")
            declared.extend(f"int {codegen.extent_name(param, axis)}" for axis in codegen.dynamic_axes(param))
            layout = materialised_layout(param.type.layout)
            if isinstance(layout, types.ShardLayout):
                declared.append(f"{stmts.mesh_type(layout.mesh)} {param.name}_mesh")
        ctx.emit(f"__global__ void {kernel_symbol(symbol.symbol)}({', '.join(declared)}) {{")
        ctx.indent()
        if self.program.unit_ids:
            ctx.emit(f"tilefoundry::placement({PLACEMENT});")
        write_body(fn, ctx)
        ctx.dedent()
        ctx.emit("}")
        ctx.blank()

        declaration = codegen.LauncherEmitter(self.target, self.program)
        declaration_ctx = declaration.context()
        declaration.visit(fn, declaration_ctx)
        launcher = CudaLauncherEmitter(self.target, self.program)
        launcher.visit(fn, ctx)
        self.functions.append(codegen.LinkableFunction(fn.name, declaration_ctx.source(), ctx.source()))
        self.needs_grid_barrier_state |= bool(ctx.grid_barrier_requests)

    def visit_MeshScope(self, node: core.MeshScope, ctx: Context) -> None:
        stmts.mesh_scope.emit_mesh_scope(node, ctx, self.visit)

    def visit_Allocate(self, node: core.Allocate, ctx: Context) -> None:
        memory.alloc_tensor.emit_allocate(node, ctx)

    def visit_Tuple(self, node: expr.Tuple, ctx: Context) -> str:
        """Render a homogeneous array or a heterogeneous tuple value."""
        elements = node.elements
        rendered = tuple(ctx.expr(element) for element in elements)
        values = ", ".join(rendered)
        if elements and all(element.type == elements[0].type for element in elements[1:]):
            return f"cute::array<decltype({rendered[0]}), {len(elements)}>{{{values}}}"
        return f"cute::make_tuple({values})"

    def finish(self) -> CudaLinkableModule:
        launches = {
            id(edge.callee): ((edge.grid_x, 1, 1), (edge.block_x, 1, 1))
            for edge in self.program.launch_edges
        }
        header = preamble(
            self.group.functions, launches, self.program.topology_domains, self.needs_grid_barrier_state,
        )
        return CudaLinkableModule(
            target="cuda",
            language="cu",
            preamble=header,
            functions=(*self.device_functions, *self.functions),
            gpu_architecture=self.target.architecture.gpu_architecture,
            gpu_code=self.target.architecture.gpu_code,
        )

    def visit_Var(self, var: expr.Var, ctx: Context) -> str:
        name = ctx.name_for(var)
        return f"{name}_tensor" if ctx.is_kernel_param(var) else name

    def visit_Constant(self, node: expr.Constant, ctx: Context) -> str:
        if isinstance(node.type, types.PointerType):
            cpp_type = dtype_to_cpp(node.type.dtype.name)
            return f"cute::make_smem_ptr(reinterpret_cast<{cpp_type} *>(tilefoundry_smem_base + {node.value}))"
        if isinstance(node.value, float):
            return str(node.value)
        return super().visit_Constant(node, ctx)


__all__ = ["CudaEmitter"]
