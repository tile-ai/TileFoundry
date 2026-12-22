"""Write CUDA kernels, device functions, and launchers for one group."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager

from tilefoundry import codegen
from tilefoundry import target as tilefoundry_target
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr, types
from tilefoundry_nvidia.cuda import target as cuda_target

from .abi import ALLOCATION_BYTES, check_parameter_names, dtype_to_cpp, materialised_layout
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
        self.mesh_aliases: dict[int, tuple[str, str]] = {}
        self.dynamic_extents: dict[str, str] = {}
        self.next_barrier_id = 1
        self.needs_grid_barrier_state = False
        self.names_smem_base = False
        self.declarations: list[str] = []
        self.device_definitions: list[str] = []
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

    def visit_PrimFunction(self, node: core.PrimFunction, ctx=None) -> None:
        self.write_kernel(node, self.write_prim_body)

    def write_prim_body(self, fn: core.PrimFunction) -> None:
        self.bind_extents(fn.params)
        if fn.variants:
            emit_range_dispatch(fn, self, self.write_prim_body)
            return
        for param in fn.params:
            self.register_kernel_param(param)
        for param in fn.params:
            wrap_buffer(param, self)
        if self.program.options.emit == "skeleton":
            self.emit(f"// TODO: {fn.name}")
        else:
            self.visit(fn.body)

    def visit_Function(self, node: core.Function, ctx=None) -> None:
        self.device_definitions.extend(device_function(fn, self) for fn in (node, *node.variants))
        self.write_kernel(node, self.write_hir_body)

    def write_hir_body(self, fn: core.Function) -> None:
        symbols = self.program.symbols.by_function
        params = symbols[id(fn)].params
        self.bind_extents(params)
        for param in params:
            wrap_buffer(param, self)
        arguments = ", ".join(f"{param.name}_tensor" for param in params)
        if fn.variants:
            emit_range_dispatch(
                fn, self, lambda variant: self.emit(f"{symbols[id(variant)].symbol}({arguments});")
            )
        else:
            self.emit(f"{symbols[id(fn)].symbol}({arguments});")

    def write_kernel(self, fn: core.ModuleFunction, write_body: Callable) -> None:
        self.reset_function()
        self.mesh_aliases.clear()
        self.dynamic_extents.clear()
        self.next_barrier_id = 1
        symbol = self.program.symbols.by_function[id(fn)]
        declared = [f"{PLACEMENT_CTYPE} {PLACEMENT}"] if self.program.unit_ids else []
        for param in symbol.params:
            declared.append(f"{dtype_to_cpp(param.type.dtype.name)}* {param.name}")
            declared.extend(f"int {codegen.extent_name(param, axis)}" for axis in codegen.dynamic_axes(param))
            layout = materialised_layout(param.type.layout)
            if isinstance(layout, types.ShardLayout):
                declared.append(f"{stmts.mesh_type(layout.mesh)} {param.name}_mesh")
        self.emit(f"__global__ void {kernel_symbol(symbol.symbol)}({', '.join(declared)}) {{")
        self.indent()
        if self.program.unit_ids:
            self.emit(f"tilefoundry::placement({PLACEMENT});")
        self.declare_smem_base(lambda emitter: write_body(fn))
        self.dedent()
        self.emit("}")
        self.blank()

        declaration = codegen.LauncherEmitter(self.target, self.program)
        declaration.visit(fn)
        self.declarations.extend(declaration.lines)
        launcher = CudaLauncherEmitter(self.target, self.program)
        launcher.visit(fn)
        self.lines.extend(launcher.lines)
        self.blank()

    def visit_MeshScope(self, node: core.MeshScope, ctx=None) -> None:
        stmts.mesh_scope.emit_mesh_scope(node, self)

    def visit_Allocate(self, node: core.Allocate, ctx=None) -> None:
        memory.alloc_tensor.emit_allocate(node, self)

    def visit_Tuple(self, node: expr.Tuple, ctx=None) -> str:
        """Render a homogeneous array or a heterogeneous tuple value."""
        elements = node.elements
        rendered = tuple(self.expr(element) for element in elements)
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
        text = "\n\n".join((
            header.rstrip("\n"), *self.declarations, *self.device_definitions, self.source().rstrip("\n"),
        ))
        return CudaLinkableModule(
            target="cuda",
            language="cu",
            source=text + "\n",
            gpu_architecture=self.target.architecture.gpu_architecture,
            gpu_code=self.target.architecture.gpu_code,
        )

    def declare_smem_base(self, write: Callable[[CudaEmitter], None]) -> None:
        """Run *write*, declaring the dynamic shared-memory base ahead of it if it names the base.

        The base addresses the kernel's whole dynamic shared memory, so it is
        declared once before the first statement, where every later scope can
        reach it.
        """
        self.names_smem_base = False
        body = self.capture(write)
        if self.names_smem_base:
            self.emit(f"extern __shared__ __align__({ALLOCATION_BYTES}) unsigned char smem_base[];")
        if body:
            self.lines.extend(body.split("\n"))

    def smem_base(self) -> str:
        """Name the byte-addressed dynamic shared-memory base."""
        self.names_smem_base = True
        return "smem_base"

    def visit_Var(self, var: expr.Var, ctx=None) -> str:
        name = self.name_for(var)
        return f"{name}_tensor" if self.is_kernel_param(var) else name

    def visit_Constant(self, node: expr.Constant, ctx=None) -> str:
        if isinstance(node.type, types.PointerType):
            cpp_type = dtype_to_cpp(node.type.dtype.name)
            base = self.smem_base()
            return f"cute::make_smem_ptr(reinterpret_cast<{cpp_type} *>({base} + {node.value}))"
        if isinstance(node.value, float):
            return str(node.value)
        return super().visit_Constant(node, ctx)

    def bind_extents(self, params: Iterable[expr.Var]) -> None:
        """Say where the kernel reads the extent of every dimension its types leave open.

        The type is the only record of an open dimension, so the extent beside
        the pointer is where a body reads it; the first parameter naming a
        dimension is the one it is read from.
        """
        for param in params:
            for axis in codegen.dynamic_axes(param):
                dim = param.type.shape[axis]
                self.dynamic_extents.setdefault(dim.name, codegen.extent_name(param, axis))

    def require_grid_barrier_state(self) -> None:
        """Say the module must declare the state a grid barrier waits on."""
        self.needs_grid_barrier_state = True

    @contextmanager
    def nested_mesh_aliases(self):
        """Mesh aliases bound inside the ``with`` end with it."""
        outer = self.mesh_aliases
        self.mesh_aliases = dict(outer)
        try:
            yield
        finally:
            self.mesh_aliases = outer

    def alias_mesh(self, mesh, alias: str, mesh_type: str) -> None:
        """Name *mesh* by *alias*, an alias of its C++ type, for the scope being written."""
        self.mesh_aliases[id(mesh)] = (alias, mesh_type)

    def alloc_barrier_id(self) -> int:
        """Allocate the next named-barrier id for a sub-CTA sync in this kernel.

        Hardware exposes ids 0..15; id 0 is reserved for the whole-CTA barrier,
        so 1..15 are available. Each emitted ``bar.sync`` draws a fresh id; a
        sync op node emits once, so a loop body reuses its id. Raises when a
        single kernel needs more distinct named barriers than the hardware has:
        wrapping would hand two live runs one id, and ``bar.sync`` counts
        arrivals per id, so the first to fill its own count would release the
        other's threads early.
        """
        bid = self.next_barrier_id
        if bid > 15:
            raise ValueError(
                "T.sync: too many distinct named barriers in one kernel "
                "(hardware supports ids 1..15 for sub-CTA sync)"
            )
        self.next_barrier_id = bid + 1
        return bid


__all__ = ["CudaEmitter"]
