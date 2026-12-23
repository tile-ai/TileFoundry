"""Write the kernel of one CUDA function."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import core, expr, types

from .abi import dtype_to_cpp
from .context import Context
from .launcher import PLACEMENT, PLACEMENT_CTYPE
from .tir import memory, stmts, wrap_buffer


class CudaEmitter(codegen.CppEmitter):
    """Write CUDA kernels."""

    def context(self, **state) -> Context:
        return Context(self, **state)

    def visit_PrimFunction(self, node: core.PrimFunction, ctx: Context) -> None:
        declared = [f"{PLACEMENT_CTYPE} {PLACEMENT}"] if ctx.unit_ids else []
        for param in node.params:
            declared.append(f"{dtype_to_cpp(param.type.dtype.name)}* {param.name}")
            declared.extend(f"int {codegen.extent_name(param, axis)}" for axis in codegen.dynamic_axes(param))
        ctx.emit(f"__global__ void {ctx.symbol}_kernel({', '.join(declared)}) {{")
        ctx.indent()
        if ctx.unit_ids:
            ctx.emit(f"tilefoundry::placement({PLACEMENT});")
        ctx.bind_extents(node.params)
        self.visit_body(node, ctx)
        ctx.dedent()
        ctx.emit("}")

    def visit_body(self, fn: core.PrimFunction, ctx: Context) -> None:
        """Bind the parameters and write the statements, or branch to a variant."""
        if fn.variants:
            self.visit_variants(fn, ctx)
            return
        for param in fn.params:
            ctx.register_kernel_param(param)
        for param in fn.params:
            wrap_buffer(param, ctx)
        if fn.body.body:
            self.visit(fn.body, ctx)
        else:
            ctx.emit(f"// TODO: {fn.name}")

    def visit_variants(self, fn: core.PrimFunction, ctx: Context) -> None:
        """Branch on the extent the variants range over; one outside every range traps."""
        for index, variant in enumerate(fn.variants):
            declared = variant.specializations[0]
            subject = ctx.dynamic_extents[declared.dim_var]
            opening = "if" if index == 0 else "} else if"
            ctx.emit(f"{opening} (({declared.lo} <= {subject}) && ({subject} <= {declared.hi})) {{")
            ctx.indent()
            self.visit_body(variant, ctx.frame())
            ctx.dedent()
        ctx.emit("} else {")
        ctx.indent()
        ctx.emit("__trap();")
        ctx.dedent()
        ctx.emit("}")

    def visit_MeshScope(self, node: core.MeshScope, ctx: Context) -> None:
        name = ctx.name_for(node.binding)
        ctx.emit(f"// mesh scope: {stmts.program_topologies(node.mesh)[0].name}")
        is_slice = isinstance(node.mesh.layout, types.ComposedLayout)
        ctx.emit("{")
        ctx.indent()
        if stmts.is_dynamic_mesh(node.mesh):
            inner = ctx.frame()
        else:
            alias = f"{name}_mesh_t"
            mesh_type = stmts.mesh_type(node.mesh)
            inner = ctx.frame(mesh_aliases={id(node.mesh): (alias, mesh_type)})
            inner.emit(f"using {alias} = {mesh_type};")
            inner.emit(f"constexpr {alias} {name}_mesh{{}};")
        if is_slice:
            inner.emit(f"if (tilefoundry::contains({name}_mesh, tilefoundry::unit_ids())) {{")
            inner.indent()
        self.visit(node.body, inner)
        if is_slice:
            inner.dedent()
            inner.emit("}")
        ctx.dedent()
        ctx.emit("}")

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
