"""Write the kernel of one CUDA function."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import core, expr, types

from .abi import OBJECT_CPP, dtype_to_cpp
from .context import Context
from .launcher import PLACEMENT, PLACEMENT_CTYPE
from .tir import memory, stmts


class CudaEmitter(codegen.CppEmitter):
    """Write CUDA kernels."""

    def context(self, **state) -> Context:
        return Context(self, **state)

    def visit_PrimFunction(self, node: core.PrimFunction, ctx: Context) -> None:
        declared = [f"{PLACEMENT_CTYPE} {PLACEMENT}"] if ctx.unit_ids else []
        for param in node.params:
            if isinstance(param.type, types.ObjectType):
                declared.append(f"const __grid_constant__ {OBJECT_CPP[param.type.kind]} {param.name}")
                continue
            declared.append(f"{dtype_to_cpp(param.type.dtype.name)}* {param.name}")
            declared.extend(f"int {codegen.extent_name(param, axis)}" for axis in codegen.dynamic_axes(param))
            declared.extend(
                f"long long {codegen.stride_name(param, axis)}"
                for axis in codegen.dynamic_strides(param, ctx.unit_ids)
            )
        with ctx.cpp_scope(f"__global__ void {ctx.symbol}_kernel({', '.join(declared)})"):
            if ctx.unit_ids:
                ctx.emit(f"tilefoundry::placement({PLACEMENT});")
            ctx.bind_extents(node.params)
            self.visit_body(node, ctx)

    def visit_body(self, fn: core.PrimFunction, ctx: Context) -> None:
        """Bind the parameters and write the statements, or branch to a variant."""
        if fn.variants:
            self.visit_variants(fn, ctx)
            return
        for param in fn.params:
            ctx.name_parameter(param)
            if isinstance(param.type, types.ObjectType):
                continue
            pointer = f"cute::make_gmem_ptr({param.name})"
            ctx.emit_declaration(param, memory.tensor_view.tensor_value(pointer, param.type, param.type.layout, ctx))
        if fn.source_file is not None:
            ctx.call_source(fn, fn.params)
        elif fn.body.body:
            self.visit(fn.body, ctx)
        else:
            ctx.emit(f"// TODO: {fn.name}")

    def visit_variants(self, fn: core.PrimFunction, ctx: Context) -> None:
        """Branch on the extent the variants range over; one outside every range traps."""
        for index, variant in enumerate(fn.variants):
            declared = variant.specializations[0]
            subject = ctx.dynamic_extents[declared.dim_var]
            opening = "if" if index == 0 else "else if"
            with ctx.cpp_scope(f"{opening} (({declared.lo} <= {subject}) && ({subject} <= {declared.hi}))"):
                self.visit_body(variant, ctx)
        with ctx.cpp_scope("else"):
            ctx.emit("__trap();")

    def visit_Evaluate(self, node: core.Evaluate, ctx: Context) -> None:
        """Write an op, or a call of a function whose body is C++."""
        if ctx.module is not None and isinstance(node.callable, core.FunctionRef):
            callee = core.resolve(ctx.module, node.callable)[1]
            if callee.source_file is not None:
                ctx.call_source(callee, node.callable.arguments(node.args))
                return
        super().visit_Evaluate(node, ctx)

    def visit_MeshScope(self, node: core.MeshScope, ctx: Context) -> None:
        name = f"{ctx.name_for(node.binding)}_mesh"
        ctx.emit(f"// mesh scope: {stmts.program_topologies(node.mesh)[0].name}")
        with ctx.cpp_scope():
            if stmts.is_dynamic_mesh(node.mesh):
                self.visit(node.body, ctx)
                return
            ctx.emit(f"using {name}_t = {stmts.mesh_type(node.mesh)};")
            ctx.emit(f"constexpr {name}_t {name}{{}};")
            ctx.mesh_scopes.append(node)
            try:
                if isinstance(node.mesh.layout, types.ComposedLayout):
                    with ctx.cpp_scope(f"if (tilefoundry::contains({name}, tilefoundry::unit_ids()))"):
                        self.visit(node.body, ctx)
                else:
                    self.visit(node.body, ctx)
            finally:
                ctx.mesh_scopes.pop()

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

    def visit_DimVar(self, node: expr.DimVar, ctx: Context) -> str:
        """Read the extent supplied by the kernel parameter types."""
        extent = ctx.dynamic_extents.get(node.name)
        if extent is None:
            raise NotImplementedError(f"no kernel parameter states the extent of {node!r}")
        return extent

    def visit_Constant(self, node: expr.Constant, ctx: Context) -> str:
        if isinstance(node.type, types.PointerType):
            cpp_type = dtype_to_cpp(node.type.dtype.name)
            return f"cute::make_smem_ptr(reinterpret_cast<{cpp_type} *>(tilefoundry_smem_base + {node.value}))"
        if isinstance(node.value, float):
            return str(node.value)
        return super().visit_Constant(node, ctx)


__all__ = ["CudaEmitter"]
