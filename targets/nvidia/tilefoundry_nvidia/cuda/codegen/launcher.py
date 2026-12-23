"""Write the CUDA definitions of the C ABI launchers."""

from tilefoundry import codegen
from tilefoundry.ir import core

from .abi import dtype_to_cpp, topology_enumerator

DEFAULT_DYNAMIC_SMEM = 48 * 1024
PLACEMENT_CTYPE = "tilefoundry::Placement"
PLACEMENT = "tilefoundry_placement"


class CudaLauncherEmitter(codegen.LauncherEmitter):
    """Write the host function that launches one kernel."""

    def visit_PrimFunction(self, node: core.PrimFunction, ctx: codegen.EmitContext) -> None:
        """The ``extern "C"`` entry: the geometry it was handed, spent on one launch.

        CUDA grants a kernel 48 KiB of dynamic shared memory unless it opts in to more,
        so a larger request first raises the kernel's limit to what the launch asks for.
        It returns the CUDA error text when the device refuses either step and null
        otherwise, so the host raises without an exception crossing the C ABI.
        """
        kernel = f"{ctx.symbol}_kernel"
        ctx.emit(f'extern "C" const char* {ctx.symbol}_launch({self.parameters(node, ctx)}) {{')
        ctx.indent()
        self.declare_placement(ctx)
        ctx.emit("dim3 grid(grid_x, 1, 1);")
        ctx.emit("dim3 block(block_x, 1, 1);")
        ctx.emit(f"if (dynamic_smem > {DEFAULT_DYNAMIC_SMEM}) {{")
        ctx.indent()
        ctx.emit(
            f"cudaError_t raised = cudaFuncSetAttribute({kernel}, "
            f"cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem);"
        )
        ctx.emit("if (raised != cudaSuccess) return cudaGetErrorString(raised);")
        ctx.dedent()
        ctx.emit("}")
        arguments = self.kernel_arguments(node, ctx)
        ctx.emit(f"{kernel}<<<grid, block, dynamic_smem, nullptr>>>({arguments});")
        ctx.emit("cudaError_t status = cudaGetLastError();")
        ctx.emit("return status == cudaSuccess ? nullptr : cudaGetErrorString(status);")
        ctx.dedent()
        ctx.emit("}")

    def declare_placement(self, ctx: codegen.EmitContext) -> None:
        if not ctx.unit_ids:
            return
        ctx.emit(f"{PLACEMENT_CTYPE} {PLACEMENT}{{}};")
        for unit_id in ctx.unit_ids:
            enumerator = topology_enumerator(unit_id.topology)
            ctx.emit(f"{PLACEMENT}.unit_id[int({enumerator})] = static_cast<int>({unit_id.name});")

    def kernel_arguments(self, fn: core.PrimFunction, ctx: codegen.EmitContext) -> str:
        args = [PLACEMENT] if ctx.unit_ids else []
        for param in fn.params:
            element = dtype_to_cpp(param.type.dtype.name)
            args.append(f"static_cast<{element}*>({param.name})")
            args.extend(f"static_cast<int>({codegen.extent_name(param, axis)})" for axis in codegen.dynamic_axes(param))
        return ", ".join(args)


__all__ = ["PLACEMENT", "PLACEMENT_CTYPE", "CudaLauncherEmitter"]
