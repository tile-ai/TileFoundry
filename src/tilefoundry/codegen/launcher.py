"""Write the C ABI shared by launcher declarations and definitions."""

from tilefoundry.ir import core, types, utils

from .context import EmitContext
from .emitter import CppEmitter, dynamic_axes, extent_name, stride_name


class LauncherEmitter(CppEmitter):
    """Write an external launcher declaration for a resolved device function."""

    def parameters(self, fn: core.PrimFunction) -> str:
        declared = []
        for param in fn.params:
            pointer = "const void*" if isinstance(param.type, types.ObjectType) else "void*"
            declared.append(f"{pointer} {param.name}")
            declared.extend(f"long long {extent_name(param, axis)}" for axis in dynamic_axes(param))
            declared.extend(f"long long {stride_name(param, mode)}" for mode in utils.dynamic_strides(param.type))
        declared.extend(("int grid_x", "int block_x", "int dynamic_smem"))
        return ", ".join(declared)

    def visit_PrimFunction(self, node: core.PrimFunction, ctx: EmitContext) -> None:
        ctx.emit(f'extern "C" const char* {ctx.symbol}_launch({self.parameters(node)});')


__all__ = ["LauncherEmitter"]
