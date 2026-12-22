"""Write the C ABI shared by launcher declarations and definitions."""

from tilefoundry.ir import core

from .context import EmitContext
from .emitter import CppEmitter, dynamic_axes, extent_name


class LauncherEmitter(CppEmitter):
    """Write an external launcher declaration for a resolved device function."""

    def symbol(self, fn: core.ModuleFunction) -> str:
        return f"{self.program.symbols.by_function[id(fn)].symbol}_launch"

    def parameters(self, fn: core.ModuleFunction) -> str:
        declared = [f"long long {unit_id.name}" for unit_id in self.program.unit_ids]
        for param in self.program.symbols.by_function[id(fn)].params:
            declared.append(f"void* {param.name}")
            declared.extend(f"long long {extent_name(param, axis)}" for axis in dynamic_axes(param))
        declared.extend(("int grid_x", "int block_x", "int dynamic_smem"))
        return ", ".join(declared)

    def visit_PrimFunction(self, node: core.PrimFunction, ctx: EmitContext) -> None:
        ctx.emit(f'extern "C" const char* {self.symbol(node)}({self.parameters(node)});')

    visit_Function = visit_PrimFunction


__all__ = ["LauncherEmitter"]
