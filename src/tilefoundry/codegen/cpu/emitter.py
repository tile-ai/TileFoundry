"""Write the single CPU translation unit containing the host entries."""

from tilefoundry import target as tilefoundry_target
from tilefoundry.codegen import emitter, launcher, linkable_module
from tilefoundry.ir import core
from tilefoundry.target import cpu

from .templates import render


class HostLinkableModule(linkable_module.LinkableModule):
    """The host source uses the scaffold's fixed filename."""

    def link(self, project) -> None:
        project.add_source("host.cpp", self.source)


@tilefoundry_target.bind(cpu.Target, emitter.CppEmitter)
class HostEmitter(emitter.CppEmitter):
    """Write CPU host entries and the declarations for their device calls."""

    def __init__(self, target, program, group) -> None:
        super().__init__(target, program, group)
        if program.options.emit not in {"full", "skeleton"}:
            raise tilefoundry_target.UnsupportedCapabilityError(
                f"{tilefoundry_target.summary(target)}: code generator does not support emit={program.options.emit!r}"
            )
        self.declarations: dict[str, None] = {}
        self.launches = {id(edge.launch): edge.callee for edge in program.launch_edges}
        self.entry_declarations: list[str] = []

    def declare_launcher(self, fn) -> str:
        writer = launcher.LauncherEmitter(self.program.targets[id(fn)], self.program)
        writer.visit(fn)
        self.declarations[writer.source().rstrip("\n")] = None
        return writer.symbol(fn)

    def visit_PrimFunction(self, node: core.PrimFunction, ctx=None) -> None:
        self.reset_function()
        if not isinstance(node.body, core.Sequential) or not node.body.body:
            raise ValueError(f"emit_host_module: entry {node.name!r} body must contain statements")
        for stmt in node.body.body:
            if not isinstance(stmt, core.Evaluate):
                raise ValueError(f"emit_host_module: expected Evaluate, got {type(stmt).__name__}")
        body = self.capture(lambda scope: scope.visit(node.body))
        name = self.program.symbols.by_function[id(node)]
        params = ", ".join((
            *(f"long long {unit_id.name}" for unit_id in self.program.unit_ids),
            *(f"tvm::ffi::Tensor {param.name}" for param in node.params),
        ))
        self.entry_declarations.append(f"void {name.symbol}({params});")
        self.lines.append(render(
            "cpu_entry.cpp.j2",
            host_symbol=name.symbol,
            params=params,
            body_lines=body.splitlines(),
            entry_name=name.export_name,
        ).rstrip("\n"))

    def visit_ShapeOf(self, node: core.ShapeOf, ctx=None) -> str:
        return f"{node.param.name}.shape()[{node.axis}]"

    def finish(self) -> HostLinkableModule:
        if not self.entry_declarations:
            raise ValueError("emit_host_module: expected at least one CPU host entry")
        preamble = render("cpu_preamble.cpp.j2", launcher_decls=self.declarations)
        source = "\n\n".join((preamble.rstrip("\n"), *self.entry_declarations, *self.lines)) + "\n"
        return HostLinkableModule(target="cpu", language="cpp", source=source)


__all__ = ["HostEmitter"]
