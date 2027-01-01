"""Shared state accumulated while canonical Python source is rendered."""

from __future__ import annotations

import keyword
import re
from contextlib import contextmanager
from dataclasses import dataclass

from tilefoundry import utils
from tilefoundry.ir import types
from tilefoundry.ir import utils as ir_utils

from .mesh_utils import selection_layout


@dataclass(frozen=True)
class MeshBinding:
    """A name the class body or a ``with`` header binds to a mesh.

    *sliced* holds when the ``with`` header loads back as a slice.
    """

    mesh: types.Mesh
    name: str
    sliced: bool = False


def box_text(parent: types.Mesh, box: tuple[slice, ...], alias: str) -> str:
    pieces: list[str] = []
    for part, extent in zip(box, parent.shape):
        start, stop = part.start, part.stop
        if start == 0 and stop == extent:
            pieces.append(":")
        else:
            pieces.append(f"{'' if start == 0 else start}:{'' if stop == extent else stop}")
    while len(pieces) > 1 and pieces[-1] == ":":
        pieces.pop()
    return f"{alias}[{', '.join(pieces)}]"


def slice_from_parent(parent: types.Mesh, child: types.Mesh, alias: str) -> str | None:
    if parent.names != child.names:
        return None
    box = ir_utils.sub_box(parent, child)
    if box is None or parent[box] != child:
        return None
    return box_text(parent, box, alias)


def identifier(name: str) -> str:
    name = re.sub(r"\W", "_", name)
    if not name or name[0].isdigit() or keyword.iskeyword(name):
        name = "_" + name
    return name


class DimNames:
    """The names a file writes its dimensions as, each declared once, in the order first reached.

    A name is asked for by the name a printer prefers for a `DimVar`, `N` in HIR or `_N`
    in TIR, so one `DimVar` printed by both has two names. A variable gets the name it
    prefers unless the file binds that name to another variable, as a same-name one with
    other bounds; it then takes the first free `_2`, `_3`, … suffix. No suffix is one of
    the *reserved* names, and no name is one of ``taken``, the other names the file binds.
    """

    def __init__(self, reserved: frozenset[str] = frozenset()) -> None:
        self.reserved = reserved
        self.taken: set[str] = set()
        self.names: dict[tuple[str, str, int, int], str] = {}
        self.variables: dict[str, object] = {}

    def name(self, preferred: str, var) -> str:
        key = (preferred, var.name, var.lo, var.hi)
        if key not in self.names:
            name, suffix = preferred, 2
            while (
                name in self.variables or name in self.taken
                or (name != preferred and name in self.reserved)
            ):
                name = f"{preferred}_{suffix}"
                suffix += 1
            self.names[key] = name
            self.variables[name] = var
        return self.names[key]

    def declarations(self) -> list[str]:
        return [
            f"{name} = DimVar({utils.string_literal(var.name)}, {var.lo}, {var.hi})"
            for name, var in self.variables.items()
        ]


def with_dim_names(render, *args):
    """``render(*args, names)`` for one file, where *names* is the file's `DimNames`.

    When a variable took a suffix, it renders again with every preferred name reserved:
    a suffix chosen before the file was read through could be a name a later variable prefers.
    """
    names = DimNames()
    rendered = render(*args, names)
    if any(name != preferred for (preferred, *_), name in names.names.items()):
        rendered = render(*args, DimNames(frozenset(preferred for preferred, *_ in names.names)))
    return rendered


class PrintContext:
    """Imports, symbolic declarations, and lexical mesh bindings for one file.

    *dims* is the dimension-name table of the file being printed, shared with every other
    context printing into it. A context without one, as for the viewer's labels, writes
    each dimension by the name its printer prefers and declares none.
    """

    def __init__(self, *, target=None, value_printer=None, dims: DimNames | None = None) -> None:
        self.imports: set[str] = set()
        self.dims = dims
        self.mesh_bindings: list[MeshBinding] = []
        self.class_bindings: list[MeshBinding] = []
        self.used_mesh_names: set[str] = set()
        self.topologies = ()
        self.target = target
        self.value_printer = value_printer

    def enter_module(self, target, topologies) -> tuple:
        """Make a module's target and topologies current; return the ones it replaces."""
        previous = (self.target, self.topologies)
        self.target = target or self.target
        self.topologies = topologies if topologies is not None else self.topologies
        return previous

    def leave_module(self, previous: tuple) -> None:
        """Restore the target and topologies ``enter_module`` returned."""
        self.target, self.topologies = previous

    def use(self, rendered: utils.PythonExpr | str) -> str:
        if isinstance(rendered, utils.PythonExpr):
            self.imports.update(rendered.imports)
            return rendered.text
        return rendered

    def declare_dim(self, name: str, var) -> str:
        """The name *var* is written as: *name*, or the suffixed name the file's table gives it."""
        return name if self.dims is None else self.dims.name(name, var)

    def take(self, names) -> None:
        """Keep *names*, which the file binds to something else, from its dimensions and meshes."""
        names = tuple(names)
        self.used_mesh_names.update(names)
        if self.dims is not None:
            self.dims.taken.update(names)

    def header(self) -> list[str]:
        """Render file imports and declarations reached while rendering the body."""
        lines = [
            "from __future__ import annotations",
            "",
            "from tilefoundry.dsl import *",
            *utils.merge_imports(tuple(self.imports)),
            "",
        ]
        declarations = self.dims.declarations() if self.dims is not None else ()
        if declarations:
            lines.extend((*declarations, ""))
        return lines

    def mesh_name(self, mesh: types.Mesh, preferred: str | None = None) -> str:
        base = preferred or (mesh.topologies[0].name if mesh.topologies else "mesh")
        base = base if base.isidentifier() else "mesh"
        name = base
        suffix = 2
        while name in self.used_mesh_names or (self.dims is not None and name in self.dims.variables):
            name = f"{base}_{suffix}"
            suffix += 1
        self.take((name,))
        return name

    def push_mesh(self, mesh: types.Mesh, name: str, *, sliced: bool = False) -> None:
        """Bind *mesh* to *name*, *sliced* when its header loads back as a slice."""
        self.mesh_bindings.append(MeshBinding(mesh, name, sliced))
        self.used_mesh_names.add(name)

    def reads_as_slice(self, mesh: types.Mesh) -> bool:
        """Whether a ``with`` header for *mesh* loads back as a slice, asked before it is bound."""
        binding = self.mesh_binding(mesh)
        return binding.sliced if binding is not None else self.mesh_slice(mesh) is not None

    def pop_mesh(self) -> None:
        self.mesh_bindings.pop()

    @property
    def mesh_scope(self) -> types.Mesh | None:
        meshes = (binding.mesh for binding in self.mesh_bindings)
        return ir_utils.from_meshes(*meshes) if self.mesh_bindings else None

    def mesh_binding(
        self, mesh: types.Mesh, *, units: bool = False, declared: bool = True
    ) -> MeshBinding | None:
        """The binding of *mesh*; with *units*, also one naming its axes over the same units.

        A ``with`` binding wins over a mesh the class body declares; *declared* False skips those.
        """
        bindings = (*self.class_bindings, *self.mesh_bindings) if declared else self.mesh_bindings
        for binding in reversed(bindings):
            if binding.mesh == mesh or (units and ir_utils.same_mesh(binding.mesh, mesh)):
                return binding
        return None

    def mesh_alias(self, mesh: types.Mesh, *, units: bool = False, declared: bool = True) -> str | None:
        """The name of the binding ``mesh_binding`` finds for *mesh*."""
        binding = self.mesh_binding(mesh, units=units, declared=declared)
        return None if binding is None else binding.name

    def mesh_axis_alias(self, mesh: types.Mesh, mesh_axis: int, *, declared: bool = False) -> str | None:
        """Name one mesh axis through an active scope binding, or with *declared* a class mesh."""
        found = self.mesh_axis_binding(mesh, mesh_axis, declared=declared)
        return None if found is None else found[1]

    def mesh_axis_binding(
        self, mesh: types.Mesh, mesh_axis: int, *, declared: bool = False
    ) -> tuple[MeshBinding, str] | None:
        """The binding ``mesh_axis_alias`` names the axis through, and the name it writes."""
        names = mesh.names
        if mesh_axis >= len(names):
            return None
        target_topology_name, target_name = ir_utils.axis_keys(mesh)[mesh_axis]
        target_topology = next(
            (topology for topology in mesh.topologies if topology.name == target_topology_name), None
        )
        bindings = self.class_bindings if declared else self.mesh_bindings
        for binding in reversed(bindings):
            bound, alias = binding.mesh, binding.name
            if not bound.names or target_name not in bound.names:
                continue
            for bound_topology_name, bound_name in ir_utils.axis_keys(bound):
                if bound_name != target_name or bound_topology_name != target_topology_name:
                    continue
                bound_topology = next(
                    topology for topology in bound.topologies if topology.name == target_topology_name
                )
                if (
                    target_topology == bound_topology
                    and ir_utils.topology_mesh(mesh, target_topology_name).layout
                    == ir_utils.topology_mesh(bound, target_topology_name).layout
                ):
                    return binding, f"{alias}.{bound_name}"
        return None

    def mesh_slice(self, mesh: types.Mesh, *, declared: bool = True) -> str | None:
        """Recover ``binding[start:stop]`` for a sliced active mesh, through its parent if any."""
        bindings = (*self.class_bindings, *self.mesh_bindings) if declared else self.mesh_bindings
        if mesh.parent is not None:
            for binding in reversed(bindings):
                box = ir_utils.sub_box(binding.mesh, mesh) if binding.mesh == mesh.parent else None
                if box is not None:
                    return box_text(binding.mesh, box, binding.name)
        if not isinstance(mesh.layout, types.ComposedLayout):
            return None
        for binding in reversed(bindings):
            text = slice_from_parent(binding.mesh, mesh, binding.name)
            if text is not None:
                return text
        return None

    def mesh_selection(self, mesh: types.Mesh) -> tuple[str, types.Layout] | None:
        """Recover a lexical selection and its local composition layout."""
        for binding in reversed(self.mesh_bindings):
            parent, alias = binding.mesh, binding.name
            layout = selection_layout(mesh, parent)
            if layout is not None:
                return alias, layout
            box = ir_utils.sub_box(parent, mesh)
            if box is None:
                continue
            selection = parent[box]
            layout = selection_layout(mesh, selection)
            if layout is not None:
                return box_text(parent, box, alias), layout
        return None





class HirPrintContext(PrintContext):
    pass


class TirPrintContext(PrintContext):
    def __init__(self, *, dims: DimNames | None = None) -> None:
        super().__init__(dims=dims)
        self.binding_names = {}
        self.reserved_names = set()
        self.valuation = None

    def bind_function(self, ctx, target) -> None:
        """Take the call-path context, its topologies, and the target of the function to print."""
        self.valuation = ctx
        self.topologies = () if ctx is None else ctx.topologies
        self.target = target

    @contextmanager
    def definition(self, bindings):
        """Reserve all authored identifiers before naming one independent def.

        Imports stay file-wide; mesh bindings and allocated names belong to this
        definition. A generated suffix cannot consume a later authored name.
        """
        previous = self.mesh_bindings, self.used_mesh_names, self.binding_names, self.reserved_names
        self.mesh_bindings, self.used_mesh_names = [], set()
        self.binding_names = {}
        self.reserved_names = {
            binding.name for binding in bindings
            if binding.name.isidentifier() and not keyword.iskeyword(binding.name)
        }
        try:
            for binding in bindings:
                self.binding_name(binding)
            yield
        finally:
            self.mesh_bindings, self.used_mesh_names, self.binding_names, self.reserved_names = previous

    def binding_name(self, binding) -> str:
        known = self.binding_names.get(id(binding))
        if known is not None:
            return known
        base = identifier(binding.name)
        name, suffix = base, 2
        while name in self.used_mesh_names or (
            name in self.reserved_names and name != binding.name
        ):
            name = f"{base}_{suffix}"
            suffix += 1
        self.used_mesh_names.add(name)
        self.binding_names[id(binding)] = name
        return name


__all__ = [
    "DimNames",
    "MeshBinding",
    "PrintContext",
    "HirPrintContext",
    "TirPrintContext",
    "identifier",
    "with_dim_names",
]
