"""Shared state accumulated while canonical Python source is rendered."""

from __future__ import annotations

import keyword
import re
from contextlib import contextmanager

from tilefoundry import utils
from tilefoundry.ir import types
from tilefoundry.ir import utils as ir_utils

from .mesh_utils import selection_layout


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
    the *reserved* names.
    """

    def __init__(self, reserved: frozenset[str] = frozenset()) -> None:
        self.reserved = reserved
        self.names: dict[tuple[str, str, int, int], str] = {}
        self.variables: dict[str, object] = {}

    def name(self, preferred: str, var) -> str:
        key = (preferred, var.name, var.lo, var.hi)
        if key not in self.names:
            name, suffix = preferred, 2
            while name in self.variables or (name != preferred and name in self.reserved):
                name = f"{preferred}_{suffix}"
                suffix += 1
            self.names[key] = name
            self.variables[name] = var
        return self.names[key]

    def declarations(self) -> list[str]:
        return [
            f'{name} = DimVar("{var.name}", {var.lo}, {var.hi})'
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
        self.mesh_bindings: list[tuple[types.Mesh, str]] = []
        self.class_bindings: list[tuple[types.Mesh, str]] = []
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
        while name in self.used_mesh_names:
            name = f"{base}_{suffix}"
            suffix += 1
        self.used_mesh_names.add(name)
        return name

    def push_mesh(self, mesh: types.Mesh, name: str) -> None:
        self.mesh_bindings.append((mesh, name))
        self.used_mesh_names.add(name)

    def pop_mesh(self) -> None:
        self.mesh_bindings.pop()

    @property
    def mesh_scope(self) -> types.Mesh | None:
        return ir_utils.from_meshes(*(mesh for mesh, _ in self.mesh_bindings)) if self.mesh_bindings else None

    def mesh_alias(self, mesh: types.Mesh, *, units: bool = False, declared: bool = True) -> str | None:
        """The binding of *mesh*; with *units*, also one naming its axes over the same units.

        A ``with`` binding wins over a mesh the class body declares; *declared* False skips those.
        """
        bindings = (*self.class_bindings, *self.mesh_bindings) if declared else self.mesh_bindings
        for bound, name in reversed(bindings):
            if bound == mesh or (units and ir_utils.same_mesh(bound, mesh)):
                return name
        return None

    def mesh_axis_alias(self, mesh: types.Mesh, mesh_axis: int, *, declared: bool = False) -> str | None:
        """Name one mesh axis through an active scope binding, or with *declared* a class mesh."""
        names = mesh.names
        if mesh_axis >= len(names):
            return None
        target_topology_name, target_name = ir_utils.axis_keys(mesh)[mesh_axis]
        target_topology = next(
            (topology for topology in mesh.topologies if topology.name == target_topology_name), None
        )
        bindings = self.class_bindings if declared else self.mesh_bindings
        for binding_index in range(len(bindings) - 1, -1, -1):
            bound, alias = bindings[binding_index]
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
                    return f"{alias}.{bound_name}"
        return None

    def mesh_slice(self, mesh: types.Mesh, *, declared: bool = True) -> str | None:
        """Recover ``binding[start:stop]`` for a sliced active mesh, through its parent if any."""
        bindings = (*self.class_bindings, *self.mesh_bindings) if declared else self.mesh_bindings
        if mesh.parent is not None:
            for bound, alias in reversed(bindings):
                box = ir_utils.sub_box(bound, mesh) if bound == mesh.parent else None
                if box is not None:
                    return box_text(bound, box, alias)
        if not isinstance(mesh.layout, types.ComposedLayout):
            return None
        for parent, alias in reversed(bindings):
            text = slice_from_parent(parent, mesh, alias)
            if text is not None:
                return text
        return None

    def mesh_selection(self, mesh: types.Mesh) -> tuple[str, types.Layout] | None:
        """Recover a lexical selection and its local composition layout."""
        for parent, alias in reversed(self.mesh_bindings):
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
        """Take the call-path context and target of the PrimFunction about to print."""
        self.valuation = ctx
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
    "PrintContext",
    "HirPrintContext",
    "TirPrintContext",
    "identifier",
    "with_dim_names",
]
