"""Shared state accumulated while canonical Python source is rendered."""

from __future__ import annotations

import ast
import itertools
import keyword
import re
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from tilefoundry import utils
from tilefoundry.ir import types
from tilefoundry.ir import utils as ir_utils

from .mesh_utils import selection_layout

RESERVED_NAMES = frozenset((*keyword.kwlist, "_", "D", "__class__"))
"""No dimension or mesh takes one: keywords, `_` and `D`, which a layout reads by spelling,
and `__class__`, which a method body reads as its class."""

DSL_NAMES = frozenset((
    *("func", "module", "prim_func"),
    *("Tensor", "ConstTensor", "Object"),
    *("Mesh", "Topology", "Layout", "ComposedLayout", "ShardLayout", "Swizzle", "DimVar"),
    *("PointerType", "ModuleList", "B", "P", "S", "V", "ceildiv", "shape_of"),
    *("tf", "T", "pattern", "DType", "StorageKind"),
    *("BinaryKind", "PoolKind", "ReduceKind", "UnaryKind"),
))
"""The names of ``from tilefoundry.dsl import *`` that the printers write, by role: decorators;
subscripted types; constructors and functions they call; and the heads of attributes they read,
the `tf` and `T` dialects, `pattern`, `DType`, `StorageKind` and the operation kinds an enum
attribute prints by its class. A printer that writes another name of that import adds it here."""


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


def read_as(name: str) -> str:
    """The identifier Python reads *name* as: its NFKC form, so `\u212a` (Kelvin) reads as `K`."""
    return unicodedata.normalize("NFKC", name)


def candidates(preferred: str) -> Iterator[str]:
    """*preferred*, then its `_2`, `_3`, … suffixes.

    No suffix starts with `__`, which a class body would rewrite as `_Class__…`: `_` and `__`
    go on as `_2`, `__class__` as `_class_2`, and `__x` as `_x_2`.
    """
    yield preferred
    stem = preferred
    if f"{preferred}_2".startswith("__"):
        stem = f"_{preferred.strip('_')}" if preferred.strip("_") else ""
    for suffix in itertools.count(2):
        yield f"{stem}_{suffix}"


def def_and_call_names(source: str) -> tuple[set[str], set[str]]:
    """Names *source* defines, and those it calls, decorates with, or reads an attribute or item of.

    A dimension is only ever a value, so each is something else the file binds or refers to:
    a ``def``, a ``class`` or an import. Source that does not parse cannot load back, so no
    name in it hides a dimension.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set(), set()
    defined: set[str] = set()
    referred: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
            heads = node.decorator_list
        elif isinstance(node, ast.Call):
            heads = [node.func]
        elif isinstance(node, (ast.Attribute, ast.Subscript)):
            heads = [node.value]
        else:
            continue
        referred.update(head.id for head in heads if isinstance(head, ast.Name))
    return defined, referred


class DimNames:
    """The names a file writes its dimensions as, each declared once, in the order first reached.

    A `DimVar` asks for the name a printer prefers, `N` in HIR or `_N` in TIR, so one printed
    by both has two names. It gets that name unless the file binds it to another variable,
    one of `RESERVED_NAMES` or a name in *taken*; else the first free suffix of its
    `candidates` that is not *reserved*. Names compare as Python reads them (`read_as`). A
    class mesh takes no name in *members*. While the file renders, *bound* collects value and
    slot names, *meshes* mesh names, and *class_meshes* those of the meshes a class declares.
    """

    def __init__(
        self,
        reserved: frozenset[str] = frozenset(),
        taken: frozenset[str] = frozenset(),
        members: frozenset[str] = frozenset(),
    ) -> None:
        self.reserved = frozenset(map(read_as, reserved))
        self.taken = frozenset(map(read_as, taken))
        self.members = members
        self.bound: set[str] = set()
        self.meshes: set[str] = set()
        self.class_meshes: set[str] = set()
        self.names: dict[tuple[str, str, int, int], str] = {}
        self.variables: dict[str, object] = {}
        self.read: set[str] = set()

    def name(self, preferred: str, var) -> str:
        key = (preferred, var.name, var.lo, var.hi)
        if key not in self.names:
            name = next(
                name
                for name in candidates(preferred)
                if (read := read_as(name)) not in self.read
                and read not in self.taken
                and read not in RESERVED_NAMES
                and (name == preferred or read not in self.reserved)
            )
            self.names[key] = name
            self.variables[name] = var
            self.read.add(read_as(name))
        return self.names[key]

    def declarations(self) -> list[str]:
        return [
            f'{name} = DimVar("{var.name}", {var.lo}, {var.hi})'
            for name, var in self.variables.items()
        ]


def with_dim_names(render, *args):
    """``render(*args, names)`` for one file, where *names* is the file's `DimNames`.

    A render names each dimension and class mesh before it has read the file through. So the
    file renders again, knowing every name the renders so far bound, while a dimension holds a
    name the file assigns, defines or calls, or a class mesh one of its members: the two would
    hide each other. After the first render a suffix, which a later variable could prefer,
    also renders it again with every preferred name reserved. Members do not depend on
    dimension or mesh names, so class meshes keep their names from the second render, and a
    third is the last.
    """
    names = DimNames()
    rendered = render(*args, names)
    reserved = taken = members = frozenset()
    while names.variables or names.class_meshes:
        source = rendered if isinstance(rendered, str) else rendered.source
        defined, referred = def_and_call_names(source)
        known = (
            reserved | {preferred for preferred, *_ in names.names},
            taken | set(map(read_as, names.bound | names.meshes | defined | referred)),
            members | set(map(read_as, names.bound | defined)),
        )
        renamed = not reserved and any(name != preferred for (preferred, *_), name in names.names.items())
        held = (
            not known[1].isdisjoint(names.read)
            or not known[2].isdisjoint(map(read_as, names.class_meshes))
        )
        settled = known == (reserved, taken, members)
        assert not (held and settled), "a dimension or class mesh holds a name it was told to avoid"
        if settled or not (renamed or held):
            break
        reserved, taken, members = known
        names = DimNames(reserved, taken, members)
        rendered = render(*args, names)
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

    def bind_names(self, names) -> None:
        """Record value and slot *names* the file assigns: no dimension or class mesh takes one."""
        if self.dims is not None:
            self.dims.bound.update(names)

    def mesh_name(self, mesh: types.Mesh, preferred: str | None = None, avoid=frozenset()) -> str:
        """A fresh name for *mesh*, outside *avoid*, `RESERVED_NAMES` and `DSL_NAMES`.

        Names compare as Python reads them (`read_as`); the one returned keeps its spelling.
        """
        base = preferred or (mesh.topologies[0].name if mesh.topologies else "mesh")
        base = base if base.isidentifier() else "mesh"
        used = set(map(read_as, (*self.used_mesh_names, *avoid, *RESERVED_NAMES, *DSL_NAMES)))
        name = next(name for name in candidates(base) if read_as(name) not in used)
        self.used_mesh_names.add(name)
        if self.dims is not None:
            self.dims.meshes.add(name)
        return name

    def class_mesh_name(self, mesh: types.Mesh) -> str:
        """A fresh name for a mesh the class body declares: as `mesh_name`, outside the members."""
        name = self.mesh_name(mesh, avoid=frozenset() if self.dims is None else self.dims.members)
        if self.dims is not None:
            self.dims.class_meshes.add(name)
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
        self.bind_names((name,))
        self.binding_names[id(binding)] = name
        return name


__all__ = [
    "DimNames",
    "MeshBinding",
    "PrintContext",
    "HirPrintContext",
    "TirPrintContext",
    "identifier",
    "read_as",
    "with_dim_names",
]
