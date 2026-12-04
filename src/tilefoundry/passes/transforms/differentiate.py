"""Reverse-mode differentiation: one forward Module becomes a forward and a backward Module.

The forward returns what the original returned and, last, a ``saved`` tuple of
the values the backward reads. The backward takes the gradient of each floating
point result and ``saved``, and returns the gradient of each ``wrt`` parameter.

See [passes §7.4](docs/spec/passes.md#74-differentiate).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

from tilefoundry import dispatch, verifier
from tilefoundry.interfaces import access, autodiff, typeinfer
from tilefoundry.ir import core, expr, types
from tilefoundry.ir import utils as ir_utils
from tilefoundry.ir.hir import sharding, tensor

from . import element_copies
from .element_copies import refuse

__all__ = ["Saved", "differentiate", "saved_values"]

GENERATED = "autodiff"


@dataclass(frozen=True)
class Saved:
    """One value the forward keeps for the backward.

    *buffer* is the value whose bytes a view keeps alive, reached through each
    view's aliased operand; ``None`` when the value is its own buffer.
    *parameter* says the value is a parameter of the function, held anyway.
    """

    name: str
    type: types.Type
    origin: str
    buffer: Saved | None = None
    parameter: bool = False


def differentiate(
    module: core.Module, *, wrt: tuple[str, ...], recompute: tuple[str, ...] = ()
) -> tuple[core.Module, core.Module]:
    """Return ``(<Name>Forward, <Name>Backward)`` for the entry of *module*.

    *wrt* names the entry parameters whose gradients the backward returns, in
    that order. Each item of *recompute* selects what the backward computes
    again instead of reading it from ``saved``: ``Module[.function][:variable]``
    for each element of a definition, ``Root.slot[.index][.function][:variable]``
    for one element of a child slot of the root, ``:None`` for none of it.
    """
    if module.metadata.get(GENERATED) == "backward":
        raise ValueError(
            f"differentiate: {module.name!r} is a backward that differentiate generated; "
            "a second derivative is not supported"
        )
    wrt = tuple(wrt)
    if not wrt:
        raise ValueError(f"differentiate: {module.name!r}: wrt names no parameter")
    selection = parse_selectors(module, tuple(recompute))
    tree, copies = element_copies.expand(module, selection.by_element)
    selected = {id(value): value for value in resolve(tree, selection, copies)}
    return Differentiator(selected, module.target).module(tree, wrt)


def saved_values(forward: core.Module) -> tuple[Saved, ...]:
    """What *forward* keeps for its backward, in the order of the saved tuple."""
    if forward.metadata.get(GENERATED) != "forward":
        raise ValueError(f"saved_values: {forward.name!r} is not a forward that differentiate generated")
    return forward.metadata["saved"]


WHOLE = object()
"""The choice of a selector without ``:``: each value a selector may name, in the subtree."""

NOTHING: frozenset[tuple[str | None, str]] = frozenset()
"""The choice of ``:None``: the element saves what it computes."""


@dataclass(frozen=True)
class Selection:
    """What the selectors choose: by Module name, and by root slot element.

    A choice is :data:`WHOLE` or a set of ``(function name or None for the
    entry, variable)``. The key of an element is ``(slot key, index)``, the
    index ``None`` for a slot that is not a ModuleList.
    """

    by_definition: dict[str, object]
    by_element: dict[tuple[str, int | None], object]


def parse_selectors(module: core.Module, recompute: tuple[str, ...]) -> Selection:
    """Check each selector against *module* and gather what it chooses."""
    by_definition: dict[str, object] = {}
    by_element: dict[tuple[str, int | None], object] = {}
    for selector in recompute:
        key, chosen_by = choice(module, selector)
        if isinstance(key, str):
            by_definition[key] = merged(by_definition.get(key), chosen_by)
            continue
        if key in by_element and NOTHING in (by_element[key], chosen_by) and by_element[key] != chosen_by:
            refuse(selector, "':None' and another selector name the same element")
        by_element[key] = merged(by_element.get(key), chosen_by)
    return Selection(by_definition, by_element)


def resolve(tree: core.Module, selection: Selection, copies: dict) -> tuple[expr.Expr, ...]:
    """The values *selection* chooses in *tree*, where *copies* holds each chosen element's copy.

    A copy's Modules have names of their own, so a definition's name reaches
    only the Modules no element replaced.
    """
    replaced = {id(each) for each in core.module_definition_order(*copies.values())}
    values: list[expr.Expr] = []
    for name, choice in selection.by_definition.items():
        for owner in core.module_definition_order(tree):
            if owner.name == name:
                values.extend(chosen(owner, choice, replaced))
    for position, choice in selection.by_element.items():
        values.extend(chosen(copies[position], choice, frozenset()))
    return tuple(values)


def selectable(function: core.Function) -> tuple[expr.Expr, ...]:
    """Each value of *function* a selector may name: an Op Call outside every loop body."""
    values = core.collect_exprs(function.body)
    looped = core.innermost_loops(values)
    return tuple(
        value
        for value in values
        if isinstance(value, expr.Call) and id(value) not in looped and called(value) is None
    )


def choice(root: core.Module, selector: str) -> tuple[str | tuple[str, int | None], object]:
    """The key and the choice of one selector, checked against the tree of *root*.

    A root name followed by a child slot is an element path; any other text
    names a definition by its ``Module.name``.
    """
    try:
        parsed = core.parse_selector(selector)
    except ValueError as error:
        refuse(selector, str(error))
    is_element = parsed.root == root.name and parsed.segments[:1] != () and parsed.segments[0] in root.children
    start = root if is_element else named(root, selector, parsed.root)
    try:
        ref, module, function = core.select(start, parsed.segments)
    except ValueError as error:
        refuse(selector, str(error))
    if is_element:
        if sum(isinstance(segment, str) for segment in ref.path) > 1:
            refuse(selector, "an element path has one child slot")
        key = (ref.path[0], ref.path[1] if len(ref.path) > 1 else None)
    elif ref.path:
        refuse(selector, f"an element path starts at the root Module {root.name!r}")
    else:
        key = parsed.root
    if autodiff.module_rule(module) is not None:
        refuse(selector, f"{module.name!r} has an autodiff rule; differentiate does not enter it")
    return key, choice_of(selector, module, function, parsed.variable, is_element)


def choice_of(selector: str, module: core.Module, function, variable: str | None, element: bool) -> object:
    """What a selector chooses in *module*: NOTHING for ``:None``, WHOLE with no variable."""
    if variable == "None":
        if not element:
            refuse(selector, "':None' names one element of a child slot of the root")
        if function is not None:
            refuse(selector, "':None' says the whole element saves; it follows the element, not a function")
        return NOTHING
    if variable is None:
        if function is not None:
            refuse(selector, "name a variable after the function")
        return WHOLE
    name = None if function is None else function.name
    value_of(selector, module, name, variable)
    return frozenset({(name, variable)})


def named(root: core.Module, selector: str, name: str) -> core.Module:
    """The one Module named *name* that *root* reaches."""
    found = {id(each): each for each in core.module_definition_order(root) if each.name == name}
    if not found:
        refuse(selector, f"no Module named {name!r} is reachable from {root.name!r}")
    if len(found) > 1:
        refuse(selector, f"{len(found)} different Modules are named {name!r}")
    (module,) = found.values()
    return module


def value_of(selector: str, module: core.Module, function_name: str | None, variable: str) -> expr.Expr:
    """The value *variable* of a function of *module*, checked to be one a selector may name."""
    function = module.lookup(function_name) if function_name else module.entry_function()
    if any(param.name == variable for param in function.params):
        refuse(selector, f"{variable!r} is a parameter; the backward reads a parameter, it never computes one")
    values = core.collect_exprs(function.body)
    matches = {id(value): value for value in values if expr.binding_name(value) == variable}
    if not matches:
        refuse(selector, f"{function.name!r} binds no value named {variable!r}")
    if len(matches) > 1:
        places = ", ".join(expr.authored_at(value) or "?" for value in matches.values())
        refuse(selector, f"{len(matches)} values are named {variable!r}: {places}")
    (value,) = matches.values()
    if id(value) in core.innermost_loops(values):
        refuse(
            selector,
            f"{variable!r} is computed inside a loop; "
            "the first version saves every value of a loop body and recomputes none",
        )
    call = called(value)
    if call is not None:
        refuse(
            selector,
            f"{variable!r} is the result of calling {call.target.qualified_name!r}; "
            "only a value an Op computes is recomputed",
        )
    if not isinstance(value, expr.Call):
        refuse(selector, f"{variable!r} is a {type(value).__name__}; only a value an Op computes is recomputed")
    return value


def unruled_subtree(root: core.Module) -> tuple[core.Module, ...]:
    """Modules reachable from *root* without entering any Module that has an autodiff rule."""
    seen: set[int] = set()
    ordered: list[core.Module] = []

    def walk(module: core.Module) -> None:
        if id(module) in seen or (module is not root and autodiff.module_rule(module) is not None):
            return
        seen.add(id(module))
        for slot in module.children.values():
            for child in core.instances(slot):
                walk(child)
        ordered.append(module)

    walk(root)
    return tuple(ordered)


def chosen(module: core.Module, choice: object, skipped) -> list[expr.Expr]:
    """The values *choice* names in *module*; :data:`WHOLE` reaches its subtree but *skipped*."""
    if choice is not WHOLE:
        return [value_of(module.name, module, name, variable) for name, variable in sorted(choice, key=str)]
    return [
        value
        for owner in unruled_subtree(module)
        if id(owner) not in skipped
        for function in owner.functions
        if isinstance(function, core.Function) and function.body is not None
        for value in selectable(function)
    ]


def merged(old: object | None, new: object) -> object:
    if old is None:
        return new
    if WHOLE in (old, new):
        return WHOLE
    return old | new


def called(value: expr.Expr) -> expr.Call | None:
    """The call of a function whose result *value* is, or one item of; ``None`` otherwise."""
    produced = value.args[0] if tensor.is_get_item(value) else value
    if isinstance(produced, expr.Call) and isinstance(produced.target, core.FunctionRef):
        return produced
    return None


def is_float(type_: types.Type) -> bool:
    if isinstance(type_, types.TupleType):
        return any(is_float(item) for item in type_.fields)
    return (
        isinstance(type_, types.TensorType)
        and isinstance(type_.dtype, expr.FloatDType)
        and not isinstance(type_.dtype, expr.PaletteDType)
    )


def gradient_type(type_: types.Type) -> types.Type:
    """The type of the gradient of a value of *type_*: its layout without ``Partial``."""
    return ir_utils.map_tensor_types(type_, lambda leaf: replace(leaf, layout=autodiff.gradient_layout(leaf.layout)))


def fields_of(type_: types.Type) -> tuple[types.Type, ...]:
    return type_.fields if isinstance(type_, types.TupleType) else (type_,)


def field_type(type_: types.Type, path: tuple[int, ...]) -> types.Type:
    """The field type of *type_* at *path*."""
    for index in path:
        type_ = type_.fields[index]
    return type_


def projected_key(root: expr.Expr, path: tuple[int, ...], scope: "Scope") -> tuple:
    """The saved-value key for *path* of *root* in *scope*, reusing any forward projection."""
    while path:
        if isinstance(root, expr.Tuple):
            root, path = root.elements[path[0]], path[1:]
            continue
        found = next(
            (
                candidate
                for candidate in scope.order
                if tensor.is_get_item(candidate)
                and candidate.args[0] is root
                and isinstance(candidate.args[1], expr.Constant)
                and candidate.args[1].value == path[0]
            ),
            None,
        )
        if found is None:
            break
        root, path = found, path[1:]
    return ("node", root) if not path else ("field", root, path)


def forward_projection(node: expr.Expr, scope: "Scope", origins: dict[int, expr.Expr] | None = None) -> tuple | None:
    """A constant ``TupleGetItem`` chain rooted in *scope*, as its saved-value key."""
    indices: list[int] = []
    current = node
    while tensor.is_get_item(current) and isinstance(current.args[1], expr.Constant):
        indices.append(int(current.args[1].value))
        current = current.args[0]
    if origins is not None:
        current = origins.get(id(current), current)
    if not indices or id(current) not in scope.nodes:
        return None
    return projected_key(current, tuple(reversed(indices)), scope)


def leaves(value, path=()):
    """``(path, Expr)`` for each Expr in a nested gradient tuple."""
    if isinstance(value, tuple):
        for index, item in enumerate(value):
            yield from leaves(item, (*path, index))
    elif value is not None:
        yield path, value


def flat(type_: types.Type):
    """A tuple type as nested Python tuples of its tensor types."""
    return tuple(flat(item) for item in type_.fields) if isinstance(type_, types.TupleType) else type_


def at(structure, path):
    """The item of a nested gradient tuple at *path*, or ``None``."""
    for index in path:
        if structure is None:
            return None
        structure = structure[index]
    return structure


def placed(structure, path, value):
    """*structure* with *value* at *path*."""
    if not path:
        return value
    items = list(structure)
    items[path[0]] = placed(items[path[0]], path[1:], value)
    return tuple(items)


def empty_like(type_: types.Type):
    return tuple(empty_like(item) for item in type_.fields) if isinstance(type_, types.TupleType) else None


def capture_name(pair: tuple[expr.Var, expr.Expr]) -> str:
    """The name a printed region reads its argument by: what the parser sorts captures by."""
    _, value = pair
    return value.name if isinstance(value, expr.Var) else expr.binding_name(value) or ""


def trip_count(loop: core.LoopRegion) -> int:
    """How many iterations *loop* runs; a domain that is not three integers is refused."""
    domain = (loop.start, loop.extent, loop.step)
    if not all(isinstance(bound, int) and not isinstance(bound, bool) for bound in domain):
        raise ValueError(
            f"differentiate: a loop whose trip count is not static is not differentiated{expr.diagnostic_suffix(loop)}"
        )
    return len(range(*domain))


def stacked(type_: types.Type, trip: int, owners, where_: str) -> types.Type:
    """*type_* with a leading, unsplit axis of *trip* rows; ``Split(a)`` turns ``Split(a + 1)``."""
    if isinstance(type_, types.TupleType):
        return types.TupleType(tuple(stacked(item, trip, owners, where_) for item in type_.fields))
    shape = (trip, *type_.shape)
    shard = types.shard_layout_of(type_.layout)
    if shard is None:
        return types.TensorType(shape, type_.dtype, types.Layout(shape), type_.storage)
    if any(isinstance(attr, types.Partial) for attr in shard.attrs):
        raise ValueError(f"differentiate: a loop body value read by the backward is Partial{where_}")
    axes = types.split_target_axes(shard, type_.shape)
    attrs = tuple(
        types.Split(axis + 1) if axis is not None else attr for attr, axis in zip(shard.attrs, axes)
    )
    layout = types.ShardLayout.from_logical(shape, shard.mesh, attrs, storage=type_.storage, owners=owners)
    return types.TensorType(shape, type_.dtype, layout, type_.storage)


def operands(node: expr.Expr) -> tuple[expr.Expr, ...]:
    """The values *node* reads in its own scope: a region's args, not its body."""
    if isinstance(node, (core.MeshRegion, core.LoopRegion)):
        return node.args
    return core.expr_children(node)


class ScopeOrder(core.ExprCollector):
    """The values of one scope, operands first, marking which are active and which invariant.

    A value is active when it reads an active value. It is invariant when only
    the scope's invariant parameters and constants reach it through Ops: in a
    loop body, the induction value and the values the body reads from outside.
    """

    def __init__(self, scope: "Scope") -> None:
        super().__init__()
        self.scope = scope

    def visit_operands(self, node: expr.Expr, ctx) -> tuple:
        return tuple(self.visit(child, ctx) for child in operands(node))

    def default_visit_leaf(self, node: expr.Expr, results: tuple, ctx: list[expr.Expr]) -> None:
        read = operands(node)
        if isinstance(node, (expr.Call, expr.Tuple, core.MeshRegion, core.LoopRegion)) and any(
            id(value) in self.scope.active for value in read
        ):
            self.scope.active.add(id(node))
        computed = isinstance(node, expr.Tuple) or (
            isinstance(node, expr.Call) and not isinstance(node.target, core.FunctionRef)
        )
        if isinstance(node, (expr.Constant, core.ShapeOf)) or (
            computed and all(id(value) in self.scope.invariant for value in read)
        ):
            self.scope.invariant.add(id(node))
        ctx.append(node)


@dataclass
class Derived:
    """What differentiating one function gives its callers."""

    forward: core.Function
    backward: core.Function
    wrt: tuple[int, ...]
    results: int
    cotangents: tuple[types.Type | None, ...]
    saved: types.TupleType
    gradients: types.Type
    saved_values: tuple[Saved, ...] = ()
    saved_params: tuple[int | None, ...] = ()


@dataclass
class Scope:
    """The values of a function body, or of one MeshRegion body inside it."""

    nodes: dict[int, expr.Expr]
    ctx: autodiff.Context
    parent: "Scope | None" = None
    region: core.MeshRegion | core.LoopRegion | None = None
    index: expr.Var | None = None
    active: set[int] = field(default_factory=set)
    gradients: dict[int, object] = field(default_factory=dict)
    slots: dict[object, expr.Expr] = field(default_factory=dict)
    region_params: list[tuple[expr.Var, expr.Expr]] = field(default_factory=list)
    extras: list[tuple] = field(default_factory=list)
    rebuilder: "Rebuilder | None" = None
    invariant: set[int] = field(default_factory=set)
    order: list[expr.Expr] = field(default_factory=list)

    def rebuilt(self, owner: "FunctionDifferentiator", node: expr.Expr) -> expr.Expr:
        """*node* through this scope's ``Rebuilder``, made on first use."""
        if self.rebuilder is None:
            self.rebuilder = Rebuilder(owner, self)
        return self.rebuilder.visit(node)

    def walk(self, roots: tuple[expr.Expr, ...]) -> None:
        """Order the values *roots* reach, marking the active and the invariant ones."""
        self.order = []
        walker = ScopeOrder(self)
        for root in roots:
            walker.visit(root, self.order)
        self.nodes.update((id(node), node) for node in self.order)

    def remember_gradient(self, node: expr.Expr, gradient) -> None:
        self.gradients[id(node)] = gradient

    def remember_slot(self, slot: tuple, value: expr.Expr) -> None:
        self.slots[slot] = value



def new_scope(roots, params, ctx, active: set[int], parent=None, region=None, index=None, invariant=()) -> Scope:
    scope = Scope(
        nodes={id(param): param for param in params}, ctx=ctx, parent=parent, region=region,
        active=active, index=index, invariant=set(invariant),
    )
    scope.walk(roots)
    return scope


@dataclass
class RegionBackward:
    """The backward of one forward MeshRegion, before its saved values are known."""

    scope: Scope
    node: core.MeshRegion


def root_leaf_key(key: tuple) -> tuple:
    """Unwrap nested ``extra`` region keys to their underlying saved-value key."""
    while key[0] == "extra":
        _, scope, slot_idx = key
        key = scope.extras[slot_idx]
    return key


class Differentiator:
    """Differentiate a Module tree, each Module and function once.

    A child Module without its own target is typed under the root's *target*.
    """

    def __init__(self, recompute: dict[int, expr.Expr], target) -> None:
        self.recompute = recompute
        self.target = target
        self.modules: dict[int, tuple[core.Module, core.Module]] = {}
        self.functions: dict[int, Derived] = {}
        self.owned: dict[int, list[tuple[core.Function, Derived]]] = {}
        self.slots: dict[int, dict[str, tuple]] = {}
        self.kept_slots: dict[int, set[str]] = {}

    def module(self, module: core.Module, wrt: tuple[str, ...] | None = None) -> tuple[core.Module, core.Module]:
        """The forward and backward of *module*; *wrt* ``None`` takes each trainable parameter."""
        if wrt is None and id(module) in self.modules:
            return self.modules[id(module)]
        entry = module.entry_function()
        if not isinstance(entry, core.Function) or entry.body is None:
            raise ValueError(f"differentiate: the entry of {module.name!r} is not a HIR function with a body")
        if wrt is not None and autodiff.module_rule(module) is not None:
            return self.ruled_root(module, entry, wrt_indices(module, entry, wrt))
        self.owned[id(module)] = []
        self.slots[id(module)] = {}
        self.kept_slots[id(module)] = set()
        self.function(module, entry, None if wrt is None else wrt_indices(module, entry, wrt))
        functions = sorted(self.owned[id(module)], key=lambda pair: pair[0] is not entry)
        names = [function.name for function, _ in functions]
        if "backward" in names[1:]:
            raise ValueError(f"differentiate: {module.name!r} declares a function named 'backward'")
        children_forward, children_backward = {}, {}
        for key in self.kept_slots[id(module)]:
            children_forward[key] = module.children[key]
        for key, pairs in self.slots[id(module)].items():
            forwards, backwards = zip(*pairs)
            indexed = isinstance(module.children[key], tuple)
            children_forward[key] = forwards if indexed else forwards[0]
            children_backward[key] = backwards if indexed else backwards[0]

        forward = core.Module(
            name=f"{module.name}Forward",
            functions=tuple(derived.forward for _, derived in functions),
            entry=module.entry,
            children=children_forward,
            target=module.target,
            topologies=module.topologies,
            metadata={GENERATED: "forward", "saved": functions[0][1].saved_values},
        )
        backward = core.Module(
            name=f"{module.name}Backward",
            functions=tuple(derived.backward for _, derived in functions),
            entry="backward",
            children=children_backward,
            target=module.target,
            topologies=module.topologies,
            metadata={GENERATED: "backward"},
        )
        for generated in (forward, backward):
            for function in generated.functions:
                context = typeinfer.TypeInferContext(
                    module=generated, function=function, target=generated.target or self.target
                )
                typeinfer.infer_function(function, context)
                verifier.verify_function(function, module=generated)
        if wrt is None:
            self.modules[id(module)] = (forward, backward)
        return forward, backward

    def function(self, module: core.Module, function: core.Function, wrt: tuple[int, ...] | None) -> Derived:
        """Differentiate *function* of *module*; *wrt* ``None`` takes each trainable parameter.

        Only the entry ``differentiate`` was given names its *wrt*: it is the one
        backward whose gradients leave in ``gradient_layout``.
        """
        entry = wrt is not None
        if wrt is None:
            if id(function) in self.functions:
                return self.functions[id(function)]
            wrt = tuple(
                index for index, param in enumerate(function.params) if not param.is_const and is_float(param.type)
            )
        derived = FunctionDifferentiator(self, module, function, wrt, entry).run()
        self.functions[id(function)] = derived
        self.owned[id(module)].append((function, derived))
        return derived

    def ruled_root(
        self, module: core.Module, entry: core.Function, indices: tuple[int, ...]
    ) -> tuple[core.Module, core.Module]:
        """Differentiate a root *module* that has its own registered autodiff rule."""
        shell_params = tuple(replace(param) for param in entry.params)
        meshes: list[types.Mesh] = []
        cursor = entry.body
        while isinstance(cursor, core.MeshRegion):
            meshes.append(cursor.mesh)
            cursor = cursor.body
        levels = [shell_params]
        for _ in meshes:
            levels.append(tuple(replace(var) for var in levels[-1]))
        call_args = tuple(var for var, orig in zip(levels[-1], entry.params) if not orig.is_const)
        inner_call = expr.Call(core.FunctionRef(("_self",), None), call_args, type=entry.return_type)
        shell_body: expr.Expr = inner_call
        for level in range(len(meshes) - 1, -1, -1):
            shell_body = core.MeshRegion(
                mesh=meshes[level],
                params=levels[level + 1],
                args=levels[level],
                body=shell_body,
                type=entry.return_type,
            )
        shell_fn = core.Function.from_parts(
            name=entry.name, params=shell_params, body=shell_body, return_type=entry.return_type
        )
        shell = core.Module(
            name=module.name,
            functions=(shell_fn,),
            entry=entry.name,
            children={"_self": module},
            target=module.target,
            topologies=module.topologies,
        )
        self.kept_slots[id(shell)] = set()
        differ = FunctionDifferentiator(self, shell, shell_fn, indices, True)
        derived = differ.run()
        fwd_params = tuple(replace(param) for param in entry.params)
        env = {id(old): new for old, new in zip(entry.params, fwd_params)}
        cloned_body = core.BindingSubstitutionCloner().visit(entry.body, env)
        results = fields_of(entry.return_type)
        kept = (
            (cloned_body,)
            if not isinstance(entry.return_type, types.TupleType)
            else (
                cloned_body.elements
                if isinstance(cloned_body, expr.Tuple)
                else tensor.unpack(cloned_body, results)
            )
        )

        def saved_expr(key: tuple) -> expr.Expr:
            leaf = root_leaf_key(key)
            if leaf[1] is inner_call:
                if leaf[0] == "node":
                    return kept[0] if len(kept) == 1 and not isinstance(entry.return_type, types.TupleType) else tensor.pack(kept)
                value = kept[leaf[2][0]]
                current = results[leaf[2][0]]
                for step in leaf[2][1:]:
                    current = current.fields[step]
                    value = tensor.get_item(value, step, current)
                return value
            param_idx = shell_params.index(leaf[1])
            value = fwd_params[param_idx]
            if leaf[0] == "node":
                return value
            current = value.type
            for step in leaf[2]:
                current = current.fields[step]
                value = tensor.get_item(value, step, current)
            return value

        saved_pack = tensor.pack(tuple(saved_expr(key) for key in differ.saved_keys))
        fwd_entry = core.Function.from_parts(
            name=entry.name,
            params=fwd_params,
            body=tensor.pack((*kept, saved_pack)),
            return_type=types.TupleType((*results, derived.saved)),
        )
        saved_meta = tuple(
            replace(item, origin=f"entry {entry.name}" if item.origin.startswith("call _self") else item.origin)
            for item in derived.saved_values
        )
        other_fns = tuple(fn for fn in module.functions if fn is not entry)
        forward = core.Module(
            name=f"{module.name}Forward",
            functions=(fwd_entry, *other_fns),
            entry=module.entry,
            children=dict(module.children),
            target=module.target,
            topologies=module.topologies,
            metadata={GENERATED: "forward", "saved": saved_meta},
        )
        backward = core.Module(
            name=f"{module.name}Backward",
            functions=(derived.backward,),
            entry="backward",
            children={},
            target=module.target,
            topologies=module.topologies,
            metadata={GENERATED: "backward"},
        )
        for generated in (forward, backward):
            for function in generated.functions:
                if isinstance(function, core.Function) and function.body is not None:
                    context = typeinfer.TypeInferContext(
                        module=generated, function=function, target=generated.target or self.target
                    )
                    typeinfer.infer_function(function, context)
                    verifier.verify_function(function, module=generated)
        return forward, backward

    def callee(self, module: core.Module, ref: core.FunctionRef, call: expr.Call) -> Derived | None:
        """Differentiate what *ref* calls from *module*, or ``None`` when a Module rule owns it."""
        if not ref.path:
            _, function = core.resolve(module, ref)
            return self.function(module, function, None)
        if sum(isinstance(segment, str) for segment in ref.path) != 1 or ref.name is not None:
            raise ValueError(
                f"differentiate: the call of {ref.qualified_name!r} reaches past one child slot; "
                f"only a call of a child slot's entry is differentiated{expr.diagnostic_suffix(call)}"
            )
        key = ref.path[0]
        slot = core.instances(module.children[key])
        rules = tuple(autodiff.module_rule(child) for child in slot)
        if any(rules):
            if not all(rules):
                raise ValueError(
                    f"differentiate: slot {key!r} mixes Modules with and without autodiff rules"
                    f"{expr.diagnostic_suffix(call)}"
                )
            self.kept_slots[id(module)].add(key)
            return None
        pairs = self.slots[id(module)].get(key)
        if pairs is None:
            pairs = tuple(self.module(child) for child in slot)
            self.slots[id(module)][key] = pairs
        child, _ = core.resolve(module, ref)
        return self.functions[id(child.entry_function())]


def wrt_indices(module: core.Module, function: core.Function, wrt: tuple[str, ...]) -> tuple[int, ...]:
    """The positions of the *wrt* parameters of *function*, each checked to be trainable."""
    indices = []
    for name in wrt:
        matches = [index for index, param in enumerate(function.params) if param.name == name]
        if not matches:
            names = ", ".join(param.name for param in function.params)
            raise ValueError(
                f"differentiate: wrt {name!r} is not a parameter of {module.name}.{function.name} ({names})"
            )
        param = function.params[matches[0]]
        if param.is_const:
            raise ValueError(
                f"differentiate: wrt {name!r} is a ConstTensor, a constant with no gradient; "
                "declare a trained weight as an ordinary parameter"
            )
        if not all(is_float(leaf) for leaf in ir_utils.leaves_of(param.type)):
            raise ValueError(
                f"differentiate: wrt {name!r} is not a floating point tensor or a tuple of them"
            )
        indices.append(matches[0])
    return tuple(indices)


class FunctionDifferentiator(expr.Functor[None]):
    """The reverse pass over one function, then the forward and backward built from it.

    The reverse pass visits each value of a scope with ``(scope, gradient)``, after
    every value that reads it: ``reverse`` drives the visits in reverse
    ``ScopeOrder``, which a memoized visitor that recurses into operands cannot give.
    """

    def __init__(self, differ: Differentiator, module: core.Module, function: core.Function, wrt, entry: bool) -> None:
        super().__init__()
        self.entry = entry
        self.differ = differ
        self.module = module
        self.function = function
        self.wrt = wrt
        self.placeholders: dict[int, tuple] = {}
        self.regions: dict[int, RegionBackward] = {}
        values = core.function_values(function)
        self.callees: dict[int, Derived] = {}
        self.call_rules: dict[int, object] = {}
        self.rule_origins: dict[int, expr.Call] = {}
        for value in values:
            if isinstance(value, expr.Call) and isinstance(value.target, core.FunctionRef):
                derived = differ.callee(module, value.target, value)
                if derived is None:
                    child = core.instances(module.children[value.target.path[0]])[
                        value.target.path[1] if len(value.target.path) > 1 and value.target.path[1] is not None else 0
                    ]
                    self.call_rules[id(value)] = autodiff.module_rule(child)
                else:
                    self.callees[id(value)] = derived
        self.saved_keys: list[tuple] = []
        self.unsaved: dict[int, str] = {}
        memo = {id(node): (node, node.type) for node in values}
        ctx = autodiff.Context(module=module, function=function, target=module.target or differ.target, memo=memo)
        active = {id(function.params[index]) for index in wrt}
        self.top = new_scope((function.body,), function.params, ctx, active)
        self.names = {
            name
            for node in values
            for name in (getattr(node, "name", None), expr.binding_name(node))
            if isinstance(name, str)
        }
        for loop in values:
            if isinstance(loop, core.LoopRegion):
                self.names.update(var.name for var in (loop.induction_var, *loop.params))
            elif isinstance(loop, core.MeshRegion):
                self.names.update(var.name for var in loop.params)
        self.saved = expr.Var(name=self.fresh("saved"), type=types.TupleType(()))

    def fresh(self, base: str) -> str:
        """*base*, or *base* with the first numeric suffix no name of this function takes."""
        name, suffix = base, 1
        while name in self.names:
            name, suffix = f"{base}_{suffix}", suffix + 1
        self.names.add(name)
        return name

    def run(self) -> Derived:
        function = self.function
        results = fields_of(function.return_type)
        cotangents = tuple(gradient_type(item) if is_float(item) else None for item in results)
        names = ["dy"] if sum(item is not None for item in cotangents) == 1 else [
            f"dy{index}" for index in range(len(cotangents))
        ]
        params, seeds = [], []
        for index, type_ in enumerate(cotangents):
            if type_ is None:
                seeds.append(empty_like(results[index]))
                continue
            param = expr.Var(name=self.fresh(names[0] if len(names) == 1 else names[index]), type=type_)
            self.top.ctx.remember(param, type_)
            params.append(param)
            seeds.append(self.split(param, self.top.ctx))
        seed = tuple(seeds) if isinstance(function.return_type, types.TupleType) else seeds[0]
        self.reverse(self.top, ((function.body, seed),))
        outputs = tuple(
            self.finish(
                self.top.gradients.get(id(function.params[index])),
                function.params[index].type,
                self.top.ctx,
                reduce=self.entry,
            )
            for index in self.wrt
        )
        gradients = types.TupleType(tuple(self.top.ctx.type_of(output) for output in outputs))
        returned = outputs[0] if len(outputs) == 1 else tensor.pack(outputs)
        body = self.top.rebuilt(self, returned)
        meshes = {
            repr(node.mesh): node.mesh for node in self.top.nodes.values() if isinstance(node, core.MeshRegion)
        }
        saved = types.TupleType(tuple(self.key_type(key) for key in self.saved_keys))
        self.saved.restamp(saved, saved)
        if len(meshes) == 1:
            (mesh,) = meshes.values()
            body = enclose(body, mesh, (*params, self.saved))
        backward = core.Function.from_parts(
            name="backward" if function is self.module.entry_function() else function.name,
            params=(*params, self.saved),
            body=body,
            return_type=gradients.fields[0] if len(outputs) == 1 else gradients,
        )
        forward = self.forward()
        return Derived(
            forward=forward,
            backward=backward,
            wrt=self.wrt,
            results=len(results),
            cotangents=cotangents,
            saved=self.saved.type,
            gradients=backward.return_type,
            saved_values=tuple(self.record(index, key) for index, key in enumerate(self.saved_keys)),
            saved_params=tuple(
                next((index for index, param in enumerate(function.params) if key[1] is param), None)
                if key[0] == "node" else None
                for key in self.saved_keys
            ),
        )

    def split(self, value: expr.Expr, ctx: autodiff.Context):
        """A gradient of tuple type as a Python tuple of its fields, at any depth."""
        type_ = ctx.type_of(value)
        if not isinstance(type_, types.TupleType):
            return value
        return tuple(
            self.split(ctx.call("tuple_get_item", value, ctx.constant(index)), ctx)
            for index in range(len(type_.fields))
        )

    def finish(self, gradient, type_: types.Type, ctx: autodiff.Context, reduce: bool = True) -> expr.Expr:
        """*gradient* of a *type_* value, completed with zeros and laid out by ``laid_out``."""
        if isinstance(type_, types.TupleType):
            parts = gradient if isinstance(gradient, tuple) else empty_like(type_)
            items = tuple(self.finish(part, item, ctx, reduce) for part, item in zip(parts, type_.fields))
            return ctx.remember(tensor.pack(items), types.TupleType(tuple(ctx.type_of(item) for item in items)))
        if gradient is None:
            return ctx.call("zeros", type=gradient_type(type_))
        return self.laid_out(gradient, type_, ctx, reduce)

    def laid_out(self, gradient, type_: types.Type, ctx: autodiff.Context, reduce: bool = True):
        """*gradient* of a *type_* value, resharded to ``gradient_layout``; None stays None.

        Where the value is Broadcast and its gradient Varying, every unit used the
        same value, so the units' gradients sum: a Bitcast states the sum first.
        Without *reduce*, a gradient that differs from ``gradient_layout`` only by
        being Partial where the value is Broadcast stays the unreduced sum.
        """
        if gradient is None:
            return None
        if isinstance(type_, types.TupleType):
            return tuple(self.laid_out(part, item, ctx, reduce) for part, item in zip(gradient, type_.fields))
        wanted = gradient_type(type_)
        held = types.shard_layout_of(ctx.type_of(gradient).layout)
        if held is not None:
            states = ir_utils.attrs_by_axis(wanted, held.mesh)
            attrs = tuple(
                types.Partial() if attr == types.Varying() and states[key] == types.Broadcast() else attr
                for key, attr in zip(ir_utils.attrs_by_axis(ctx.type_of(gradient)), held.attrs, strict=True)
            )
            if attrs != held.attrs:
                gradient = ctx.call("bitcast", gradient, layout=replace(held, attrs=attrs))
            current = ctx.type_of(gradient)
            if not reduce and current.storage == wanted.storage and all(
                state == attr or (isinstance(state, types.Partial) and attr == types.Broadcast())
                for state, attr in zip(
                    ir_utils.attrs_by_axis(current, held.mesh).values(),
                    ir_utils.attrs_by_axis(wanted, held.mesh).values(),
                    strict=True,
                )
            ):
                return gradient
        if ctx.type_of(gradient).layout != wanted.layout:
            gradient = ctx.call(
                "reshard", gradient, layout=types.normalize_layout(wanted.layout), storage=wanted.storage
            )
        return gradient

    def accumulate(self, scope: Scope, node: expr.Expr, gradient) -> None:
        if gradient is None or id(node) not in scope.active or not is_float(node.type):
            return
        held = scope.gradients.get(id(node))
        scope.remember_gradient(node, gradient if held is None else self.add(scope, node.type, held, gradient))

    def add(self, scope: Scope, type_: types.Type, left, right):
        if left is None:
            return right
        if right is None:
            return left
        if isinstance(type_, types.TupleType):
            return tuple(self.add(scope, item, a, b) for item, a, b in zip(type_.fields, left, right))
        ctx = scope.ctx
        if types.shard_layout_of(ctx.type_of(left).layout) != types.shard_layout_of(ctx.type_of(right).layout):
            left, right = (self.finish(value, type_, ctx) for value in (left, right))
        return ctx.call("add", left, right)

    def reverse(self, scope: Scope, seeds) -> None:
        """Walk the values of *scope* backward from *seeds*, ``(value, gradient)`` pairs."""
        for node, seed in seeds:
            self.accumulate(scope, node, seed)
        for node in reversed(scope.order):
            gradient = scope.gradients.get(id(node))
            if gradient is not None and not isinstance(node, expr.Var):
                self.visit(node, (scope, gradient))

    def visit_Tuple(self, node: expr.Tuple, ctx) -> None:
        scope, gradient = ctx
        for item, part in zip(node.elements, gradient):
            self.accumulate(scope, item, part)

    def visit_Call(self, node: expr.Call, ctx) -> None:
        scope, gradient = ctx
        if id(node) in self.call_rules:
            self.reverse_module_call(scope, node, gradient)
        elif isinstance(node.target, core.FunctionRef):
            self.reverse_call(scope, node, gradient)
        else:
            self.reverse_op(scope, node, gradient)

    def apply_rule(
        self, rule, rule_call: expr.Call, call: expr.Call, gradient, ctx: autodiff.Context, *, keep_partial: bool
    ):
        """Invoke *rule* on *gradient*, reducing ``Partial`` only if the rule's Ops refuse it."""
        if not keep_partial:
            gradient = self.laid_out(gradient, call.type, ctx, reduce=False)
        try:
            return rule(rule_call, gradient, ctx)
        except (ValueError, expr.VerifyError) as error:
            reduced = gradient if keep_partial else self.laid_out(gradient, call.type, ctx)
            if reduced is gradient:
                raise ValueError(f"differentiate: {error}{expr.diagnostic_suffix(call)}") from error
            try:
                return rule(rule_call, reduced, ctx)
            except (ValueError, expr.VerifyError) as again:
                raise ValueError(f"differentiate: {again}{expr.diagnostic_suffix(call)}") from again

    def reverse_op(self, scope: Scope, call: expr.Call, gradient) -> None:
        """Apply the rule of *call*'s Op to *gradient*, reduced only if the rule cannot take it.

        The backward is linear in the gradient, so an unreduced sum passes through a
        rule. A Reshard's rule lays out its own result, so a Partial gradient reaches
        the source's layout in one Reshard. A rule whose Ops refuse the sum gets it
        laid out as ``gradient_layout`` of the result.
        """
        op = type(call.target)
        try:
            rule = autodiff.registry.require(op)
        except dispatch.MissingHandlerError as error:
            raise ValueError(f"differentiate: {op.__name__} has no autodiff rule{expr.diagnostic_suffix(call)}") from error
        gradients = self.apply_rule(
            rule, call, call, gradient, scope.ctx, keep_partial=op is sharding.Reshard
        )
        for arg, part in zip(call.args, gradients):
            self.accumulate(scope, arg, part)

    def reverse_module_call(self, scope: Scope, call: expr.Call, gradient) -> None:
        """Apply a child Module's registered rule at *call*, leaving *call* whole in forward."""
        ref = call.target
        rule_call = call
        if ref.indices(call.args):
            rule_call = replace(call, args=ref.arguments(call.args))
            scope.ctx.remember(rule_call, call.type)
            self.rule_origins[id(rule_call)] = call
        gradients = self.apply_rule(
            self.call_rules[id(call)], rule_call, call, gradient, scope.ctx, keep_partial=False
        )
        for arg, part in zip(ref.arguments(call.args), gradients):
            self.accumulate(scope, arg, part)

    def reverse_call(self, scope: Scope, call: expr.Call, gradient) -> None:
        ref = call.target
        derived = self.callees[id(call)]
        ctx = scope.ctx
        parts = gradient if isinstance(call.type, types.TupleType) else (gradient,)
        cotangents = []
        for part, wanted in zip(parts, derived.cotangents):
            if wanted is not None:
                cotangents.append(self.finish(part, wanted, ctx))
        placeholder = expr.Var(name="saved", type=derived.saved)
        ctx.remember(placeholder, derived.saved)
        self.placeholders[id(placeholder)] = ("callee", call)
        backward = expr.Call(
            core.FunctionRef(ref.path, ref.name if not ref.path else None),
            (*ref.indices(call.args), *cotangents, placeholder),
            type=derived.gradients,
        )
        ctx.remember(backward, derived.gradients)
        params = core.resolve(self.module, ref)[1].params
        supplied = dict(zip(
            (id(param) for param in params if not (ref.path and param.is_const)), ref.arguments(call.args)
        ))
        for order, index in enumerate(derived.wrt):
            value = backward if len(derived.wrt) == 1 else ctx.call("tuple_get_item", backward, ctx.constant(order))
            self.accumulate(scope, supplied[id(params[index])], self.split(value, ctx))

    def visit_MeshRegion(self, region: core.MeshRegion, ctx) -> None:
        scope, gradient = ctx
        ctx = scope.ctx.enter_region(region)
        active = {id(param) for param, arg in zip(region.params, region.args) if id(arg) in scope.active}
        inner = new_scope((region.body,), region.params, ctx, active, parent=scope, region=region)
        params, args = [], []
        seed = gradient
        for path, value in leaves(gradient):
            param = expr.Var(name=self.fresh(f"d{len(params)}"), type=scope.ctx.type_of(value))
            ctx.remember(param, param.type)
            params.append(param)
            args.append(value)
            seed = placed(seed, path, param)
        self.reverse(inner, ((region.body, seed),))
        outputs = []
        for index, param in enumerate(region.params):
            for path, value in leaves(inner.gradients.get(id(param))):
                outputs.append((index, path, value))
        if not outputs:
            return
        body = tensor.pack(tuple(value for _, _, value in outputs))
        ctx.remember(body, body.type)
        node = core.MeshRegion(mesh=region.mesh, body=body, params=tuple(params), args=tuple(args), type=body.type)
        scope.ctx.remember(node, body.type)
        self.regions[id(node)] = RegionBackward(inner, node)
        result = {}
        for position, (index, path, _) in enumerate(outputs):
            value = scope.ctx.call("tuple_get_item", node, scope.ctx.constant(position))
            structure = result.get(index, empty_like(region.params[index].type))
            result[index] = placed(structure, path, value)
        for index, structure in result.items():
            self.accumulate(scope, region.args[index], structure)

    def visit_LoopRegion(self, loop: core.LoopRegion, ctx) -> None:
        """A backward loop running the iterations in reverse.

        Its carries are the gradient of each forward carry and, for each value the
        body reads from outside, a sum of that value's gradient over the iterations.
        """
        scope, gradient = ctx
        trip = trip_count(loop)
        carried = len(loop.yield_values)
        if not carried:
            raise ValueError(f"differentiate: a gradient reaches a loop with no carries{expr.diagnostic_suffix(loop)}")
        parts = gradient if isinstance(loop.type, types.TupleType) else (gradient,)
        if trip == 0:
            for arg, part in zip(loop.args, parts):
                self.accumulate(scope, arg, part)
            return
        ctx = scope.ctx.enter_region(loop)
        index = expr.Var(name=self.fresh("s"), type=loop.induction_var.type)
        ctx.remember(index, index.type)
        roots = (loop.body, *loop.yield_values)
        active = {id(param) for param, arg in zip(loop.params, loop.args) if id(arg) in scope.active}
        invariant = (loop.induction_var, *loop.params[carried:])
        inner = new_scope(
            roots, (loop.induction_var, *loop.params), ctx, active, scope, loop, index, map(id, invariant)
        )
        while woken := {
            id(param) for param, value in zip(loop.params, loop.yield_values)
            if id(value) in inner.active and id(param) not in inner.active
        }:
            inner.active.update(woken)
            inner.walk(roots)
        carries = [
            position for position in range(carried)
            if id(loop.params[position]) in inner.active and is_float(loop.params[position].type)
        ]
        for position in carries:
            if isinstance(loop.params[position].type, types.TupleType):
                raise ValueError(f"differentiate: a loop carry of tuple type is not differentiated{expr.diagnostic_suffix(loop)}")
        captures = [
            position for position in range(carried, len(loop.params))
            if id(loop.params[position]) in inner.active and is_float(loop.params[position].type)
        ]
        params, inits = [], []
        for position in carries:
            param = loop.params[position]
            held = expr.Var(name=self.fresh(f"d{param.name}"), type=gradient_type(param.type))
            ctx.remember(held, held.type)
            params.append(held)
            inits.append(self.finish(parts[position], held.type, scope.ctx))
        sums = []
        for position in captures:
            for path, leaf in leaves(flat(loop.params[position].type)):
                held = expr.Var(name=self.fresh(f"g{loop.params[position].name}"), type=gradient_type(leaf))
                ctx.remember(held, held.type)
                sums.append((position, path, leaf, held))
                params.append(held)
                inits.append(scope.ctx.call("zeros", type=held.type))
        self.reverse(inner, [(loop.yield_values[position], held) for position, held in zip(carries, params)])
        updates = [
            self.finish(inner.gradients.get(id(loop.params[position])), held.type, ctx)
            for position, held in zip(carries, params)
        ]
        for position, path, leaf, held in sums:
            part = at(inner.gradients.get(id(loop.params[position])), path)
            updates.append(held if part is None else ctx.call("add", held, self.finish(part, leaf, ctx)))
        result_type = updates[0].type if len(updates) == 1 else types.TupleType(tuple(ctx.type_of(u) for u in updates))
        node = core.LoopRegion(
            induction_var=index, params=tuple(params), args=tuple(inits), body=updates[-1],
            yield_values=tuple(updates), extent=trip, step=1, start=0, type=result_type,
        )
        scope.ctx.remember(node, result_type)
        self.regions[id(node)] = RegionBackward(inner, node)

        def result(position):
            if len(updates) == 1:
                return node
            return scope.ctx.call("tuple_get_item", node, scope.ctx.constant(position))

        for slot, position in enumerate(carries):
            self.accumulate(scope, loop.args[position], result(slot))
        structures = {}
        for slot, (position, path, _, _) in enumerate(sums, start=len(carries)):
            held = structures.get(position, empty_like(loop.params[position].type))
            structures[position] = placed(held, path, result(slot))
        for position, structure in structures.items():
            self.accumulate(scope, loop.args[position], structure)

    def rebuild_region(self, backward: RegionBackward, scope: Scope) -> core.MeshRegion:
        node = backward.node
        inner = backward.scope
        body = inner.rebuilt(self, node.body)
        args = tuple(self.named(arg, scope) for arg in node.args)
        captures = sorted((*zip(node.params, args), *inner.region_params), key=capture_name)
        return replace(
            node,
            body=body,
            params=tuple(param for param, _ in captures),
            args=tuple(value for _, value in captures),
        )

    def named(self, node: expr.Expr, scope: Scope) -> expr.Expr:
        """*node* rebuilt with a binding name, so a region capturing it sorts by its printed name.

        Every later read of *node* in *scope* gets the same named value.
        """
        named = self.bound(scope.rebuilt(self, node), "grad")
        scope.rebuilder.keep(node, named)
        return named

    def rebuild_loop(self, backward: RegionBackward, scope: Scope) -> core.LoopRegion:
        node = backward.node
        inner = backward.scope
        updates = tuple(inner.rebuilt(self, value) for value in node.yield_values)
        captures = sorted(inner.region_params, key=capture_name)
        return replace(
            node,
            body=updates[-1],
            yield_values=updates,
            params=(*node.params, *(param for param, _ in captures)),
            args=(*(scope.rebuilt(self, arg) for arg in node.args), *(value for _, value in captures)),
        )

    def materialize(self, key: tuple, scope: Scope) -> expr.Expr:
        """The backward's access, in *scope*, to the forward value *key* names."""
        slot = (key[0], id(key[1]), *key[2:])
        held = scope.slots.get(slot)
        if held is not None:
            return held
        value = key[1]
        if key[0] == "node" and isinstance(value, (expr.Constant, core.ShapeOf)):
            result = replace(value)
        elif key[0] == "node" and isinstance(value, expr.Tuple):
            result = replace(value, elements=tuple(self.materialize(("node", item), scope) for item in value.elements))
        elif key[0] == "field" and self.is_recomputed(value, scope):
            result = self.materialize(("node", value), scope)
            current = value.type
            for index in key[2]:
                current = current.fields[index]
                result = tensor.get_item(result, index, current)
        elif key[0] == "node" and self.is_recomputed(value, scope):
            result = replace(value, args=tuple(self.materialize(("node", arg), scope) for arg in value.args))
        elif key[0] == "callee" and len(key) == 2 and (
            isinstance(scope.region, core.LoopRegion) or any(index is not None for index in self.callees[id(value)].saved_params)
        ):
            result = self.callee_saved(value, scope)
        elif scope.parent is None:
            result = tensor.get_item(self.saved, len(self.saved_keys), self.key_type(key), self.read_name(key))
            self.saved_keys.append(key)
        elif isinstance(scope.region, core.LoopRegion):
            result = self.materialize_in_loop(key, scope)
        else:
            if key[0] in ("node", "field") and any(value is param for param in scope.region.params):
                index = next(i for i, param in enumerate(scope.region.params) if param is value)
                arg = scope.region.args[index]
                outer_key = ("node", arg) if key[0] == "node" else projected_key(arg, key[2], scope.parent)
                outer = self.capture(outer_key, scope.parent)
            else:
                scope.extras.append(key)
                outer = self.capture(("extra", scope, len(scope.extras) - 1), scope.parent)
            if tensor.is_get_item(outer) and outer.args[0] is self.saved:
                index = outer.args[1].value
                result = tensor.get_item(self.saved_in(scope), index, self.key_type(key), self.read_name(key))
            else:
                result = expr.Var(name=self.fresh(self.key_name(key)[0] or "saved"), type=self.key_type(key))
                scope.region_params.append((result, outer))
        scope.remember_slot(slot, result)
        return result

    def capture(self, key: tuple, scope: Scope) -> expr.Expr:
        """``materialize``, with a binding name, for a region of *scope* to capture.

        The parser sorts a region's captures by their printed names, so each one
        needs its name before the printer would make one up.
        """
        named = self.bound(self.materialize(key, scope), self.key_name(key)[0] or "saved")
        scope.remember_slot((key[0], id(key[1]), *key[2:]), named)
        return named

    def bound(self, value: expr.Expr, base: str) -> expr.Expr:
        """*value*, bound to a fresh name from *base* unless it already has a name."""
        if isinstance(value, expr.Var) or expr.binding_name(value):
            return value
        return replace(value, metadata=(*value.metadata, expr.BindingMetadata(name=self.fresh(base))))

    def saved_in(self, scope: Scope) -> expr.Var:
        """``saved`` as a parameter of the region *scope*, so its items are read inside the mesh."""
        held = scope.slots.get(("saved",))
        if held is None:
            held = expr.Var(name=self.saved.name, type=self.saved.type)
            scope.region_params.append((held, self.saved))
            scope.remember_slot(("saved",), held)
        return held

    def read_name(self, key: tuple) -> str:
        """A name of its own for the backward's read of the saved value *key*."""
        return self.fresh(self.key_name(key)[0] or "saved_value")

    def materialize_in_loop(self, key: tuple, scope: Scope) -> expr.Expr:
        """The backward loop's access to a forward loop value.

        The induction value is computed again from the backward's own index. A
        value the body reads from outside is one more invariant parameter. Every
        other value differs per iteration: the forward stacks it, and the backward
        reads the row of the iteration it is undoing.
        """
        loop, ctx, value = scope.region, scope.ctx, key[1]
        trip = trip_count(loop)
        ordinal = ctx.call("sub", ctx.constant(trip - 1, scope.index.type.dtype), scope.index)
        if key[0] == "node" and value is loop.induction_var:
            coordinate = ordinal
            if loop.step != 1:
                coordinate = ctx.call("mul", coordinate, ctx.constant(loop.step, scope.index.type.dtype))
            if loop.start != 0:
                coordinate = ctx.call("add", coordinate, ctx.constant(loop.start, scope.index.type.dtype))
            return coordinate
        carried = len(loop.yield_values)
        if key[0] in ("node", "field") and any(value is param for param in loop.params[carried:]):
            position = next(i for i, param in enumerate(loop.params) if param is value)
            arg = loop.args[position]
            outer_key = ("node", arg) if key[0] == "node" else projected_key(arg, key[2], scope.parent)
            outer = self.capture(outer_key, scope.parent)
            result = expr.Var(name=self.fresh(self.key_name(key)[0] or value.name), type=self.key_type(key))
            ctx.remember(result, result.type)
            scope.region_params.append((result, outer))
            return result
        held = self.key_type(key)
        owners = ctx.resolve_target().storage_owners
        scope.extras.append(key)
        outer = self.capture(("extra", scope, len(scope.extras) - 1), scope.parent)
        stacks = expr.Var(
            name=self.fresh(f"stack_{self.key_name(key)[0] or 'saved'}"),
            type=stacked(held, trip, owners, expr.diagnostic_suffix(self.key_node(key))),
        )
        ctx.remember(stacks, stacks.type)
        scope.region_params.append((stacks, outer))
        return self.row(stacks, held, ordinal, ctx)

    def is_recomputed(self, value: expr.Expr, scope: Scope) -> bool:
        """Whether *value* is computed again in *scope*, including a field of a recomputed tuple."""
        if id(value) in self.differ.recompute or self.recomputed(value, scope):
            return True
        return (
            tensor.is_get_item(value)
            and isinstance(value.args[1], expr.Constant)
            and self.is_recomputed(value.args[0], scope)
        )

    def recomputed(self, value: expr.Expr, scope: Scope) -> bool:
        """Whether *value*, of a loop body, is an Op's result that only invariant values reach.

        The backward body computes such a value again instead of stacking it: an
        index, or one layer's slice of a stacked weight.
        """
        return isinstance(scope.region, core.LoopRegion) and isinstance(value, expr.Call) and (
            id(value) in scope.invariant
        )

    def callee_saved(self, call: expr.Call, scope: Scope) -> expr.Expr:
        """A callee's ``saved``, one item at a time.

        An item that is a parameter of the callee is the value the caller passed,
        which the caller holds as it holds its own values: saved, computed again
        when a selector chose it, or a parameter of the caller. Every other item
        is the callee's own, stacked on its own in a loop body.
        """
        derived = self.callees[id(call)]
        ref = call.target
        params = core.resolve(self.module, ref)[1].params
        supplied = dict(zip(
            (index for index, param in enumerate(params) if not (ref.path and param.is_const)),
            ref.arguments(call.args),
        ))
        items = []
        for position, index in enumerate(derived.saved_params):
            arg = supplied.get(index)
            key = ("callee", call, position) if arg is None else ("node", arg)
            items.append(self.materialize(key, scope))
        return scope.ctx.remember(tensor.pack(tuple(items)), derived.saved)

    def row(self, stacks: expr.Expr, type_: types.Type, row: expr.Expr, ctx: autodiff.Context) -> expr.Expr:
        """Row *row*, a scalar, of the stacks of a value of *type_*, shaped as that value."""
        if isinstance(type_, types.TupleType):
            value = tensor.pack(tuple(
                self.row(ctx.call("tuple_get_item", stacks, ctx.constant(index)), field, row, ctx)
                for index, field in enumerate(type_.fields)
            ))
            return ctx.remember(value, type_)
        starts = (row, *(ctx.constant(0, ctx.type_of(row).dtype) for _ in type_.shape))
        corner = ctx.remember(tensor.pack(starts), types.TupleType(tuple(ctx.type_of(start) for start in starts)))
        rank = len(type_.shape) + 1
        taken = ctx.call("slice", stacks, corner, sizes=(1, *type_.shape), strides=(1,) * rank)
        value = ctx.call("reshape", taken, new_shape=tuple(type_.shape))
        if ctx.type_of(value).layout == type_.layout:
            return value
        return ctx.call("reshard", value, layout=types.normalize_layout(type_.layout), storage=type_.storage)

    def key_node(self, key: tuple) -> expr.Expr:
        """The forward value *key* comes from: an inner region's value for an extra result."""
        if key[0] == "extra":
            _, scope, index = key
            return self.key_node(scope.extras[index])
        return key[1]

    def key_type(self, key: tuple) -> types.Type:
        if key[0] == "node":
            return key[1].type
        if key[0] == "field":
            return field_type(key[1].type, key[2])
        if key[0] == "callee":
            saved = self.callees[id(key[1])].saved
            return saved if len(key) == 2 else saved.fields[key[2]]
        _, scope, index = key
        inner = self.key_type(scope.extras[index])
        if isinstance(scope.region, core.LoopRegion):
            owners = scope.ctx.resolve_target().storage_owners
            return stacked(inner, trip_count(scope.region), owners, "")
        return inner

    def record(self, index: int, key: tuple) -> Saved:
        name, origin = self.key_name(key)
        return Saved(name or f"v{index}", self.key_type(key), origin, self.buffer(key), self.is_parameter(key))

    def buffer(self, key: tuple) -> Saved | None:
        """The buffer a saved view keeps alive; None for a value that is its own, or not a node.

        A buffer without a name is ``v<i>`` as a saved value is: its own index when
        it is saved too, else the next index after ``saved``, one per buffer.
        """
        if key[0] != "node":
            return None
        owners = self.top.ctx.resolve_target().storage_owners
        root = key[1]
        while isinstance(root, expr.Call) and (position := access.aliased_operand(root, owners)) is not None:
            root = root.args[position]
        if root is key[1]:
            return None
        name, origin = self.key_name(("node", root))
        if name is None:
            index = next((i for i, held in enumerate(self.saved_keys) if held[0] == "node" and held[1] is root), None)
            fallback = f"v{len(self.saved_keys) + len(self.unsaved)}"
            name = f"v{index}" if index is not None else self.unsaved.setdefault(id(root), fallback)
        return Saved(name, root.type, origin, parameter=self.is_parameter(("node", root)))

    def is_parameter(self, key: tuple) -> bool:
        return key[0] in ("node", "field") and any(key[1] is param for param in self.function.params)

    def key_name(self, key: tuple) -> tuple[str | None, str]:
        """The name and the origin a saved value is reported with."""
        if key[0] == "extra":
            _, scope, index = key
            name, origin = self.key_name(scope.extras[index])
            if isinstance(scope.region, core.LoopRegion):
                return name, f"stack of {trip_count(scope.region)}: {origin}"
            return name, origin
        if key[0] == "callee":
            ref = key[1].target
            item = "" if len(key) == 2 else f"[{key[2]}]"
            return f"{ref.qualified_name}.saved{item}", f"call {ref.qualified_name}  {expr.span_text(key[1], column=False, short=True) or ''}".rstrip()
        if key[0] == "field":
            name, origin = self.key_name(("node", key[1]))
            suffix = "".join(f"[{index}]" for index in key[2])
            return (None if name is None else f"{name}{suffix}"), origin
        node = key[1]
        if isinstance(node, expr.Var):
            return node.name, "parameter" if any(node is param for param in self.function.params) else "carry"
        if not isinstance(node, expr.Call):
            name = type(node).__name__
        elif isinstance(node.target, core.FunctionRef):
            name = f"call {node.target.qualified_name}"
        else:
            kind = getattr(node.target, "kind", None)
            name = kind.value if isinstance(kind, Enum) else expr.op_registry.schema_of(type(node.target)).name
        bound = expr.binding_name(node)
        return (bound if bound and bound.isidentifier() else None), f"{name}  {expr.span_text(node, column=False, short=True) or ''}".rstrip()

    def forward(self) -> core.Function:
        function = self.function
        params = tuple(replace(param) for param in function.params)
        cloner = ForwardCloner(self)
        env = {id(old): new for old, new in zip(function.params, params)}
        body = cloner.visit(function.body, env)
        results = fields_of(function.return_type)
        if not isinstance(function.return_type, types.TupleType):
            kept = (body,)
        elif isinstance(body, expr.Tuple):
            kept = body.elements
        else:
            kept = tensor.unpack(body, results)
        saved = tensor.pack(tuple(cloner.saved_value(key, env) for key in self.saved_keys))
        return core.Function.from_parts(
            name=function.name,
            params=params,
            body=tensor.pack((*kept, saved)),
            return_type=types.TupleType((*results, self.saved.type)),
        )


def rebuild_structure(type_: types.Type, found) -> expr.Expr:
    """The values *found*, one per tensor leaf of *type_*, packed as *type_* nests them."""
    if isinstance(type_, types.TupleType):
        return tensor.pack(tuple(rebuild_structure(item, found) for item in type_.fields))
    return next(found)


class Rebuilder(core.ExprCloner):
    """A copy of one scope's backward values that reads each forward value through its slot.

    A forward value of the scope, a callee's saved placeholder, and a backward
    region or loop are known by identity; any other value is copied with its
    operands rebuilt.
    """

    def __init__(self, owner: FunctionDifferentiator, scope: Scope) -> None:
        super().__init__()
        self.owner = owner
        self.scope = scope

    def default_visit(self, node: expr.Expr, ctx) -> expr.Expr:
        owner, scope = self.owner, self.scope
        node = owner.rule_origins.get(id(node), node)
        if id(node) in scope.nodes:
            return owner.materialize(("node", node), scope)
        if id(node) in owner.placeholders:
            return owner.materialize(owner.placeholders[id(node)], scope)
        projected = forward_projection(node, scope, owner.rule_origins)
        if projected is not None:
            return owner.materialize(projected, scope)
        if id(node) in owner.regions:
            backward = owner.regions[id(node)]
            rebuild = owner.rebuild_loop if isinstance(node, core.LoopRegion) else owner.rebuild_region
            return rebuild(backward, scope)
        return super().default_visit(node, ctx)

    def keep(self, node: expr.Expr, value: expr.Expr) -> None:
        """Answer *value* for every later visit of *node*."""
        self.memo[id(node)] = (node, value)


class Inliner(core.BindingSubstitutionCloner):
    """A copy with each region of one mesh replaced by its body, its params bound to its args."""

    def __init__(self, mesh: types.Mesh) -> None:
        super().__init__()
        self.mesh = mesh

    def visit_MeshRegion(self, node: core.MeshRegion, ctx) -> expr.Expr:
        if node.mesh != self.mesh:
            return super().visit_MeshRegion(node, ctx)
        inner = dict(ctx)
        inner.update((id(param), self.visit(arg, ctx)) for param, arg in zip(node.params, node.args))
        return self.visit(node.body, inner)

    def visit_Call(self, node: expr.Call, ctx) -> expr.Expr:
        copied = super().visit_Call(node, ctx)
        held, index = copied.args[0] if copied.args else None, copied.args[-1] if copied.args else None
        if tensor.is_get_item(copied) and isinstance(held, expr.Tuple) and isinstance(index, expr.Constant):
            return held.elements[index.value]
        return copied


def enclose(body: expr.Expr, mesh: types.Mesh, params: tuple[expr.Var, ...]) -> core.MeshRegion:
    """*body* as the whole-function region of *mesh*, the backward regions of that mesh inlined.

    A function that opens a mesh runs no op outside it. The region binds one
    copy of each parameter, in order, to that parameter; it prints as a
    ``with`` on the class body's mesh.
    """
    inner = tuple(replace(param) for param in params)
    region_body = Inliner(mesh).visit(body, {id(old): new for old, new in zip(params, inner)})
    return core.MeshRegion(mesh=mesh, params=inner, args=params, body=region_body, type=region_body.type)


class ForwardCloner(core.BindingSubstitutionCloner):
    """A copy of the forward that also returns, last, what the backward reads."""

    def __init__(self, owner: FunctionDifferentiator) -> None:
        super().__init__()
        self.owner = owner
        self.calls: dict[int, expr.Call] = {}
        self.regions: dict[int, tuple[core.MeshRegion, int]] = {}
        self.scopes = {
            id(backward.scope.region): backward.scope
            for backward in owner.regions.values()
        }
        self.loops: dict[int, tuple[core.LoopRegion, int, tuple[int, ...]]] = {}

    def visit_Call(self, node: expr.Call, ctx) -> expr.Expr:
        copied = super().visit_Call(node, ctx)
        if not isinstance(node.target, core.FunctionRef) or id(node) not in self.owner.callees:
            return copied
        copied = expr.remove_metadata(copied, expr.BindingMetadata)
        self.calls[id(node)] = copied
        return tensor.repack(copied, node.type, expr.binding_name(node))

    def visit_MeshRegion(self, node: core.MeshRegion, ctx) -> expr.Expr:
        copied = super().visit_MeshRegion(node, ctx)
        scope = self.scopes.get(id(node))
        if scope is None or not scope.extras:
            return copied
        inner = dict(ctx)
        inner.update((id(old), new) for old, new in zip(node.params, copied.params))
        results = fields_of(node.type)
        if isinstance(node.type, types.TupleType):
            kept = (
                copied.body.elements
                if isinstance(copied.body, expr.Tuple)
                else tensor.unpack(copied.body, results)
            )
        else:
            kept = (copied.body,)
        extras = tuple(self.saved_value(key, inner) for key in scope.extras)
        body = tensor.pack((*kept, *extras))
        region = replace(copied, body=body, type=body.type)
        self.regions[id(node)] = (region, len(results))
        return tensor.repack(region, node.type)

    def visit_LoopRegion(self, node: core.LoopRegion, ctx) -> expr.Expr:
        """The loop with one more carry per tensor the backward reads from an iteration.

        Each such carry is a stack: iteration ``(t - start) // step`` writes its
        row, and the stacks leave the loop as extra results.
        """
        copied = super().visit_LoopRegion(node, ctx)
        scope = self.scopes.get(id(node))
        if scope is None or not scope.extras:
            return copied
        inner = dict(ctx)
        inner[id(node.induction_var)] = copied.induction_var
        inner.update((id(old), new) for old, new in zip(node.params, copied.params))
        dtype = node.induction_var.type.dtype
        ordinal = copied.induction_var
        if node.start != 0:
            ordinal = autodiff.build("sub", ordinal, autodiff.scalar(node.start, dtype))
        if node.step != 1:
            ordinal = autodiff.build("floor_div", ordinal, autodiff.scalar(node.step, dtype))
        trip = trip_count(node)
        carried = len(node.yield_values)
        stacks, inits, updates, counts = [], [], [], []
        for key in scope.extras:
            value = self.saved_value(key, inner)
            type_ = self.owner.key_type(key)
            found = list(leaves(flat(type_)))
            counts.append(len(found))
            for path, leaf in found:
                piece = value
                for index in path:
                    piece = tensor.get_item(piece, index, leaf)
                stack_type = stacked(leaf, trip, scope.ctx.resolve_target().storage_owners, "")
                stack = expr.Var(name=self.owner.fresh(f"stack_{self.owner.key_name(key)[0] or 'v'}"), type=stack_type)
                stacks.append(stack)
                inits.append(autodiff.build("zeros", type=stack_type))
                corner = tensor.pack((ordinal, *(autodiff.scalar(0, dtype) for _ in leaf.shape)))
                updates.append(autodiff.build(
                    "insert_slice", stack, autodiff.build("reshape", piece, new_shape=(1, *leaf.shape)), corner
                ))
        loop = replace(
            copied,
            params=(*copied.params[:carried], *stacks, *copied.params[carried:]),
            args=(*copied.args[:carried], *inits, *copied.args[carried:]),
            yield_values=(*copied.yield_values, *updates),
            body=updates[-1],
            type=types.TupleType(()),
        )
        self.loops[id(node)] = (loop, carried, tuple(counts))
        if carried == 1:
            return tensor.get_item(loop, 0, node.type)
        return tensor.pack(tuple(tensor.get_item(loop, index, item) for index, item in enumerate(node.type.fields)))

    def saved_value(self, key: tuple, env) -> expr.Expr:
        """The forward value *key* names, in the scope *env* binds."""
        if key[0] == "node":
            return self.visit(key[1], env)
        if key[0] == "field":
            value = self.visit(key[1], env)
            current = key[1].type
            for index in key[2]:
                current = current.fields[index]
                value = value.elements[index] if isinstance(value, expr.Tuple) else tensor.get_item(value, index, current)
            return value
        if key[0] == "callee":
            derived = self.owner.callees[id(key[1])]
            saved = tensor.get_item(self.calls[id(key[1])], derived.results, derived.saved)
            return saved if len(key) == 2 else tensor.get_item(saved, key[2], derived.saved.fields[key[2]])
        _, scope, index = key
        self.visit(scope.region, env)
        if isinstance(scope.region, core.LoopRegion):
            loop, carried, counts = self.loops[id(scope.region)]
            type_ = self.owner.key_type(key)
            first = carried + sum(counts[:index])
            found = [tensor.get_item(loop, first + offset, leaf) for offset, (_, leaf) in enumerate(leaves(flat(type_)))]
            return rebuild_structure(type_, iter(found))
        region, results = self.regions[id(scope.region)]
        return tensor.get_item(region, results + index, self.owner.key_type(key))
