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
from tilefoundry import target as tilefoundry_target
from tilefoundry.interfaces import access, autodiff, typeinfer
from tilefoundry.ir import core, dim, expr, types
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
    if module.metadata.get(GENERATED) in ("forward", "backward"):
        raise ValueError(
            f"differentiate: {module.name!r} is a module that differentiate generated; "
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
    values = core.collect_exprs(function.body) if function.body is not None else ()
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
    body_fn = (
        function.reference_fn
        if function.body is None
        and function is module.entry_function()
        and function.reference_fn is not None
        and not has_custom_vjp(module, function)
        else function
    )
    values = core.collect_exprs(body_fn.body) if body_fn.body is not None else ()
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
    if call is not None and not has_custom_vjp(module, function):
        refuse(
            selector,
            f"{variable!r} is the result of calling {call.target.qualified_name!r}; "
            "only a value an Op computes is recomputed",
        )
    if not isinstance(value, expr.Call):
        refuse(selector, f"{variable!r} is a {type(value).__name__}; only a value an Op computes is recomputed")
    return value


def chosen(module: core.Module, choice: object, skipped) -> list[expr.Expr]:
    """The values *choice* names in *module*; :data:`WHOLE` reaches its subtree but *skipped*."""
    if choice is not WHOLE:
        return [value_of(module.name, module, name, variable) for name, variable in sorted(choice, key=str)]
    result: list[expr.Expr] = []
    for owner in core.module_definition_order(module):
        if id(owner) in skipped or owner.metadata.get("vjp") == "none":
            continue
        entry = owner.entry_function()
        owner_has_custom_vjp = has_custom_vjp(owner, entry)
        for function in owner.functions:
            if not isinstance(function, core.Function):
                continue
            if function.body is not None:
                result.extend(selectable(function))
            elif (
                function is entry
                and function.reference_fn is not None
                and not owner_has_custom_vjp
            ):
                result.extend(selectable(function.reference_fn))
    return result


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


def has_custom_vjp(module: core.Module, function: core.Function) -> bool:
    """Whether *function* is the entry of *module* and declares a sibling ``vjp``."""
    return (
        module.metadata.get(GENERATED) is None
        and function is module.entry_function()
        and any(each is not function and each.name == "vjp" for each in module.functions)
    )


def field_type_at(type_: types.Type, path: tuple[int, ...]) -> types.Type:
    """Resolve the nested tuple field type at *path*."""
    current = type_
    for index in path:
        current = current.fields[index]
    return current


def forward_projection(node: expr.Expr, scope: "Scope") -> tuple[expr.Expr, tuple[int, ...]] | None:
    """Resolve a constant ``TupleGetItem`` chain rooted at a forward non-Tuple value."""
    indices: list[int] = []
    current = node
    while tensor.is_get_item(current) and isinstance(current.args[1], expr.Constant):
        indices.append(int(current.args[1].value))
        current = current.args[0]
    if not indices or id(current) not in scope.nodes or isinstance(current, expr.Tuple):
        return None
    return current, tuple(reversed(indices))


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


def projection_paths(type_: types.Type, prefix=()) -> tuple[tuple[int, ...], ...]:
    """The field paths of a possibly nested tuple, with a scalar's empty path."""
    if not isinstance(type_, types.TupleType):
        return (prefix,)
    return tuple(
        path
        for index, field in enumerate(type_.fields)
        for path in projection_paths(field, (*prefix, index))
    )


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


@dataclass(frozen=True)
class SavedPlan:
    """The authored saved requests and their physical slot metadata."""

    requests: tuple[tuple[expr.Var, tuple], ...]
    values: tuple[Saved, ...]
    saved_params: tuple[int | None, ...]


def same_saved_key(left: tuple, right: tuple) -> bool:
    if left[0] != right[0]:
        return False
    if left[0] in ("extra", "field"):
        return left[1] is right[1] and left[2] == right[2]
    if left[0] == "callee":
        return left[1] is right[1] and left[2:] == right[2:]
    if left[0] in ("save", "save_bwd"):
        return left[1] == right[1]
    return left[1] is right[1]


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


@dataclass
class ForwardScope:
    """One lexical forward scope and the values bound directly within it."""

    node: core.MeshRegion | core.LoopRegion | None
    parent: "ForwardScope | None"
    roots: tuple[expr.Expr, ...] = ()
    values: dict[int, expr.Expr] = field(default_factory=dict)

    def bind(self, value: expr.Expr) -> None:
        self.values[id(value)] = value


class ForwardScopeIndexer(core.ExprWalker[None]):
    """Index values by their lexical forward scope, not by data dependencies."""

    def __init__(self, function: core.Function) -> None:
        super().__init__()
        self.function = function
        self.top = ForwardScope(None, None, (function.body,))
        self.current = self.top
        self.scopes = {id(self.top): self.top}
        self.regions: dict[int, ForwardScope] = {}

    def dispatch_visit(self, node: expr.Expr, ctx) -> None:
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is not None:
            return method(node, ctx)
        self.current.bind(node)
        for child in core.expr_children(node):
            self.visit(child, ctx)

    def default_visit(self, node: expr.Expr, ctx) -> None:
        self.current.bind(node)
        super().default_visit(node, ctx)

    def visit_MeshRegion(self, node: core.MeshRegion, ctx) -> None:
        self.region(node, node.body)

    def visit_LoopRegion(self, node: core.LoopRegion, ctx) -> None:
        self.region(node, node.body, *node.yield_values)

    def region(self, node, *roots: expr.Expr) -> None:
        outer = self.current
        for arg in node.args:
            self.visit(arg, None)
        held = self.regions.get(id(node))
        if held is not None:
            held.bind(node)
            self.current.bind(node)
            return
        inner = ForwardScope(node, outer, roots)
        self.regions[id(node)] = inner
        self.scopes[id(inner)] = inner
        self.current = inner
        if isinstance(node, core.LoopRegion):
            inner.bind(node.induction_var)
        for param in node.params:
            inner.bind(param)
        for root in roots:
            self.visit(root, None)
        self.current = outer
        outer.bind(node)

    def run(self) -> dict[int, ForwardScope]:
        self.visit(self.function.body, None)
        for param in self.function.params:
            self.top.bind(param)
        return self.scopes


def forward_scopes(function: core.Function) -> dict[int, ForwardScope]:
    """Index each value by its forward lexical scope without following operands."""
    return ForwardScopeIndexer(function).run()


class RetainedCloner(core.BindingSubstitutionCloner):
    """Clone retained function bodies and record their reachable call graph."""

    def __init__(self, module: core.Module, roots: tuple[core.Function, ...]) -> None:
        super().__init__()
        self.source = module
        self.roots = roots
        self.current = module
        self.required: set[int] = {id(module), *(id(root) for root in roots)}
        self.reachable: set[int] = {id(module)}
        self.pending: list[tuple[core.Module, core.Function]] = []
        self.modules: dict[int, core.Module] = {}
        self.functions: dict[int, core.Function] = {}
        self.aliases: dict[int, dict[str, core.Module]] = {}
        self.alias_keys: dict[tuple[int, core.FunctionRef], str] = {}

    def visit_Call(self, node: expr.Call, ctx) -> expr.Call:
        if isinstance(node.target, core.FunctionRef):
            owner, function = core.resolve(self.current, node.target)
            for each in (*core.descend(self.current, node.target), owner):
                if id(each) not in self.reachable:
                    self.reachable.add(id(each))
                    self.required.add(id(each))
            entry = owner.entry_function() if node.target.name is None or owner.entry is not None else None
            if entry is not None and id(entry) not in self.required:
                self.required.add(id(entry))
                self.pending.append((owner, entry))
            if id(function) not in self.required:
                self.required.add(id(function))
                self.pending.append((owner, function))
            if node.target.name is None and sum(isinstance(part, str) for part in node.target.path) > 1:
                if any(each.weights for each in core.module_definition_order(owner)):
                    raise ValueError(
                        f"differentiate: nested retained entry {node.target.qualified_name!r} owns constants; "
                        "moving its resource path is not supported"
                    )
                key = (id(self.current), node.target)
                alias = self.alias_keys.get(key)
                if alias is None:
                    names = {
                        *self.current.children,
                        *self.aliases.get(id(self.current), {}),
                        *(function.name for function in self.current.functions),
                    }
                    index = len(self.alias_keys)
                    alias = f"retained_{index}"
                    while alias in names:
                        index += 1
                        alias = f"retained_{index}"
                    self.alias_keys[key] = alias
                    self.aliases.setdefault(id(self.current), {})[alias] = owner
                copied = super().visit_Call(node, ctx)
                return replace(copied, target=core.FunctionRef((alias,)))
        return super().visit_Call(node, ctx)

    def function(self, module: core.Module, function: core.Function) -> core.Function:
        held = self.functions.get(id(function))
        if held is not None:
            return held
        if not isinstance(function, core.Function):
            return function
        if function.body is None:
            if function.reference_fn is not None and function.reference_fn.body is not None:
                outer = self.current
                self.current = module
                self.visit(
                    function.reference_fn.body,
                    {id(param): param for param in function.reference_fn.params},
                )
                self.current = outer
            return function
        outer = self.current
        self.current = module
        params = tuple(replace(param) for param in function.params)
        env = {id(old): new for old, new in zip(function.params, params)}
        body = self.visit(function.body, env)
        self.current = outer
        held = replace(function, params=params, body=body)
        self.functions[id(function)] = held
        return held

    def module(self) -> core.Module:
        """Copy the complete callable trees reachable from the authored roots."""
        self.pending.extend((self.source, root) for root in self.roots)
        while self.pending:
            owner, function = self.pending.pop()
            self.function(owner, function)
        for source in core.module_definition_order(self.source):
            if id(source) not in self.reachable:
                continue
            functions = [
                self.function(source, function)
                for function in source.functions
                if id(function) in self.required and (source is not self.source or function is not self.roots[0])
            ]
            children = {}
            for key, slot in source.children.items():
                retained = tuple(
                    self.modules[id(each)] if id(each) in self.modules else each
                    for each in core.instances(slot)
                )
                children[key] = retained if isinstance(slot, tuple) else retained[0]
            children.update(self.aliases.get(id(source), {}))
            entry = self.roots[1].name if source is self.source else source.entry
            if source is not self.source and entry is not None and not any(
                id(function) in self.required and function.name == entry for function in source.functions
            ):
                entry = None
            self.modules[id(source)] = replace(source, functions=tuple(functions), children=children, entry=entry)
        return self.modules[id(self.source)]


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
        self.raw_helpers: dict[int, tuple[core.Function, ...]] = {}
        self.slots: dict[int, dict[str, tuple]] = {}
        self.passthrough_slots: dict[int, set[str]] = {}

    def derive_reference_body(
        self,
        ref_mod: core.Module,
        ref_entry: core.Function,
        trainable: tuple[int, ...],
    ) -> tuple[Derived, tuple[core.Function, ...], tuple[core.Function, ...]]:
        """Differentiate *ref_entry* in *ref_mod* as a rank-local non-root function."""
        self.owned[id(ref_mod)] = []
        self.raw_helpers[id(ref_mod)] = ()
        self.slots[id(ref_mod)] = {}
        self.passthrough_slots[id(ref_mod)] = set()
        derived = FunctionDifferentiator(self, ref_mod, ref_entry, trainable, False).run()
        fwd_helpers = tuple(d.forward for _, d in self.owned[id(ref_mod)])
        bwd_helpers = tuple(d.backward for _, d in self.owned[id(ref_mod)])
        return derived, fwd_helpers, bwd_helpers

    def normalize_boundary_hooks(
        self,
        module: core.Module,
        entry: core.Function,
        custom: core.Function,
        save: core.Function | None,
    ) -> tuple[core.Module, core.Function, core.Function, core.Function | None]:
        """Lift a pass-boundary entry into a same-module helper so ``output`` is addressable."""
        if not entry.is_boundary:
            return module, entry, custom, save
        used = {*module.children, *(fn.name for fn in module.functions), *module.methods}
        kernel_name = fresh_name(f"{entry.name}_kernel", used)
        ref_copy = (
            None
            if entry.reference_fn is None
            else replace(entry.reference_fn, name=kernel_name, display_name=kernel_name)
        )
        kernel_fn = replace(entry, name=kernel_name, reference_fn=ref_copy)
        meshes = outer_mesh_chain(
            entry.reference_fn.body
            if entry.reference_fn is not None and entry.reference_fn.body is not None
            else (save.body if save is not None else None)
        )
        outer_params = tuple(replace(param) for param in entry.params)
        inner_params = tuple(
            expr.Var(name=f"{param.name}_in", type=param.type, annotation=param.annotation)
            if meshes
            else param
            for param in outer_params
        )
        call = expr.Call(
            core.FunctionRef((), kernel_name),
            inner_params,
            type=entry.return_type,
            metadata=(expr.BindingMetadata("output"),),
        )
        wrapped_body = (
            wrap_mesh_chain(call, meshes, outer_params, inner_vars=inner_params)
            if meshes
            else call
        )
        wrapped_entry = core.Function.from_parts(
            name=entry.name,
            params=outer_params,
            body=wrapped_body,
            return_type=entry.return_type,
            return_annotation=entry.return_annotation,
        )
        methods = dict(module.methods)
        entry_impl = methods.get(f"{entry.name}_impl") or methods.pop("impl", None)
        if entry_impl is not None:
            methods[f"{kernel_name}_impl"] = entry_impl
        functions = tuple(
            wrapped_entry if fn is entry else fn for fn in (*module.functions, kernel_fn)
        )
        normalized = core.Module(
            name=module.name,
            functions=functions,
            entry=module.entry,
            children=module.children,
            target=module.target,
            topologies=module.topologies,
            metadata={k: v for k, v in module.metadata.items() if k != "vjp"},
            methods=methods,
        )
        return normalized, wrapped_entry, custom, save

    def synthesize_reference_hooks(
        self,
        module: core.Module,
        entry: core.Function,
    ) -> tuple[core.Module, core.Function, core.Function, core.Function | None]:
        """Auto-differentiate a Tier-2 ``@reference`` pass boundary into flat same-module hooks."""
        assert entry.reference_fn is not None and entry.reference_fn.body is not None
        ref_entry = core.Function.from_parts(
            name=entry.name,
            params=entry.reference_fn.params,
            body=entry.reference_fn.body,
            return_type=entry.return_type,
            return_annotation=entry.return_annotation,
        )
        other_fns = tuple(fn for fn in module.functions if fn is not entry)
        ref_mod = replace(
            module,
            functions=tuple(ref_entry if fn is entry else fn for fn in module.functions),
        )
        trainable = tuple(
            idx
            for idx, param in enumerate(ref_entry.params)
            if not param.is_const and is_float(param.type)
        )
        sub = Differentiator(self.recompute, module.target or self.target)
        ref_derived, fwd_helper_fns, bwd_helper_fns = sub.derive_reference_body(
            ref_mod, ref_entry, trainable
        )

        resolved_target = module.target or self.target
        owners = (
            resolved_target.storage_owners
            if resolved_target is not None
            else tilefoundry_target.StorageOwners()
        )
        saved_fields = ref_derived.saved.fields
        saved_params = ref_derived.saved_params
        computed_indices = tuple(i for i, p_idx in enumerate(saved_params) if p_idx is None)
        mat_saved_types = tuple(materialize_boundary_type(f_type, owners) for f_type in saved_fields)

        ref_bwd = ref_derived.backward
        cot_vars = tuple(
            expr.Var(name=p.name, type=p.type, annotation=p.annotation)
            for p in ref_bwd.params[:-1]
        )
        taken_names = {v.name for v in cot_vars}
        vjp_saved_vars: list[expr.Var] = []
        for idx, item_type in enumerate(mat_saved_types):
            p_idx = saved_params[idx]
            if p_idx is not None and not computed_indices:
                name = entry.params[p_idx].name
            else:
                base = entry.params[p_idx].name if p_idx is not None else f"aux_{idx}"
                name = fresh_name(base, taken_names)
            taken_names.add(name)
            vjp_saved_vars.append(expr.Var(name=name, type=item_type, annotation=item_type))

        ref_cot_vars = tuple(replace(v) for v in cot_vars)
        ref_saved_vars = tuple(replace(v) for v in vjp_saved_vars)
        bwd_env = {
            **{id(old): new for old, new in zip(ref_bwd.params[:-1], ref_cot_vars, strict=True)},
            id(ref_bwd.params[-1]): tensor.pack(ref_saved_vars),
        }
        vjp_ref = core.Function.from_parts(
            name="vjp",
            params=(*ref_cot_vars, *ref_saved_vars),
            body=core.BindingSubstitutionCloner().visit(ref_bwd.body, bwd_env),
            return_type=ref_bwd.return_type,
            return_annotation=ref_bwd.return_type,
        )
        vjp_boundary = core.Function.from_parts(
            name="vjp",
            params=(*cot_vars, *vjp_saved_vars),
            body=None,
            return_type=ref_bwd.return_type,
            return_annotation=ref_bwd.return_type,
            reference_fn=vjp_ref,
        )

        if not computed_indices:
            mod_with_vjp = replace(
                module,
                functions=(*module.functions, vjp_boundary, *bwd_helper_fns),
            )
            return self.normalize_boundary_hooks(mod_with_vjp, entry, vjp_boundary, None)

        meshes = outer_mesh_chain(entry.reference_fn.body)
        ref_fwd = ref_derived.forward
        fwd_ref_params = tuple(replace(p) for p in entry.params)
        fwd_env = {id(old): new for old, new in zip(ref_fwd.params, fwd_ref_params, strict=True)}
        inlined_fwd = core.BindingSubstitutionCloner().visit(ref_fwd.body, fwd_env)
        for m in meshes:
            inlined_fwd = Inliner(m).visit(inlined_fwd, {id(p): p for p in fwd_ref_params})

        out_fields = fields_of(entry.return_type)
        assert isinstance(inlined_fwd, expr.Tuple)
        kept_exprs = inlined_fwd.elements[:-1]
        saved_pack = inlined_fwd.elements[-1]
        saved_elems = (
            saved_pack.elements
            if isinstance(saved_pack, expr.Tuple)
            else tensor.unpack(saved_pack, saved_fields)
        )
        aux_exprs = tuple(
            materialize_boundary_expr(saved_elems[i], mat_saved_types[i], owners)
            for i in computed_indices
        )
        wrapped_fwd_body = wrap_mesh_chain(tensor.pack((*kept_exprs, *aux_exprs)), meshes, fwd_ref_params)
        raw_return_type = types.TupleType(
            (*out_fields, *(mat_saved_types[i] for i in computed_indices))
        )
        used = {*module.children, *(fn.name for fn in module.functions), *module.methods, "save", "vjp"}
        fwd_kernel_name = fresh_name(f"{entry.name}_kernel", used)
        fwd_aux_ref = core.Function.from_parts(
            name=fwd_kernel_name,
            params=fwd_ref_params,
            body=wrapped_fwd_body,
            return_type=raw_return_type,
            return_annotation=raw_return_type,
        )
        fwd_aux_fn = core.Function.from_parts(
            name=fwd_kernel_name,
            params=tuple(replace(p) for p in entry.params),
            body=None,
            return_type=raw_return_type,
            return_annotation=raw_return_type,
            reference_fn=fwd_aux_ref,
        )

        raw_name = fresh_name("raw", {p.name for p in entry.params})
        outer_entry_params = tuple(replace(p) for p in entry.params)
        inner_entry_params = tuple(
            expr.Var(name=f"{p.name}_in", type=p.type, annotation=p.annotation)
            if meshes
            else p
            for p in outer_entry_params
        )
        fwd_call = expr.Call(
            core.FunctionRef((), fwd_kernel_name),
            inner_entry_params,
            type=raw_return_type,
            metadata=(expr.BindingMetadata(raw_name),),
        )
        extracted_out = (
            tensor.pack(tuple(tensor.get_item(fwd_call, k, out_fields[k]) for k in range(len(out_fields))))
            if isinstance(entry.return_type, types.TupleType)
            else tensor.get_item(fwd_call, 0, out_fields[0])
        )
        composite_entry = core.Function.from_parts(
            name=entry.name,
            params=outer_entry_params,
            body=wrap_mesh_chain(extracted_out, meshes, outer_entry_params, inner_vars=inner_entry_params)
            if meshes
            else extracted_out,
            return_type=entry.return_type,
            return_annotation=entry.return_annotation,
        )

        used_param_indices = tuple(dict.fromkeys(p_idx for p_idx in saved_params if p_idx is not None))
        save_outer_params = tuple(
            expr.Var(
                name=entry.params[p_idx].name,
                type=entry.params[p_idx].type,
                annotation=entry.params[p_idx].annotation,
            )
            for p_idx in used_param_indices
        )
        raw_outer_var = expr.Var(name=raw_name, type=raw_return_type, annotation=raw_return_type)
        all_save_outer = (*save_outer_params, raw_outer_var)
        all_save_inner = tuple(
            expr.Var(name=f"{p.name}_s", type=p.type, annotation=p.annotation)
            if meshes
            else p
            for p in all_save_outer
        )
        param_to_save_var = {
            p_idx: all_save_inner[pos] for pos, p_idx in enumerate(used_param_indices)
        }
        raw_inner_var = all_save_inner[-1]
        save_items = [
            param_to_save_var[saved_params[s_idx]]
            if saved_params[s_idx] is not None
            else tensor.get_item(
                raw_inner_var, len(out_fields) + computed_indices.index(s_idx), mat_saved_types[s_idx]
            )
            for s_idx in range(len(saved_fields))
        ]
        save_inner_body = save_items[0] if len(save_items) == 1 else tensor.pack(tuple(save_items))
        save_return_type = (
            mat_saved_types[0] if len(mat_saved_types) == 1 else types.TupleType(mat_saved_types)
        )
        composite_save = core.Function.from_parts(
            name="save",
            params=all_save_outer,
            body=wrap_mesh_chain(save_inner_body, meshes, all_save_outer, inner_vars=all_save_inner)
            if meshes
            else save_inner_body,
            return_type=save_return_type,
            return_annotation=save_return_type,
        )

        composite_mod = core.Module(
            name=module.name,
            functions=(
                *other_fns,
                *fwd_helper_fns,
                *bwd_helper_fns,
                fwd_aux_fn,
                composite_save,
                vjp_boundary,
                composite_entry,
            ),
            entry=module.entry,
            children=module.children,
            target=module.target,
            topologies=module.topologies,
            metadata={k: v for k, v in module.metadata.items() if k != "vjp"},
        )
        return composite_mod, composite_entry, vjp_boundary, composite_save

    def declares_no_vjp(self, module: core.Module, entry: core.Function) -> bool:
        """Whether *module* opts out of autodiff or has an unrated pass boundary without vjp."""
        custom = self.custom_vjp(module, entry)
        if module.metadata.get("vjp") == "none":
            if custom is not None:
                raise ValueError(
                    f"differentiate: module {module.name!r} declares both 'vjp = None' and a 'vjp' function"
                )
            return True
        return entry.is_boundary and entry.reference_fn is None and custom is None

    def module(self, module: core.Module, wrt: tuple[str, ...] | None = None) -> tuple[core.Module, core.Module]:
        """The forward and backward of *module*; *wrt* ``None`` takes each trainable parameter."""
        if wrt is None and id(module) in self.modules:
            return self.modules[id(module)]
        original_module = module
        original_entry = module.entry_function()
        entry = original_entry
        if not isinstance(entry, core.Function) or (entry.body is None and not entry.is_boundary):
            raise ValueError(f"differentiate: the entry of {module.name!r} is not a HIR function with a body")
        custom = self.custom_vjp(module, entry)
        if self.declares_no_vjp(module, entry):
            raise ValueError(f"differentiate: module {module.name!r} defines no 'vjp'")
        save = self.custom_save(module, entry) if custom is not None else None
        if custom is not None and any(function.name == "backward" for function in module.functions):
            raise ValueError(f"differentiate: {module.name!r} declares a function named 'backward'")
        if custom is not None:
            module, entry, custom, save = self.normalize_boundary_hooks(module, entry, custom, save)
        elif entry.is_boundary and entry.reference_fn is not None:
            module, entry, custom, save = self.synthesize_reference_hooks(module, entry)
        self.owned[id(module)] = []
        self.raw_helpers[id(module)] = ()
        self.slots[id(module)] = {}
        self.passthrough_slots[id(module)] = set()
        roots = (entry, custom) if save is None else (entry, custom, save)
        retained = RetainedCloner(module, roots) if custom is not None else None
        retained_module = None if retained is None else retained.module()
        self.function(module, entry, None if wrt is None else wrt_indices(module, entry, wrt))
        functions = sorted(self.owned[id(module)], key=lambda pair: pair[0] is not entry)
        names = [function.name for function, _ in functions]
        if "backward" in names[1:]:
            raise ValueError(f"differentiate: {module.name!r} declares a function named 'backward'")
        children_forward, children_backward = {}, {}
        for key, pairs in self.slots[id(module)].items():
            forwards, backwards = zip(*pairs)
            indexed = isinstance(module.children[key], tuple)
            children_forward[key] = forwards if indexed else forwards[0]
            children_backward[key] = backwards if indexed else backwards[0]
        for key in self.passthrough_slots[id(module)]:
            children_forward[key] = module.children[key]
            if any(
                isinstance(node, expr.Call)
                and isinstance(node.target, core.FunctionRef)
                and node.target.path[:1] == (key,)
                for _, derived in functions
                for node in core.collect_exprs(derived.backward.body)
            ):
                children_backward[key] = module.children[key]

        if retained_module is None:
            forward_functions = tuple(derived.forward for _, derived in functions)
            backward_functions = tuple(derived.backward for _, derived in functions)
        else:
            forward_functions = (functions[0][1].forward, *retained_module.functions, *self.raw_helpers[id(module)])
            backward_functions = (functions[0][1].backward, *retained_module.functions, *self.raw_helpers[id(module)])
            retained_module = replace(retained_module, entry="backward")
            children_forward = retained_module.children
            children_backward = retained_module.children
        fwd_names = {fn.name for fn in forward_functions} | set(children_forward)
        bwd_names = {fn.name for fn in backward_functions} | set(children_backward)
        forward = core.Module(
            name=f"{module.name}Forward",
            functions=forward_functions,
            entry=module.entry,
            children=children_forward,
            target=module.target,
            topologies=module.topologies,
            metadata={GENERATED: "forward", "saved": functions[0][1].saved_values},
            methods={k: v for k, v in module.methods.items() if k not in fwd_names},
        )
        backward = core.Module(
            name=f"{module.name}Backward",
            functions=backward_functions,
            entry="backward",
            children=children_backward,
            target=module.target,
            topologies=module.topologies,
            metadata={GENERATED: "backward"},
            methods={k: v for k, v in module.methods.items() if k not in bwd_names},
        )
        for generated in (forward, backward):
            for function in generated.functions:
                context = typeinfer.TypeInferContext(
                    module=generated, function=function, target=generated.target or self.target
                )
                typeinfer.infer_function(function, context)
                verifier.verify_function(function, module=generated)
        if original_entry is not entry:
            self.functions[id(original_entry)] = self.functions[id(entry)]
        if wrt is None:
            self.modules[id(original_module)] = (forward, backward)
        return forward, backward

    def retain_passthrough_slot(self, module: core.Module, key: str) -> None:
        self.passthrough_slots[id(module)].add(key)

    def should_differentiate_call(self, module: core.Module, call: expr.Call) -> bool:
        """Whether *call* enters a differentiable callee rather than a non-differentiable child."""
        ref = call.target
        if not ref.path:
            return True
        if sum(isinstance(segment, str) for segment in ref.path) != 1 or ref.name is not None:
            return True
        key = ref.path[0]
        slot = core.instances(module.children[key])
        if all(
            self.declares_no_vjp(child, child.entry_function())
            for child in slot
        ):
            self.retain_passthrough_slot(module, key)
            return False
        return True

    def retain_raw_helper(self, module: core.Module, helper: core.Function) -> None:
        self.raw_helpers[id(module)] += (helper,)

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
        owner = FunctionDifferentiator(self, module, function, wrt, entry)
        derived = owner.custom() if self.custom_vjp(module, function) is not None else owner.run()
        self.functions[id(function)] = derived
        self.owned[id(module)].append((function, derived))
        return derived

    def custom_vjp(self, module: core.Module, function: core.Function) -> core.Function | None:
        """The concrete sibling VJP of a Module entry, if it declares one."""
        return self.sibling_hook(module, function, "vjp")

    def custom_save(self, module: core.Module, function: core.Function) -> core.Function | None:
        """The optional sibling save hook paired with an entry's ``vjp``."""
        if self.custom_vjp(module, function) is None:
            return None
        return self.sibling_hook(module, function, "save")

    def sibling_hook(
        self, module: core.Module, function: core.Function, name: str
    ) -> core.Function | None:
        """Validate and return a sibling HIR hook function named *name*, if present."""
        if module.metadata.get(GENERATED) is not None or function is not module.entry_function():
            return None
        found = tuple(each for each in module.functions if each is not function and each.name == name)
        if not found:
            return None
        hook = found[0]
        if not isinstance(hook, core.Function) or (hook.body is None and not hook.is_boundary):
            raise ValueError(f"differentiate: {module.name!r}.{name} is not a HIR function with a body")
        if any(
            isinstance(value, expr.Call) and value.target == core.FunctionRef()
            for value in core.collect_exprs(hook.body)
        ):
            raise ValueError(f"differentiate: {module.name!r}.{name} makes a recursive self-entry call")
        if any(
            isinstance(value, expr.Call) and isinstance(value.target, core.FunctionRef)
            and value.target.path and value.target.name is not None
            for value in core.collect_exprs(hook.body)
        ):
            raise ValueError(
                f"differentiate: {module.name!r}.{name} calls a child function by name; "
                "a HIR call must name the child instance's entry"
            )
        return hook

    def callee(self, module: core.Module, ref: core.FunctionRef, call: expr.Call) -> Derived:
        """Differentiate what *ref* calls from *module*, keeping the slot it lives in."""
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
        self.custom_vjp = differ.custom_vjp(module, function)
        self.custom_save = differ.custom_save(module, function) if self.custom_vjp is not None else None
        self.forward_owners: dict[int, ForwardScope] | None = None
        self.forward_scopes: dict[int, Scope] = {}
        self.custom_params: tuple[expr.Var, ...] = ()
        self.custom_nodes: set[int] = set()
        self.custom_regions: dict[int, tuple[Scope, list[tuple], expr.Expr | None]] = {}
        self.save_forward_inputs: tuple[tuple, ...] = ()
        self.save_computed: tuple[tuple[int, types.Type, str], ...] = ()
        self.save_bwd_inputs: tuple[tuple[tuple, Scope, expr.Expr | None], ...] = ()
        self.save_bwd_call: expr.Expr | None = None
        self.regions: dict[int, RegionBackward] = {}
        values = core.function_values(function)
        self.callees: dict[int, Derived] = {} if self.custom_vjp is not None else {
            id(value): differ.callee(module, value.target, value)
            for value in values
            if isinstance(value, expr.Call)
            and isinstance(value.target, core.FunctionRef)
            and differ.should_differentiate_call(module, value)
        }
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

    def cotangents(self) -> tuple[types.Type | None, ...]:
        results = fields_of(self.function.return_type)
        return tuple(gradient_type(item) if is_float(item) else None for item in results)

    def run(self) -> Derived:
        function = self.function
        results = fields_of(function.return_type)
        cotangents = self.cotangents()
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
            saved_params=self.derived_saved_params(),
        )

    def custom(self) -> Derived:
        """Wrap the entry's authored VJP using the ordinary saved-value machinery."""
        function = self.function
        vjp = self.differ.custom_vjp(self.module, function)
        cotangents = self.cotangents()
        leading = tuple(param for param in vjp.params[: sum(item is not None for item in cotangents)])
        wanted = tuple(item for item in cotangents if item is not None)
        for param, type_ in zip(leading, wanted, strict=False):
            self.require_type(param, type_, f"VJP parameter {param.name!r} cotangent")
        expected = len(wanted)
        post = vjp.params[expected:]
        if len(vjp.params) < expected:
            raise ValueError(f"differentiate: {self.module.name}.vjp has too few cotangent parameters")
        requests = []
        looped = core.innermost_loops(core.collect_exprs(function.body))
        save = self.custom_save
        save_inputs: list[tuple[expr.Var, tuple, Scope]] = []
        recompute_save = False
        if save is None:
            for param in post:
                value, scope = self.resolve_saved(param)
                if id(value) in looped:
                    raise ValueError(
                        f"differentiate: VJP parameter {param.name!r} names a value inside its own loop"
                    )
                self.require_type(param, value.type, f"VJP parameter {param.name!r} saved value")
                self.require_saved_placement(param, value, scope, vjp)
                requests.append((param, ("node", value), scope))
        else:
            for sparam in save.params:
                value, scope = self.resolve_saved(sparam)
                if id(value) in looped:
                    raise ValueError(
                        f"differentiate: save parameter {sparam.name!r} names a value inside its own loop"
                    )
                self.require_type(sparam, value.type, f"save parameter {sparam.name!r} saved value")
                self.require_saved_placement(sparam, value, scope, save)
                save_inputs.append((sparam, ("node", value), scope))
            save_fields = (
                fields_of(save.return_type)
                if len(post) != 1
                or (
                    not isinstance(post[0].type, types.TupleType)
                    and isinstance(save.return_type, types.TupleType)
                )
                else (save.return_type,)
            )
            if len(save_fields) != len(post):
                raise ValueError(
                    f"differentiate: {self.module.name}.save returns {len(save_fields)} values; "
                    f"expected {len(post)}, one per saved VJP parameter"
                )
            projections = self.raw_projections(save, self.module)
            recompute_save = any(id(key[1]) in self.differ.recompute for _, key, _ in save_inputs)
            computed_slots: list[tuple[int, types.Type, str]] = []
            for index, (param, field_type) in enumerate(zip(post, save_fields, strict=True)):
                self.require_type(param, field_type, f"VJP parameter {param.name!r} saved value")
                path = () if len(post) == 1 else (index,)
                forwarded = projections.get(path)
                if forwarded is not None and ir_utils.types_compatible(param.type, forwarded.type):
                    _, key, scope = next(item for item in save_inputs if item[0] is forwarded)
                    self.require_saved_placement(param, key[1], scope, vjp)
                    requests.append((param, key, scope))
                else:
                    self.require_save_output_placement(param, field_type, save, vjp)
                    computed_slots.append((index, field_type, param.name))
                    kind = "save_bwd" if recompute_save else "save"
                    requests.append((param, (kind, index, field_type, param.name), self.top))
            if computed_slots and not recompute_save:
                self.save_forward_inputs = tuple(
                    self.lift_to_top(key, scope) for _, key, scope in save_inputs
                )
                self.save_computed = tuple(computed_slots)
        trainable = tuple(
            index for index, param in enumerate(function.params) if not param.is_const and is_float(param.type)
        )
        fields = fields_of(vjp.return_type) if len(trainable) != 1 else (vjp.return_type,)
        if len(fields) != len(trainable):
            raise ValueError(
                f"differentiate: {self.module.name}.vjp returns {len(fields)} gradients; "
                f"expected {len(trainable)}, one per trainable forward parameter"
            )
        for index, result_type in enumerate(fields):
            param = function.params[trainable[index]]
            self.require_gradient(result_type, param.type, f"VJP result gradient {param.name!r}")
        materialized = []
        for _, key, scope in requests:
            if key[0] == "save_bwd":
                materialized.append(None)
            elif key[0] == "save":
                materialized.append(self.materialize(key, scope))
            elif id(key[1]) in self.differ.recompute:
                self.plan_custom_saved(key, scope)
                materialized.append(None)
            else:
                materialized.append(
                    self.capture(key, scope) if isinstance(key[1], expr.Var) else self.materialize(key, scope)
                )
        if save is not None and recompute_save and any(key[0] == "save_bwd" for _, key, _ in requests):
            bwd_inputs = []
            for _, key, scope in save_inputs:
                if id(key[1]) in self.differ.recompute:
                    self.plan_custom_saved(key, scope)
                    bwd_inputs.append((key, scope, None))
                else:
                    held = self.capture(key, scope) if isinstance(key[1], expr.Var) else self.materialize(key, scope)
                    bwd_inputs.append((key, scope, held))
            self.save_bwd_inputs = tuple(bwd_inputs)
        plan = SavedPlan(
            requests=tuple((param, key) for param, key, _ in requests),
            values=tuple(self.record(index, key) for index, key in enumerate(self.saved_keys)),
            saved_params=self.derived_saved_params(),
        )
        recompute_requests = [
            (key, scope)
            for _, key, scope in requests
            if key[0] == "node" and id(key[1]) in self.differ.recompute and scope is not self.top
        ] + [
            (key, scope)
            for key, scope, _ in self.save_bwd_inputs
            if id(key[1]) in self.differ.recompute and scope is not self.top
        ]
        for key, scope in recompute_requests:
            _, keys, previous = self.custom_regions.setdefault(id(scope), (scope, [], None))
            if previous is None and not any(same_saved_key(held, key) for held in keys):
                keys.append(key)
        saved_type = types.TupleType(tuple(self.key_type(key) for key in self.saved_keys))
        self.saved.restamp(saved_type, saved_type)
        params = tuple(
            expr.Var(name=self.fresh(param.name), type=type_) for param, type_ in zip(leading, wanted)
        )
        self.custom_params = params
        for param in params:
            self.top.ctx.remember(param, param.type)
        pending = tuple(self.saved_keys)
        for scope in self.forward_scopes.values():
            if scope is self.top or ("saved",) in scope.slots:
                continue
            for idx, key in enumerate(scope.extras):
                dependency = self.key_node(key)
                if id(dependency) not in self.differ.recompute and self.in_saved_plan(scope, idx):
                    self.materialize(key, scope)
        for scope, keys, _ in self.custom_regions.values():
            if any(id(key[1]) in self.differ.recompute for key in keys):
                self.export_custom_recompute(scope, keys)
        self.saved.restamp(saved_type, saved_type)
        call = self.custom_call(params, requests, materialized, vjp)
        if tuple(self.saved_keys) != pending:
            raise ValueError("differentiate: backward emission requested a value absent from the saved plan")
        for scope in self.forward_scopes.values():
            for param, arg in scope.region_params:
                if arg is self.saved:
                    param.restamp(saved_type, saved_type)
                    scope.ctx.remember(param, saved_type)
        self.top.ctx.remember(call, vjp.return_type)
        returned_type = vjp.return_type if len(fields) == 1 else types.TupleType(fields)
        if ir_utils.canonical(call.type) != ir_utils.canonical(returned_type):
            if isinstance(returned_type, types.TensorType):
                call = self.top.ctx.call(
                    "bitcast", call, layout=types.normalize_layout(returned_type), storage=returned_type.storage
                )
            else:
                self.top.ctx.remember(call, returned_type)
        outputs = [call] if len(fields) == 1 else [
            self.top.ctx.call("tuple_get_item", call, self.top.ctx.constant(index))
            for index in range(len(fields))
        ]
        if self.entry:
            selected = [outputs[trainable.index(index)] for index in self.wrt]
            outputs = [
                self.finish(
                    self.split(output, self.top.ctx)
                    if isinstance(function.params[index].type, types.TupleType)
                    else output,
                    function.params[index].type,
                    self.top.ctx,
                    reduce=True,
                )
                for output, index in zip(selected, self.wrt, strict=True)
            ]
        returned = call if not outputs else outputs[0] if len(outputs) == 1 else tensor.pack(tuple(outputs))
        body = self.custom_rebuilt(returned, self.top)
        backward = core.Function.from_parts(
            name="backward",
            params=(*params, self.saved),
            body=body,
            return_type=self.top.ctx.type_of(outputs[0]) if len(outputs) == 1 else types.TupleType(
                tuple(self.top.ctx.type_of(output) for output in outputs)
            ),
        )
        forward = self.forward()
        return Derived(
            forward=forward,
            backward=backward,
            wrt=self.wrt,
            results=len(fields_of(function.return_type)),
            cotangents=cotangents,
            saved=self.saved.type,
            gradients=backward.return_type,
            saved_values=plan.values,
            saved_params=plan.saved_params,
        )

    def require_saved_placement(self, param: expr.Var, value: expr.Expr, scope: Scope, vjp) -> None:
        source = self.producer_mesh(value, scope)
        for mesh in self.vjp_saved_uses(vjp, self.module, param):
            if source is None or mesh is None:
                continue
            common = set(ir_utils.topology_names(source)) & set(ir_utils.topology_names(mesh))
            if common and ir_utils.same_mesh(mesh, source):
                continue
            if not self.mesh_transport_known(source, mesh, value):
                raise ValueError(
                    f"differentiate: VJP parameter {param.name!r} cannot transport its saved value "
                    "between disjoint or sibling meshes; author an explicit Reshard"
                )

    def require_save_output_placement(
        self, param: expr.Var, field_type: types.Type, save: core.Function, vjp: core.Function
    ) -> None:
        save_meshes = []
        current = save.body
        while isinstance(current, core.MeshRegion):
            save_meshes.append(current.mesh)
            current = current.body
        source = ir_utils.from_meshes(*save_meshes) if save_meshes else None
        probe = expr.Var(name=param.name, type=field_type)
        for mesh in self.vjp_saved_uses(vjp, self.module, param):
            if source is None or mesh is None:
                continue
            common = set(ir_utils.topology_names(source)) & set(ir_utils.topology_names(mesh))
            if common and ir_utils.same_mesh(mesh, source):
                continue
            if not self.mesh_transport_known(source, mesh, probe):
                raise ValueError(
                    f"differentiate: VJP parameter {param.name!r} cannot transport its saved value "
                    "between disjoint or sibling meshes; author an explicit Reshard"
                )

    def lift_to_top(self, key: tuple, scope: Scope) -> tuple:
        """Export *key* through enclosing forward MeshRegions up to ``self.top``."""
        current = scope
        held = key
        while current is not self.top:
            if held[0] == "node" and any(held[1] is param for param in current.region.params):
                position = next(i for i, param in enumerate(current.region.params) if param is held[1])
                held = ("node", current.region.args[position])
                current = current.parent
                continue
            existing = next(
                (i for i, item in enumerate(current.extras) if same_saved_key(item, held)),
                None,
            )
            if existing is None:
                existing = len(current.extras)
                current.extras.append(held)
            held = ("extra", current, existing)
            current = current.parent
        return held

    def in_saved_plan(self, scope: Scope, index: int) -> bool:
        """Whether extra slot *index* of *scope* reaches ``self.saved_keys``."""
        current = scope
        probe = ("extra", current, index)
        while current.parent is not self.top:
            parent = current.parent
            found = next(
                (i for i, item in enumerate(parent.extras) if same_saved_key(item, probe)),
                None,
            )
            if found is None:
                return False
            probe = ("extra", parent, found)
            current = parent
        return any(same_saved_key(held, probe) for held in self.saved_keys)

    def mesh_transport_known(self, source, destination, value: expr.Expr) -> bool:
        """Whether a saved type's layout and storage admit the actual consuming scope."""
        if not set(ir_utils.topology_names(source)) & set(ir_utils.topology_names(destination)):
            return False
        for leaf in ir_utils.leaves_of(value.type):
            layout = types.shard_layout_of(leaf.layout)
            physical = None if layout is None else types.shard_layout_of(ir_utils.physical_layout(layout))
            if physical is not None and any(not isinstance(attr, types.Broadcast) for attr in physical.attrs):
                return False
            producer = source if physical is None else physical.mesh
            names = ir_utils.topology_names(producer)
            try:
                if not names or not all(
                    ir_utils.topology_mesh(destination, name) is not None
                    and ir_utils.within_mesh_scope(
                        ir_utils.topology_mesh(destination, name),
                        ir_utils.topology_mesh(producer, name),
                    )
                    for name in names
                ):
                    return False
            except (TypeError, ValueError):
                return False
            if not ir_utils.storage_reaches(leaf.storage, source, destination):
                return False
        return True

    def producer_mesh(self, value: expr.Expr, scope: Scope):
        chain = [value.mesh] if isinstance(value, core.MeshRegion) else []
        current = scope
        while current is not self.top:
            if isinstance(current.region, core.MeshRegion):
                chain.append(current.region.mesh)
            current = current.parent
        return ir_utils.from_meshes(*reversed(chain)) if chain else None

    def vjp_saved_uses(self, function, module, param, outer=(), seen=None):
        yield from self.vjp_operations(function, module, param, outer, seen)

    def raw_projections(self, function, module, seen=None) -> dict[tuple[int, ...], expr.Var]:
        """The formal each result field forwards, including nested tuple fields."""
        aliases = self.raw_bindings(function, module, seen)
        body = function.body
        if body is None:
            return {}
        while isinstance(body, core.MeshRegion):
            body = body.body
        result = {}
        for key, origin in aliases.items():
            formal = next((param for param in function.params if param is origin), None)
            if formal is None:
                continue
            if key == id(body):
                result[()] = formal
            elif isinstance(key, tuple) and key[0] == id(body):
                result[key[1:]] = formal
        return result

    def raw_aliases(self, function, module, seen=None) -> dict[int, expr.Var]:
        """Map a raw result to the formal it forwards unchanged or projects."""
        result = self.raw_projections(function, module, seen).get(())
        return {} if result is None else {id(function): result}

    def raw_bindings(self, function, module, seen=None) -> dict[int, expr.Var]:
        """Propagate identity through raw calls, region captures/results, and tuple items."""
        seen = set() if seen is None else seen
        if id(function) in seen:
            return {}
        seen = {*seen, id(function)}
        aliases = {id(formal): formal for formal in function.params}

        def fields(value, path=()):
            while isinstance(value, core.MeshRegion):
                value = value.body
            if isinstance(value, expr.Tuple):
                for index, element in enumerate(value.elements):
                    yield from fields(element, (*path, index))
            elif isinstance(value, expr.Call) and isinstance(value.target, core.FunctionRef):
                owner, callee = core.resolve(module, value.target)
                supplied = [
                    formal for formal in callee.params if not (value.target.path and formal.is_const)
                ]
                for suffix, formal in self.raw_projections(callee, owner, seen).items():
                    if formal in supplied:
                        actual = value.target.arguments(value.args)[supplied.index(formal)]
                        for nested, leaf, identity in fields(actual):
                            yield (*path, *suffix, *nested), leaf, identity
            else:
                yield path, value, aliases.get(id(value))

        while True:
            discovered = len(aliases)
            for node in core.collect_exprs(function.body):
                if isinstance(node, core.MeshRegion):
                    for formal, arg in node.captures():
                        if id(arg) in aliases:
                            aliases[id(formal)] = aliases[id(arg)]
                        for key, origin in list(aliases.items()):
                            if isinstance(key, tuple) and key[0] == id(arg):
                                aliases[(id(formal), *key[1:])] = origin
                if isinstance(node, (core.MeshRegion, expr.Tuple)) or tensor.is_get_item(node) or (
                    isinstance(node, expr.Call) and isinstance(node.target, core.FunctionRef)
                ):
                    sliced = tensor.is_get_item(node)
                    source, prefix = (node.args[0], (node.args[1].value,)) if sliced else (node, ())
                    for suffix, _, formal in fields(source, prefix):
                        if formal is not None:
                            path = suffix[1:] if sliced else suffix
                            key = id(node) if not path else (id(node), *path)
                            aliases[key] = formal
                    if tensor.is_get_item(node):
                        source, index = node.args
                        candidates = [id(source)]
                        if isinstance(source, core.MeshRegion):
                            candidates.append(id(source.body))
                        for root_id in candidates:
                            for key, origin in list(aliases.items()):
                                if (
                                    isinstance(key, tuple)
                                    and len(key) >= 2
                                    and key[0] == root_id
                                    and key[1] == index.value
                                ):
                                    rest = key[2:]
                                    target_key = id(node) if not rest else (id(node), *rest)
                                    aliases.setdefault(target_key, origin)
            if len(aliases) == discovered:
                break
        return aliases

    def vjp_meshes(self, function, module, outer=(), seen=None):
        if isinstance(function, expr.Call) and isinstance(function.target, core.FunctionRef):
            owner, callee = core.resolve(module, function.target)
            function, module = callee, owner
        yield from self.vjp_operations(function, module, None, outer, seen)

    def vjp_operations(self, function, module, param, outer=(), seen=None):
        """The meshes of Ops, or of those reading *param* through region/call aliases."""
        seen = set() if seen is None else seen
        if (id(function), id(param), outer) in seen:
            return
        seen.add((id(function), id(param), outer))
        if function.body is None:
            if param is None or any(held is param for held in function.params):
                yield ir_utils.from_meshes(*outer) if outer else None
            return

        def walk(node, meshes, aliases):
            if isinstance(node, core.MeshRegion):
                for arg in node.args:
                    yield from walk(arg, meshes, aliases)
                inner = {
                    id(formal): aliases[id(arg)]
                    for formal, arg in node.captures() if id(arg) in aliases
                }
                yield from walk(node.body, (*meshes, node.mesh), {**aliases, **inner})
                return
            if isinstance(node, expr.Call) and isinstance(node.target, core.FunctionRef):
                for arg in node.args:
                    yield from walk(arg, meshes, aliases)
                owner, callee = core.resolve(module, node.target)
                params = (param for param in callee.params if not (node.target.path and param.is_const))
                for formal, arg in zip(params, node.target.arguments(node.args), strict=True):
                    if id(arg) in aliases:
                        yield from self.vjp_operations(
                            callee, owner, aliases[id(arg)] if param is None else formal,
                            meshes, seen,
                        )
                if param is None:
                    yield from self.vjp_operations(callee, owner, None, meshes, seen)
                return
            children = core.expr_children(node)
            for child in children:
                yield from walk(child, meshes, aliases)
            if isinstance(node, expr.Call) and (
                param is None or any(id(arg) in aliases for arg in node.args)
            ):
                yield ir_utils.from_meshes(*meshes) if meshes else None

        aliases = self.raw_bindings(function, module)
        if param is not None:
            root = aliases.get(id(param), param)
            aliases = {key: value for key, value in aliases.items() if value is root}
        yield from walk(function.body, outer, aliases)

    def plan_custom_saved(self, key: tuple, scope: Scope) -> None:
        """Retain the unselected dependency closure of a recomputed request."""
        value = key[1]
        if id(value) in self.differ.recompute:
            if isinstance(value, expr.Call) and not isinstance(value.target, dim.MeshCoord):
                for operand in value.args:
                    self.plan_custom_saved(("node", operand), scope)
            return
        if isinstance(value, (expr.Constant, core.ShapeOf)) or (
            isinstance(value, expr.Call) and isinstance(value.target, dim.MeshCoord)
        ):
            return
        self.materialize(key, scope)

    def saved_key(self, key: tuple, scope: Scope) -> tuple:
        while scope is not self.top:
            index = next(index for index, held in enumerate(scope.extras) if same_saved_key(held, key))
            key = ("extra", scope, index)
            scope = scope.parent
        return next(held for held in self.saved_keys if same_saved_key(held, key))

    def saved_slot(self, key: tuple) -> int:
        return next(index for index, held in enumerate(self.saved_keys) if same_saved_key(held, key))

    def custom_save_bwd_value(self, index: int, field_type: types.Type, name: str) -> expr.Expr:
        """Evaluate ``save`` in backward when one of its inputs was recomputed."""
        save = self.custom_save
        if self.save_bwd_call is None:
            save_args = []
            for key, scope, held in self.save_bwd_inputs:
                if id(key[1]) in self.differ.recompute:
                    item = self.custom_recompute(key, scope) if scope is not self.top else self.custom_read_saved(key[1], scope)
                elif isinstance(key[1], expr.Tuple):
                    item = self.custom_read_saved(key[1], scope)
                else:
                    slot_key = self.saved_key(key, scope)
                    item = tensor.get_item(
                        self.saved, self.saved_slot(slot_key), self.key_type(slot_key), self.read_name(slot_key)
                    )
                save_args.append(item)
            call = expr.Call(core.FunctionRef((), "save"), tuple(save_args), type=save.return_type)
            self.save_bwd_call = self.top.ctx.remember(call, save.return_type)
        expected = sum(item is not None for item in self.cotangents())
        total = len(self.custom_vjp.params) - expected
        if total == 1:
            return self.save_bwd_call
        projected = tensor.get_item(self.save_bwd_call, index, field_type, self.fresh(name))
        return self.top.ctx.remember(projected, field_type)

    def custom_call(self, params, requests, materialized, vjp) -> expr.Expr:
        """Call the authored VJP with saved arguments in declaration order."""
        args = [*params]
        for (_, key, scope), value in zip(requests, materialized, strict=True):
            if key[0] == "save_bwd":
                value = self.custom_save_bwd_value(key[1], key[2], key[3])
            elif key[0] == "save":
                slot = self.saved_slot(key)
                value = tensor.get_item(self.saved, slot, self.key_type(key), self.read_name(key))
            elif id(key[1]) in self.differ.recompute:
                if scope is not self.top:
                    value = self.custom_recompute(key, scope)
                else:
                    value = self.custom_read_saved(key[1], scope)
            elif isinstance(key[1], expr.Tuple):
                value = self.custom_read_saved(key[1], scope)
            else:
                key = self.saved_key(key, scope)
                value = tensor.get_item(
                    self.saved, self.saved_slot(key), self.key_type(key), self.read_name(key)
                )
            args.append(value)
        call = expr.Call(core.FunctionRef((), "vjp"), tuple(args), type=vjp.return_type)
        self.top.ctx.remember(call, vjp.return_type)
        return call

    def custom_read_saved(self, value: expr.Expr, scope: Scope) -> expr.Expr:
        if isinstance(value, (expr.Constant, core.ShapeOf)) or (
            isinstance(value, expr.Call) and isinstance(value.target, dim.MeshCoord)
        ):
            return replace(value)
        if isinstance(value, expr.Tuple):
            return replace(value, elements=tuple(self.custom_read_saved(item, scope) for item in value.elements))
        if isinstance(value, expr.Var) and isinstance(scope.region, core.MeshRegion) and value in scope.region.params:
            position = scope.region.params.index(value)
            return self.custom_read_saved(scope.region.args[position], scope.parent)
        if id(value) in self.differ.recompute and isinstance(value, expr.Call) and not isinstance(value.target, dim.MeshCoord):
            return self.custom_rebuilt_value(value, scope)
        key = self.saved_key(("node", value), scope)
        return tensor.get_item(self.saved, self.saved_slot(key), self.key_type(key), self.read_name(key))

    def custom_rebuilt_value(self, value: expr.Expr, scope: Scope) -> expr.Expr:
        held = scope.slots.get(("node", id(value)))
        if held is not None:
            return held
        result = replace(value, args=tuple(self.custom_read_saved(arg, scope) for arg in value.args))
        scope.remember_slot(("node", id(value)), result)
        return result

    def custom_rebuilt(self, value: expr.Expr, scope: Scope) -> expr.Expr:
        """Copy only the generated wrapper, preserving shared authored calls."""
        return self.copy_custom(value, scope, {})

    def copy_custom(self, value: expr.Expr, scope: Scope, memo: dict[int, expr.Expr]) -> expr.Expr:
        if id(value) in memo:
            return memo[id(value)]
        if isinstance(value, core.MeshRegion):
            if id(value) in self.custom_nodes:
                return value
            backward = self.regions.get(id(value))
            if backward is None:
                body = self.copy_custom(value.body, scope, memo)
                result = replace(value, body=body, type=body.type)
                memo[id(value)] = result
                scope.ctx.remember(result, result.type)
                return result
            body = self.copy_custom(backward.node.body, backward.scope, memo)
            captures = sorted(backward.scope.region_params, key=capture_name)
            result = replace(
                backward.node, body=body, type=body.type,
                params=tuple(param for param, _ in captures),
                args=tuple(self.copy_custom(arg, scope, memo) for _, arg in captures),
            )
            memo[id(value)] = result
            scope.ctx.remember(result, result.type)
            return result
        if isinstance(value, expr.Call):
            result = replace(value, args=tuple(self.copy_custom(arg, scope, memo) for arg in value.args))
            memo[id(value)] = result
            scope.ctx.remember(result, result.type)
            return result
        if isinstance(value, expr.Tuple):
            result = replace(value, elements=tuple(self.copy_custom(item, scope, memo) for item in value.elements))
            memo[id(value)] = result
            scope.ctx.remember(result, result.type)
            return result
        return value

    def export_custom_recompute(self, scope: Scope, keys: list[tuple]) -> None:
        """Evaluate one scope's selected values in a raw function called with ``saved``."""
        self.custom_recompute(keys[0], scope)
        if len(keys) > 1:
            for key in keys[1:]:
                self.custom_recompute(key, scope)
        body = self.custom_regions[id(scope)][2]
        name = self.fresh("recompute_saved")
        saved = expr.Var(name=self.fresh("saved"), type=self.saved.type)
        body = core.BindingSubstitutionCloner().visit(body, {id(self.saved): saved})
        helper = core.Function.from_parts(name=name, params=(saved,), body=body, return_type=body.type)
        self.differ.retain_raw_helper(self.module, helper)
        call = self.top.ctx.remember(
            expr.Call(core.FunctionRef((), name), (self.saved,), type=body.type), body.type
        )
        self.custom_regions[id(scope)] = (scope, keys, call)

    def custom_recompute(self, key, scope):
        """Rebuild all selected requests of a scope in one exported region."""
        if scope is self.top:
            return self.custom_read_saved(key[1], scope)
        held = self.custom_regions.get(id(scope))
        if held is None:
            held = (scope, [], None)
            self.custom_regions[id(scope)] = held
        _, keys, previous = held
        if previous is None and not any(same_saved_key(held, key) for held in keys):
            keys.append(key)
        position = next(index for index, held in enumerate(keys) if same_saved_key(held, key))
        if previous is not None:
            if len(keys) == 1:
                return previous
            result = tensor.get_item(previous, position, self.key_type(key))
            self.top.ctx.remember(result, result.type)
            return result

        memo = {}

        def emit(value):
            if id(value) in memo:
                return memo[id(value)]
            if id(value) in self.differ.recompute and isinstance(value, expr.Call):
                result = replace(value, args=tuple(emit(arg) for arg in value.args))
            elif isinstance(value, expr.Call) and isinstance(value.target, dim.MeshCoord):
                result = replace(value)
            else:
                result = self.materialize(("node", value), scope)
            memo[id(value)] = result
            return result

        rebuilt = tuple(emit(each[1]) for each in keys)
        body = rebuilt[0] if len(rebuilt) == 1 else tensor.pack(rebuilt)
        current = scope
        while current is not self.top:
            if isinstance(current.region, core.LoopRegion):
                raise ValueError("differentiate: a custom entry cannot recompute inside its own loop")
            captures = sorted(current.region_params, key=capture_name)
            rebuilt_region = replace(
                current.region,
                params=tuple(param for param, _ in captures),
                args=tuple(arg for _, arg in captures),
                body=body,
                type=body.type,
            )
            self.custom_nodes.add(id(rebuilt_region))
            body = rebuilt_region
            current = current.parent
        self.custom_nodes.add(id(body))
        self.top.ctx.remember(body, body.type)
        self.custom_regions[id(scope)] = (scope, keys, body)
        return body if len(keys) == 1 else self.top.ctx.call(
            "tuple_get_item", body, self.top.ctx.constant(position)
        )

    def derived_saved_params(self) -> tuple[int | None, ...]:
        return tuple(
            next((index for index, param in enumerate(self.function.params) if key[1] is param), None)
            if key[0] == "node" else None
            for key in self.saved_keys
        )

    def resolve_saved(self, param: expr.Var) -> tuple[expr.Expr, Scope]:
        values = core.collect_exprs(self.function.body)
        looped = core.innermost_loops(values)
        candidates = tuple(
            value for value in (*self.function.params, *values)
            if isinstance(value, expr.Var) and value.name == param.name
        )
        matches = []
        for value in candidates:
            if id(value) in looped:
                raise ValueError(f"differentiate: VJP parameter {param.name!r} names a value inside its own loop")
            scope = self.discover(value)
            resolved = value
            while scope.region is not None:
                region = scope.region
                positions = [index for index, held in enumerate(region.params) if held is resolved]
                if len(positions) != 1:
                    matches.append((resolved, scope))
                    break
                position = positions[0]
                if isinstance(region, core.LoopRegion) and position < len(region.yield_values):
                    parent = scope.parent
                    result = region if position == 0 and len(region.yield_values) == 1 else tensor.get_item(
                        region, position, region.params[position].type
                    )
                    matches.append((result, parent))
                    break
                resolved = region.args[position]
                scope = self.discover(resolved)
            else:
                matches.append((resolved, scope))
        matches += [(value, self.discover(value)) for value in values if expr.binding_name(value) == param.name]
        matches = list({id(value): (value, scope) for value, scope in matches}.values())
        if not matches:
            raise ValueError(f"differentiate: VJP parameter {param.name!r} names no forward value")
        if len(matches) > 1:
            raise ValueError(f"differentiate: VJP parameter {param.name!r} names an ambiguous forward value")
        value, scope = matches[0]
        if id(value) in looped:
            raise ValueError(f"differentiate: VJP parameter {param.name!r} names a value inside its own loop")
        return value, scope

    def discover(self, value: expr.Expr) -> Scope:
        if isinstance(value, expr.Var) and any(value is param for param in self.function.params):
            return self.top
        owners = self.forward_owners
        if owners is None:
            owners = forward_scopes(self.function)
            self.forward_owners = owners
            top = next(scope for scope in owners.values() if scope.node is None)
            self.forward_scopes = {id(top): self.top}
            for forward in owners.values():
                region = forward.node
                if region is None:
                    continue
                if isinstance(region, core.LoopRegion):
                    index = expr.Var(name=self.fresh("s"), type=region.induction_var.type)
                    active = set()
                    invariant = (region.induction_var, *region.params[len(region.yield_values):])
                else:
                    index = None
                    active = set()
                    invariant = ()
                parent = self.forward_scopes[id(forward.parent)]
                ctx = parent.ctx.enter_region(region)
                params = (region.induction_var, *region.params) if isinstance(region, core.LoopRegion) else region.params
                scope = new_scope(forward.roots, params, ctx, active, parent, region, index, map(id, invariant))
                self.forward_scopes[id(forward)] = scope
                if not isinstance(region, core.LoopRegion):
                    self.regions[id(region)] = RegionBackward(scope, region)
        forward = next(scope for scope in owners.values() if id(value) in scope.values)
        return self.forward_scopes[id(forward)]

    def require_type(self, param: expr.Var, expected: types.Type, label: str) -> None:
        owners = self.differ.target.storage_owners
        declared = ir_utils.owner_annotation(param.type, owners)
        expected = ir_utils.owner_annotation(expected, owners)
        if ir_utils.canonical(declared) != ir_utils.canonical(expected):
            raise ValueError(
                f"differentiate: {label} has type {declared!r}; expected {expected!r}"
            )

    def require_gradient(self, actual: types.Type, original: types.Type, label: str) -> None:
        expected = ir_utils.owner_annotation(gradient_type(original), self.differ.target.storage_owners)
        if ir_utils.canonical(actual) == ir_utils.canonical(expected):
            return
        if self.partial_sum(actual, expected, original):
            return
        raise ValueError(f"differentiate: {label} has type {actual!r}; expected {expected!r}")

    def partial_sum(self, actual: types.Type, expected: types.Type, original: types.Type) -> bool:
        if isinstance(expected, types.TupleType):
            return (
                isinstance(actual, types.TupleType)
                and isinstance(original, types.TupleType)
                and len(actual.fields) == len(expected.fields) == len(original.fields)
                and all(
                    self.partial_sum(got, want, before)
                    for got, want, before in zip(actual.fields, expected.fields, original.fields, strict=True)
                )
            )
        if not all(isinstance(item, types.TensorType) for item in (actual, expected, original)):
            return False
        owners = self.differ.target.storage_owners
        actual = ir_utils.owner_annotation(actual, owners)
        original = ir_utils.owner_annotation(original, owners)
        if ir_utils.canonical(actual) == ir_utils.canonical(expected):
            return True
        if actual.shape != expected.shape or actual.dtype != expected.dtype or actual.storage != expected.storage:
            return False
        held = types.shard_layout_of(actual.layout)
        if held is None or ir_utils.address_layout(actual.layout) != ir_utils.address_layout(expected.layout):
            return False
        declared = tuple(
            layout
            for type_ in (original, expected)
            if (layout := types.shard_layout_of(type_.layout)) is not None
        )
        forward = {
            layout.mesh
            for value in core.function_values(self.function)
            for leaf in ir_utils.leaves_of(value.type)
            if (layout := types.shard_layout_of(leaf.layout)) is not None
        }
        forward.update(value.mesh for value in core.function_values(self.function) if isinstance(value, core.MeshRegion))
        forward.update(
            mesh for mesh in self.vjp_meshes(self.function, self.module) if mesh is not None
        )
        if any(layout.mesh != held.mesh for layout in declared) or not any(
            ir_utils.same_mesh(mesh, held.mesh) for mesh in forward
        ):
            return False
        expected_states = ir_utils.attrs_by_axis(expected, held.mesh)
        original_states = ir_utils.attrs_by_axis(original, held.mesh)
        actual_states = ir_utils.attrs_by_axis(actual, held.mesh)
        return all(
            attr == expected_states[key] or (
                original_states[key] == expected_states[key] == types.Broadcast() and attr == types.Partial("sum")
            )
            for key, attr in actual_states.items()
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
            return tuple(self.laid_out(part, item, ctx) for part, item in zip(gradient, type_.fields))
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
        if isinstance(node.target, core.FunctionRef):
            self.reverse_call(scope, node, gradient)
        else:
            self.reverse_op(scope, node, gradient)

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
        if op is not sharding.Reshard:
            gradient = self.laid_out(gradient, call.type, scope.ctx, reduce=False)
        try:
            gradients = rule(call, gradient, scope.ctx)
        except (ValueError, expr.VerifyError) as error:
            reduced = gradient if op is sharding.Reshard else self.laid_out(gradient, call.type, scope.ctx)
            if reduced is gradient:
                raise ValueError(f"differentiate: {error}{expr.diagnostic_suffix(call)}") from error
            try:
                gradients = rule(call, reduced, scope.ctx)
            except (ValueError, expr.VerifyError) as again:
                raise ValueError(f"differentiate: {again}{expr.diagnostic_suffix(call)}") from again
        for arg, part in zip(call.args, gradients):
            self.accumulate(scope, arg, part)

    def reverse_call(self, scope: Scope, call: expr.Call, gradient) -> None:
        ref = call.target
        derived = self.callees.get(id(call))
        if derived is None:
            if not any(leaf is not None for _, leaf in leaves(gradient)):
                return
            owner, _ = core.resolve(self.module, ref)
            raise ValueError(
                f"differentiate: module {owner.name!r} defines no 'vjp'{expr.diagnostic_suffix(call)}"
            )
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
        slot = (key[0], key[1], *key[2:]) if key[0] == "save" else (key[0], id(key[1]), *key[2:])
        held = scope.slots.get(slot)
        if held is not None:
            return held
        value = key[1]
        if key[0] == "save":
            result = tensor.get_item(self.saved, len(self.saved_keys), self.key_type(key), self.read_name(key))
            self.saved_keys.append(key)
            scope.remember_slot(slot, result)
            return result
        if key[0] == "node" and isinstance(value, (expr.Constant, core.ShapeOf)):
            result = replace(value)
        elif key[0] == "node" and value is self.saved:
            result = scope.slots.get(("saved",))
            if result is None:
                result = self.saved_in(scope)
                scope.remember_slot(("saved",), result)
            scope.remember_slot(slot, result)
            return result
        elif key[0] == "node" and isinstance(value, expr.Tuple):
            result = replace(value, elements=tuple(self.materialize(("node", item), scope) for item in value.elements))
        elif key[0] == "field" and (id(value) in self.differ.recompute or self.recomputed(value, scope)):
            result = self.materialize(("node", value), scope)
            for index in key[2]:
                result = scope.ctx.call("tuple_get_item", result, scope.ctx.constant(index))
        elif key[0] == "node" and (id(value) in self.differ.recompute or self.recomputed(value, scope)):
            result = replace(value, args=tuple(self.materialize(("node", arg), scope) for arg in value.args))
        elif key[0] == "callee" and len(key) == 2 and (
            isinstance(scope.region, core.LoopRegion) or any(index is not None for index in self.callees[id(value)].saved_params)
        ):
            result = self.callee_saved(value, scope)
        elif (
            isinstance(value, expr.Var)
            and any(value is param for param in (*self.function.params, *self.custom_params))
            and scope.parent is not None
        ):
            result = expr.Var(name=self.fresh(value.name), type=value.type)
            scope.ctx.remember(result, result.type)
            scope.region_params.append((result, value))
            scope.remember_slot(slot, result)
            return result
        elif scope.parent is None:
            result = tensor.get_item(self.saved, len(self.saved_keys), self.key_type(key), self.read_name(key))
            self.saved_keys.append(key)
        elif isinstance(scope.region, core.LoopRegion):
            result = self.materialize_in_loop(key, scope)
        else:
            if key[0] == "node" and any(value is param for param in scope.region.params):
                index = next(i for i, param in enumerate(scope.region.params) if param is value)
                outer = self.capture(("node", scope.region.args[index]), scope.parent)
            else:
                scope.extras.append(key)
                outer = self.capture(("extra", scope, len(scope.extras) - 1), scope.parent)
            if tensor.is_get_item(outer) and outer.args[0] is self.saved:
                index = outer.args[1].value
                result = tensor.get_item(self.saved_in(scope), index, self.key_type(key), self.read_name(key))
                scope.ctx.remember(result, result.type)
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
            scope.ctx.remember(held, held.type)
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
        if key[0] == "node" and any(value is param for param in loop.params[carried:]):
            position = next(i for i, param in enumerate(loop.params) if param is value)
            outer = self.capture(("node", loop.args[position]), scope.parent)
            result = expr.Var(name=self.fresh(value.name), type=self.key_type(key))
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
        if key[0] == "save":
            return self.custom_save.body
        return key[1]

    def key_type(self, key: tuple) -> types.Type:
        if key[0] == "node":
            return key[1].type
        if key[0] == "field":
            return field_type_at(key[1].type, key[2])
        if key[0] == "save":
            return key[2]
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
        return key[0] == "node" and any(key[1] is param for param in self.function.params)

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
        if key[0] == "save":
            span = expr.span_text(self.custom_save.body, column=False, short=True) or ""
            return key[3], f"call save  {span}".rstrip()
        if key[0] == "field":
            base, origin = self.key_name(("node", key[1]))
            suffix = "".join(f"[{index}]" for index in key[2])
            if base is not None:
                return f"{base}{suffix}", origin
            if isinstance(key[1], expr.Call) and not isinstance(key[1].target, core.FunctionRef):
                kind = getattr(key[1].target, "kind", None)
                op_name = kind.value if isinstance(kind, Enum) else expr.op_registry.schema_of(type(key[1].target)).name
                return f"{op_name}{suffix}", origin
            return None, origin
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
        return expr.binding_name(node), f"{name}  {expr.span_text(node, column=False, short=True) or ''}".rstrip()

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
        if id(node) in owner.placeholders:
            return owner.materialize(owner.placeholders[id(node)], scope)
        if id(node) in scope.nodes:
            return owner.materialize(("node", node), scope)
        projected = forward_projection(node, scope)
        if projected is not None:
            root, path = projected
            return owner.materialize(("field", root, path), scope)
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

    def __init__(self, mesh: types.Mesh, lifted=None) -> None:
        super().__init__()
        self.mesh = mesh
        self.lifted = {} if lifted is None else dict(lifted)

    def visit(self, node, ctx=None):
        if id(node) in self.lifted:
            value = self.lifted[id(node)]
            return value if ctx is None else self.visit(value, ctx)
        return super().visit(node, ctx)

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


def enclose(body: expr.Expr, mesh: types.Mesh, params: tuple[expr.Var, ...], lifted=None) -> core.MeshRegion:
    """*body* as the whole-function region of *mesh*, the backward regions of that mesh inlined.

    A function that opens a mesh runs no op outside it. The region binds one
    copy of each parameter, in order, to that parameter; it prints as a
    ``with`` on the class body's mesh.
    """
    inner = tuple(replace(param) for param in params)
    env = {id(old): new for old, new in zip(params, inner)}
    env.update({id(old): env[id(new)] for old, new in (lifted or {}).items() if id(new) in env})
    region_body = Inliner(mesh).visit(body, env)
    return core.MeshRegion(mesh=mesh, params=inner, args=params, body=region_body, type=region_body.type)


def fresh_name(base: str, taken: set[str]) -> str:
    """Return *base* or the first ``<base>_<k>`` absent from *taken*."""
    name = base
    suffix = 1
    while name in taken:
        name = f"{base}_{suffix}"
        suffix += 1
    return name


def outer_mesh_chain(body: expr.Expr | None) -> tuple[types.Mesh, ...]:
    """Collect the outer ``MeshRegion`` stack enclosing *body*."""
    meshes: list[types.Mesh] = []
    cursor = body
    while isinstance(cursor, core.MeshRegion):
        meshes.append(cursor.mesh)
        cursor = cursor.body
    return tuple(meshes)


def materialize_boundary_type(
    type_: types.Type, owners: tilefoundry_target.StorageOwners
) -> types.Type:
    """Ensure tensor leaves crossing a pass boundary on a hardware target have material storage."""
    if not owners.order:
        return type_
    if isinstance(type_, types.TupleType):
        return types.TupleType(tuple(materialize_boundary_type(f, owners) for f in type_.fields))
    if isinstance(type_, types.TensorType) and type_.storage is expr.StorageKind.UMAT:
        gmem = expr.StorageKind.GMEM
        shard = types.shard_layout_of(type_.layout)
        layout = (
            types.ShardLayout.from_logical(
                type_.shape, shard.mesh, shard.attrs, storage=gmem, owners=owners
            )
            if shard is not None
            else type_.layout
        )
        return replace(type_, layout=layout, storage=gmem)
    return type_


def materialize_boundary_expr(
    value: expr.Expr, target_type: types.Type, owners: tilefoundry_target.StorageOwners
) -> expr.Expr:
    """Insert materializing ``tf.reshard`` calls for ``UMAT`` leaves crossing a boundary."""
    if not owners.order:
        return value
    if isinstance(target_type, types.TupleType):
        elems = (
            value.elements
            if isinstance(value, expr.Tuple)
            else tensor.unpack(value, target_type.fields)
        )
        return tensor.pack(
            tuple(
                materialize_boundary_expr(elem, field_t, owners)
                for elem, field_t in zip(elems, target_type.fields, strict=True)
            )
        )
    if (
        isinstance(target_type, types.TensorType)
        and isinstance(value.type, types.TensorType)
        and value.type.storage is expr.StorageKind.UMAT
        and target_type.storage is not expr.StorageKind.UMAT
    ):
        norm_layout = types.normalize_layout(target_type)
        return expr.Call(
            sharding.Reshard(layout=norm_layout, storage=target_type.storage),
            (value,),
            type=target_type,
        )
    return value


def wrap_mesh_chain(
    body: expr.Expr,
    meshes: tuple[types.Mesh, ...],
    outer_params: tuple[expr.Var, ...],
    *,
    inner_vars: tuple[expr.Var, ...] | None = None,
) -> expr.Expr:
    """Wrap *body* inside nested ``MeshRegion`` scopes matching *meshes*."""
    if not meshes:
        return body
    if inner_vars is None:
        cur = body
        for idx in range(len(meshes) - 1, -1, -1):
            cur = enclose(cur, meshes[idx], outer_params)
        return cur
    params_per_level = [
        [
            expr.Var(name=f"{param.name}_m{idx}", type=param.type, annotation=param.annotation)
            for param in outer_params
        ]
        if idx < len(meshes) - 1
        else list(inner_vars)
        for idx in range(len(meshes))
    ]
    cur = body
    for level_idx in range(len(meshes) - 1, -1, -1):
        outer_args = outer_params if level_idx == 0 else tuple(params_per_level[level_idx - 1])
        pairs = list(zip(params_per_level[level_idx], outer_args, strict=True))
        ordered = sorted(pairs, key=capture_name)
        cur = core.MeshRegion(
            mesh=meshes[level_idx],
            params=tuple(inner for inner, _ in ordered),
            args=tuple(arg for _, arg in ordered),
            body=cur,
            type=cur.type,
        )
    return cur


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
        self.save_outputs: dict[int, expr.Expr] | None = None

    def visit_Call(self, node: expr.Call, ctx) -> expr.Expr:
        copied = super().visit_Call(node, ctx)
        if (
            not isinstance(node.target, core.FunctionRef)
            or self.owner.custom_vjp is not None
            or id(node) not in self.owner.callees
        ):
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

    def save_value(self, slot_index: int, env) -> expr.Expr:
        """Materialize the forward ``save`` call once and project *slot_index*."""
        if self.save_outputs is None:
            save = self.owner.custom_save
            raw_args = [
                self.owner.bound(
                    self.saved_value(top_key, env),
                    self.owner.key_name(top_key)[0] or sparam.name,
                )
                for sparam, top_key in zip(save.params, self.owner.save_forward_inputs, strict=True)
            ]
            expected = sum(item is not None for item in self.owner.cotangents())
            total = len(self.owner.custom_vjp.params) - expected
            forward_meshes = []
            cur_fwd = self.owner.function.body
            while isinstance(cur_fwd, core.MeshRegion):
                forward_meshes.append(cur_fwd.mesh)
                cur_fwd = cur_fwd.body
            any_forward_mesh = [
                node.mesh
                for node in core.collect_exprs(self.owner.function.body)
                if isinstance(node, core.MeshRegion)
            ]
            save_meshes = []
            cur_save = save.body
            while isinstance(cur_save, core.MeshRegion):
                save_meshes.append(cur_save.mesh)
                cur_save = cur_save.body
            meshes = (
                save_meshes
                if any_forward_mesh and save_meshes
                else (forward_meshes if forward_meshes else any_forward_mesh[:1])
            )
            if not meshes:
                call = expr.Call(core.FunctionRef((), "save"), tuple(raw_args), type=save.return_type)
                self.save_outputs = {
                    idx: call if total == 1 else tensor.get_item(call, idx, ftype, self.owner.fresh(fname))
                    for idx, ftype, fname in self.owner.save_computed
                }
            else:
                params_per_level = [
                    [expr.Var(name=self.owner.fresh(sparam.name), type=sparam.type) for sparam in save.params]
                    for _ in meshes
                ]
                call = expr.Call(
                    core.FunctionRef((), "save"),
                    tuple(params_per_level[-1]),
                    type=save.return_type,
                )
                computed = self.owner.save_computed
                extracted = [
                    call if total == 1 else tensor.get_item(call, idx, ftype, self.owner.fresh(fname))
                    for idx, ftype, fname in computed
                ]
                region = extracted[0] if len(extracted) == 1 else tensor.pack(tuple(extracted))
                for level_idx in range(len(meshes) - 1, -1, -1):
                    outer_args = raw_args if level_idx == 0 else params_per_level[level_idx - 1]
                    pairs = list(zip(params_per_level[level_idx], outer_args, strict=True))
                    ordered = sorted(pairs, key=capture_name)
                    region = core.MeshRegion(
                        mesh=meshes[level_idx],
                        params=tuple(inner for inner, _ in ordered),
                        args=tuple(arg for _, arg in ordered),
                        body=region,
                        type=region.type,
                    )
                if len(computed) == 1:
                    idx, _, fname = computed[0]
                    self.save_outputs = {idx: self.owner.bound(region, fname)}
                else:
                    self.save_outputs = {
                        idx: tensor.get_item(region, pos, ftype, self.owner.fresh(fname))
                        for pos, (idx, ftype, fname) in enumerate(computed)
                    }
        return self.save_outputs[slot_index]

    def saved_value(self, key: tuple, env) -> expr.Expr:
        """The forward value *key* names, in the scope *env* binds."""
        if key[0] == "node":
            return self.visit(key[1], env)
        if key[0] == "field":
            projected = self.visit(key[1], env)
            current = key[1].type
            for index in key[2]:
                current = current.fields[index]
                projected = tensor.get_item(projected, index, current)
            return projected
        if key[0] == "save":
            return self.save_value(key[1], env)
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
        return tensor.get_item(region, results + index, self.owner.key_type(key), self.owner.key_name(key)[0])
