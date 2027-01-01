"""Executable AST patterns for the parser rewrite prototype.

Patterns choose one local grammar branch. The resulting :class:`AstMatch`
constructs real TileFoundry values after its declared children have been
constructed, then applies the owning pattern's immutable rules in order.
"""

from __future__ import annotations

import ast
import dataclasses
import operator
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import FrameType, MappingProxyType, SimpleNamespace
from typing import Any, ClassVar, Generic, Protocol, TypeVar, cast
from typing import Literal as TypingLiteral

from tilefoundry import services
from tilefoundry import target as tilefoundry_target
from tilefoundry.interfaces import typeinfer, valuation
from tilefoundry.ir import core, dim, expr, types, utils
from tilefoundry.ir import pattern as ir_pattern
from tilefoundry.ir.hir import math, sharding, tensor
from tilefoundry.ir.tir import memory

T = TypeVar("T")
TYPE_INFER_CONTEXT = "<type_infer_context>"


def target_hardware_context(target: tilefoundry_target.Target | None) -> dict[str, object]:
    if target is None:
        return {}
    try:
        facts = target.get_facts(tilefoundry_target.MemoryHierarchyFacts)
    except tilefoundry_target.UnsupportedCapabilityError:
        return {}
    allowed = tuple(expr.resolve_storage(level.name) for level in facts.explicit_levels)
    return {"allowed_storage": (*allowed, expr.StorageKind.UMAT)}


def resolve_mesh_topologies(
    topologies: tuple[types.Topology | str, ...],
    declared: Mapping[str, types.Topology],
) -> tuple[types.Topology, ...]:
    """Resolve string topology names against one function's declared hierarchy."""
    if all(isinstance(topology, str) for topology in topologies):
        return tuple(declared[topology] for topology in topologies)
    if all(hasattr(topology, "name") for topology in topologies):
        return cast(tuple[types.Topology, ...], topologies)
    raise TypeError("Mesh topologies must be names or Topology objects")


class MatchFailure:
    """A refusal travelling back up the pattern graph.

    ``match`` has three outcomes: an ``AstMatch``, ``None`` when the pattern did
    not recognize the shape it was given, and a ``MatchFailure`` when a pattern
    claimed the node and then refused it. Only the third carries a reason, and
    only a pattern that has established the node is its own may produce one.
    """

    node: object

    def render(self, indent: int = 0) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class PatternFailure(MatchFailure):
    """A pattern that claimed this node, refused it, and said why."""

    pattern_id: str
    node: object
    detail: str

    def render(self, indent: int = 0) -> str:
        return f"{'  ' * indent}{self.pattern_id}: {self.detail}"


@dataclass(frozen=True)
class ChoiceFailure(MatchFailure):
    """Every refusal a choice was handed by the alternatives that claimed the node.

    An alternative that did not recognize the node contributes nothing, so a sole
    claimant is the whole report and this wrapper renders as that claimant.
    Several claimants mean their claims overlap, which the report states rather
    than resolving on its own.
    """

    node: object
    causes: tuple[MatchFailure, ...]

    def render(self, indent: int = 0) -> str:
        if len(self.causes) == 1:
            return self.causes[0].render(indent)
        head = f"{'  ' * indent}choice: no alternative matched"
        return "\n".join([head, *(cause.render(indent + 1) for cause in self.causes)])


def is_matched(result: object) -> bool:
    """Whether matching succeeded. Anything else travels back up unchanged."""
    return isinstance(result, AstMatch)


def authored_source_range(
    node: ast.AST, context: "MatchContext"
) -> tuple[str, int, int, int | None, int | None] | None:
    """The source-file range for *node*, using zero-based AST columns."""
    owner = context.function or context.module
    source_filename = owner.source_filename if owner is not None else "<string>"
    line = getattr(node, "lineno", None)
    column = getattr(node, "col_offset", None)
    if not isinstance(line, int) or not isinstance(column, int):
        return None
    end_line = getattr(node, "end_lineno", None)
    end_column = getattr(node, "end_col_offset", None)
    return (
        source_filename,
        line,
        column,
        end_line if isinstance(end_line, int) else None,
        end_column if isinstance(end_column, int) else None,
    )


def unsourced_calls(value: expr.Call) -> tuple[expr.Call, ...]:
    """Calls reachable through Call operands and IR Tuples without a source span."""
    found: list[expr.Call] = []
    pending: list[expr.Expr] = [value]
    seen: set[int] = set()
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, expr.Call):
            if expr.get_metadata(node, expr.SourceSpanMetadata) is not None:
                continue
            found.append(node)
            pending.extend(reversed(node.args))
        elif isinstance(node, expr.Tuple):
            pending.extend(reversed(node.elements))
    return tuple(found)


def authored_span(node: ast.AST, context: "MatchContext") -> expr.SourceSpanMetadata | None:
    """The span of *node*, with a one-based column."""
    source_range = authored_source_range(node, context)
    if source_range is None:
        return None
    source_filename, line, column, end_line, end_column = source_range
    return expr.SourceSpanMetadata(source_filename, line, column + 1, end_line, end_column)


def attach_authored_metadata(value: object, node: ast.AST, context: "MatchContext") -> object:
    """Attach authored source identity to unmarked Calls and regions."""
    if not isinstance(value, (expr.Call, core.LoopRegion, core.MeshRegion)):
        return value
    span = authored_span(node, context)
    if span is None:
        return value
    if isinstance(value, (core.LoopRegion, core.MeshRegion)):
        if expr.get_metadata(value, expr.SourceSpanMetadata) is None:
            value.attach_metadata(span)
        return value
    for call in unsourced_calls(value):
        call.attach_metadata(span)
        if context.binding_name:
            call.attach_metadata(expr.BindingMetadata(context.binding_name))
    return value


runtime = SimpleNamespace(
    Allocate=core.Allocate,
    Call=expr.Call,
    CallableType=types.CallableType,
    BindingSubstitutionCloner=core.BindingSubstitutionCloner,
    Broadcast=types.Broadcast,
    Partial=types.Partial,
    PointerType=types.PointerType,
    ObjectType=types.ObjectType,
    Binary=math.Binary,
    BinaryKind=expr.BinaryKind,
    Constant=expr.Constant,
    DType=expr.DType,
    dtype_members=expr.dtype_members,
    DimAdd=expr.DimAdd,
    DimFloorDiv=expr.DimFloorDiv,
    DimMod=expr.DimMod,
    DimMul=expr.DimMul,
    DimSub=expr.DimSub,
    DimVar=expr.DimVar,
    Range=ir_pattern.Range,
    Evaluate=core.Evaluate,
    For=core.For,
    FunctionRef=core.FunctionRef,
    Expr=expr.Expr,
    Function=core.Function,
    LoopRegion=core.LoopRegion,
    Arange=tensor.Arange,
    IrTuple=expr.Tuple,
    Layout=types.Layout,
    LayoutBase=types.LayoutBase,
    Local=sharding.Local,
    LetStmt=core.LetStmt,
    MeshScope=core.MeshScope,
    MeshRegion=core.MeshRegion,
    If=core.If,
    While=core.While,
    MeshCoord=dim.MeshCoord,
    Mesh=types.Mesh,
    Module=core.Module,
    ModuleList=core.ModuleList,
    OpSchema=expr.OpSchema,
    PrimFunction=core.PrimFunction,
    Reshard=sharding.Reshard,
    TensorView=memory.TensorView,
    Bitcast=tensor.Bitcast,
    Reshape=tensor.Reshape,
    Return=core.Return,
    Sequential=core.Sequential,
    ShapeOf=core.ShapeOf,
    ShardLayout=types.ShardLayout,
    Slice=tensor.Slice,
    Split=types.Split,
    StorageKind=expr.StorageKind,
    TensorType=types.TensorType,
    TupleType=types.TupleType,
    TypeInferContext=typeinfer.TypeInferContext,
    inference_type=typeinfer.inference_type,
    induction_type=typeinfer.induction_type,
    loop_range=typeinfer.loop_range,
    bind_annotation=types.bind_annotation,
    TupleGetItem=tensor.TupleGetItem,
    Unary=math.Unary,
    UnaryKind=expr.UnaryKind,
    Var=expr.Var,
    DISPLAY_NAME=valuation.DISPLAY_NAME,
    compact_row_major=types.compact_row_major,
    make_mesh=utils.from_meshes,
    dim_expr=dim.as_dimension,
    normalize_dim=services.normalize_dim,
    static_dim_value=expr.static_dim_value,
    slice_size=tensor.slice_size,
    simplify_dim=services.simplify_dim,
    resolve_storage=expr.resolve_storage,
    resolve_mesh_topologies=resolve_mesh_topologies,
)


class AstRule(Protocol[T]):
    STATEMENT: ClassVar[str]

    def apply(
        self,
        value: T,
        *,
        match: AstMatch[T],
        context: MatchContext,
    ) -> T: ...


class AstPattern(Protocol[T]):
    element_name: str | None

    def accept(self, visitor: PatternVisitor[Any]) -> Any: ...

    def match(self, node: object, context: MatchContext) -> AstMatch[T] | MatchFailure | None: ...


class PatternVisitor(Protocol[T]):
    def visit(self, pattern: AstPattern[Any]) -> T: ...


def merge_matches(
    owner: AstPattern[Any],
    node: object,
    matches: tuple[AstMatch[Any], ...],
    *,
    pattern_id: str,
    branch_id: str,
) -> AstMatch[Any]:
    captures: dict[str, object] = {}
    children: list[AstChild] = []
    construct_context = None
    selected_branch = branch_id
    selected_pattern_id = pattern_id
    structural_ids = {
        "sequence",
        "field",
        "repeat",
        "optional",
        "capture",
        "child",
        "predicate",
    }
    for matched in matches:
        captures.update(matched.captures)
        children.extend(matched.children)
        construct_context = matched.construct_context or construct_context
        if matched.branch_id not in structural_ids:
            selected_branch = matched.branch_id
        if matched.pattern_id not in structural_ids:
            selected_pattern_id = matched.pattern_id
    return AstMatch(
        owner,
        selected_pattern_id,
        node,
        captures,
        selected_branch,
        tuple(children),
        construct_context,
    )


class CombinatorPattern(AstPattern[Any]):
    """Shared base for executable AstPattern composition nodes."""

    RULES: ClassVar[tuple[AstRule[Any], ...]] = ()
    element_name: str | None = None

    def accept(self, visitor: PatternVisitor[T]) -> T:
        return visitor.visit(self)

    def construct(
        self, match: AstMatch[Any], children: Mapping[str, object], context: MatchContext
    ) -> object:
        if children:
            return tuple(children.values())
        return match.captures.get("value")


class ElementPattern(CombinatorPattern, Generic[T]):
    """A named grammar production backed by one executable syntax graph."""

    syntax: ClassVar[AstPattern[Any] | None] = None
    BIND_RULES: ClassVar[tuple[object, ...]] = ()

    def match(self, node: object, context: MatchContext) -> AstMatch[T] | None:
        syntax = type(self).syntax
        if syntax is None:
            raise TypeError(f"{type(self).__name__} has no executable syntax")
        matched = syntax.match(node, context)
        if not is_matched(matched):
            return matched
        if isinstance(matched.pattern, ElementPattern):
            return matched
        return AstMatch(
            self,
            matched.pattern_id,
            node,
            matched.captures,
            matched.branch_id,
            matched.children,
            matched.construct_context,
        )


class LazyPattern(CombinatorPattern):
    """Resolve one statically bound forward or recursive Pattern reference."""

    def __init__(self, factory: Callable[[], AstPattern[Any]]):
        self.factory = factory
        self.cached: AstPattern[Any] | None = None

    @property
    def pattern(self) -> AstPattern[Any]:
        if self.cached is None:
            self.cached = self.factory()
        return self.cached

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        matched = self.pattern.match(node, context)
        return matched


class AstNodePattern(CombinatorPattern):
    def __init__(self, node_type: type, *parts: AstPattern[Any], grammar_name: str | None = None):
        self.node_type = node_type
        self.parts = tuple(parts)
        self.grammar_name = grammar_name

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        if not isinstance(node, self.node_type):
            return None
        matches: list[AstMatch[Any]] = []
        for part in self.parts:
            matched = part.match(node, context)
            if not is_matched(matched):
                return matched
            matches.append(matched)
        return merge_matches(
            self,
            node,
            tuple(matches),
            pattern_id=self.node_type.__name__,
            branch_id=self.node_type.__name__.lower(),
        )


class FieldPattern(CombinatorPattern):
    def __init__(self, name: str, pattern: AstPattern[Any]):
        self.name = name
        self.pattern = pattern

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        if not hasattr(node, self.name):
            return None
        value = getattr(node, self.name)
        matched = self.pattern.match(value, context)
        if not is_matched(matched):
            return matched
        return AstMatch(
            self,
            matched.pattern_id,
            node,
            matched.captures,
            matched.branch_id,
            matched.children,
            matched.construct_context,
        )


class LiteralPattern(CombinatorPattern):
    def __init__(
        self,
        value: object = dataclasses.MISSING,
        *,
        value_type: type | tuple[type, ...] | None = None,
    ):
        self.value = value
        self.value_type = value_type

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        raw = node.value if isinstance(node, ast.Constant) else node
        if self.value is not dataclasses.MISSING and raw != self.value:
            return None
        if self.value_type is not None and not isinstance(raw, self.value_type):
            return None
        return AstMatch(self, "literal", node, {"value": raw}, "literal")


@dataclass(frozen=True)
class LexicalMeshReferenceRule:
    STATEMENT: ClassVar[str] = (
        "Inside an open mesh scope, an external Mesh or mesh-bearing ShardLayout "
        "cannot stand in for a lexical Mesh binding."
    )

    def apply(self, value, *, node, context):
        infer = context.lexical_scope.lookup(TYPE_INFER_CONTEXT)
        if infer is not None and infer.parent is not None and (
            isinstance(value, types.Mesh)
            or isinstance(value, types.ShardLayout) and value.mesh is not None
        ):
            raise ParseError.from_node(
                node, context, f"layout mesh {node.id!r} is not a lexical Mesh binding; declare the Mesh in the @module class body"
            )
        return value


@dataclass(frozen=True)
class ExternalMeshTopologyRule:
    STATEMENT: ClassVar[str] = (
        "A Mesh that reaches a with header, a where mesh, a type or an attribute of the outer "
        "op call, alone or inside a layout, takes each topology it names by string from the "
        "@module. A Topology object stays as written."
    )

    def apply(self, value, *, node, context):
        return with_declared_topologies(value, node, context)


class ReferencePattern(CombinatorPattern):
    REFERENCE_RULES: ClassVar[tuple[object, ...]] = (LexicalMeshReferenceRule(),)

    def __init__(self, *, resolve: bool = False, expected: type | tuple[type, ...] | None = None):
        self.resolve = resolve
        self.expected = expected

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        if not isinstance(node, (ast.Name, ast.Attribute)):
            return None
        captures: dict[str, object] = {}
        if self.resolve:
            try:
                value = resolve_reference(node, context)
            except ParseError:
                return None
            if self.expected is not None and not isinstance(value, self.expected):
                return None
            captures["reference"] = value
        return AstMatch(self, "reference", node, captures, "reference")


class SequencePattern(CombinatorPattern):
    def __init__(self, *patterns: AstPattern[Any]):
        self.patterns = tuple(patterns)

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        if not isinstance(node, (tuple, list)) or len(node) != len(self.patterns):
            return None
        matches: list[AstMatch[Any]] = []
        for value, pattern in zip(node, self.patterns):
            matched = pattern.match(value, context)
            if not is_matched(matched):
                return matched
            matches.append(matched)
        return merge_matches(
            self,
            node,
            tuple(matches),
            pattern_id="sequence",
            branch_id="sequence",
        )


class ChoicePattern(CombinatorPattern):
    def __init__(self, *patterns: AstPattern[Any]):
        self.patterns = tuple(patterns)

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        """Take the first alternative that matches, keeping what the others refused.

        An alternative returning ``None`` did not recognize the node and has no
        opinion, so nothing is recorded for it; only an alternative that claimed
        the node and then refused contributes to the report.
        """
        failures: list[MatchFailure] = []
        for pattern in self.patterns:
            matched = pattern.match(node, context)
            if is_matched(matched):
                return matched
            if isinstance(matched, MatchFailure):
                failures.append(matched)
        return ChoiceFailure(node, tuple(failures)) if failures else None


class ConditionPattern(CombinatorPattern):
    """Run one sub-pattern only when an explicit context condition holds."""

    def __init__(
        self,
        label: str,
        test: Callable[[object, MatchContext], bool],
        pattern: AstPattern[Any],
    ):
        self.label = label
        self.test = test
        self.pattern = pattern

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        if not self.test(node, context):
            return None
        return self.pattern.match(node, context)


class OptionalPattern(CombinatorPattern):
    def __init__(self, pattern: AstPattern[Any]):
        self.pattern = pattern

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        if node is None:
            return AstMatch(self, "optional", node, {}, "optional")
        matched = self.pattern.match(node, context)
        if not is_matched(matched):
            return matched
        return AstMatch(
            self,
            matched.pattern_id,
            node,
            matched.captures,
            matched.branch_id,
            matched.children,
            matched.construct_context,
        )


def index_child(child: AstChild, index: int) -> AstChild:
    return dataclasses.replace(child, name=child.name.format(index=index))


class RepeatPattern(CombinatorPattern):
    def __init__(self, pattern: AstPattern[Any], *, minimum: int = 0):
        self.pattern = pattern
        self.minimum = minimum

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        if not isinstance(node, (tuple, list)) or len(node) < self.minimum:
            return None
        matches: list[AstMatch[Any]] = []
        for index, value in enumerate(node):
            matched = self.pattern.match(value, context)
            if not is_matched(matched):
                return matched
            matches.append(
                dataclasses.replace(
                    matched,
                    children=tuple(index_child(child, index) for child in matched.children),
                )
            )
        return merge_matches(
            self,
            node,
            tuple(matches),
            pattern_id="repeat",
            branch_id="repeat",
        )


class PredicatePattern(CombinatorPattern):
    def __init__(self, label: str, predicate: Callable[[object, MatchContext], bool]):
        self.label = label
        self.predicate = predicate

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        if not self.predicate(node, context):
            return None
        return AstMatch(self, "predicate", node, {}, "predicate")


class CapturePattern(CombinatorPattern):
    def __init__(self, name: str, extractor: Callable[[object, MatchContext], object]):
        self.name = name
        self.extractor = extractor

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        try:
            value = self.extractor(node, context)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        return AstMatch(self, "capture", node, {self.name: value}, "capture")


class ChildPattern(CombinatorPattern):
    def __init__(
        self,
        name: str,
        pattern: AstPattern[Any] | Callable[[], AstPattern[Any]],
        situation: str,
        role: str | None = None,
        *,
        values: Mapping[str, object]
        | Callable[[object, MatchContext], Mapping[str, object]]
        | None = None,
        isolated_scope: bool = False,
        transform: Callable[[object], object] | None = None,
    ):
        self.name = name
        self.declared = pattern
        self.situation = situation
        self.role = role
        self.values = values
        self.isolated_scope = isolated_scope
        self.transform = transform

    @property
    def pattern(self) -> AstPattern[Any]:
        pattern = self.declared
        if callable(pattern):
            pattern = pattern()
            self.declared = pattern
        return pattern

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        value = self.transform(node) if self.transform is not None else node
        if not isinstance(value, ast.AST):
            return None
        values = self.values(value, context) if callable(self.values) else self.values or {}
        child = AstChild(
            self.name,
            self.pattern,
            value,
            self.situation,
            self.role,
            values=values,
            isolated_scope=self.isolated_scope,
        )
        return AstMatch(self, "child", node, {}, "child", (child,))


class BranchPattern(CombinatorPattern):
    def __init__(self, branch_id: str, pattern: AstPattern[Any], *, pattern_id: str | None = None):
        self.branch_id = branch_id
        self.pattern = pattern
        self.pattern_id = pattern_id or branch_id

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        matched = self.pattern.match(node, context)
        if not is_matched(matched):
            return matched
        return AstMatch(
            self,
            self.pattern_id,
            node,
            matched.captures,
            self.branch_id,
            matched.children,
            matched.construct_context,
        )


class BindPattern(CombinatorPattern):
    """Add semantic captures/children after an executable structural match."""

    def __init__(
        self,
        pattern: AstPattern[Any],
        enter: Callable[
            [object, MatchContext, AstMatch[Any]], AstMatch[Any] | MatchFailure | None
        ],
    ):
        self.pattern = pattern
        self.enter = enter

    def match(self, node: object, context: MatchContext) -> AstMatch[Any] | MatchFailure | None:
        matched = self.pattern.match(node, context)
        if not is_matched(matched):
            return matched
        bound = self.enter(node, context, matched)
        return bound


@dataclass(frozen=True)
class RegionCaptures:
    """The parameters of one open HIR region: a name read through its boundary gets one."""

    infer: AuthoredInferContext
    slots: dict[str, tuple[object, object]] = field(default_factory=dict)
    values: dict[str, object] = field(default_factory=dict)

    def read(self, name: str, value: object) -> object:
        """The value inside the region of an outer *value*; a tile window moves to its new start."""
        if name in self.values:
            return self.values[name]
        outer = value.start if isinstance(value, slice) else value
        if not isinstance(outer, runtime.Expr):
            return value
        param = runtime.Var(type=outer.type, name=name)
        self.slots[name] = (param, outer)
        self.infer.capture(param, outer)
        inner = param
        if isinstance(value, slice):
            width = runtime.normalize_dim(runtime.simplify_dim("sub", (value.stop, outer)))
            inner = slice(param, runtime.simplify_dim("add", (param, width)), value.step)
        self.values[name] = inner
        return inner


class LexicalScope:
    """Parser-local lexical frames shared by sequential child construction.

    A frame that opens an HIR region holds its captures. `read` passes an outer
    value through each region boundary; `lookup` only looks.
    """

    def __init__(
        self,
        frames: tuple[Mapping[str, object], ...] | None = None,
        mesh_names: tuple[set[str], ...] | None = None,
        regions: tuple[RegionCaptures | None, ...] | None = None,
    ):
        source = frames or ({},)
        self.frames = [dict(frame) for frame in source]
        self.mesh_names = [
            set(names) for names in (mesh_names or tuple(set() for _ in source))
        ]
        self.regions = list(regions or (None,) * len(self.frames))
        if not len(self.frames) == len(self.mesh_names) == len(self.regions):
            raise ValueError("lexical frames, mesh bindings and regions must have the same length")

    def define(self, name: str, value: object) -> None:
        """Bind *name* in the innermost frame, which lists its names by their last binding."""
        self.frames[-1].pop(name, None)
        self.frames[-1][name] = value
        self.mesh_names[-1].discard(name)

    def define_mesh(self, name: str, value: object) -> None:
        self.frames[-1][name] = value
        self.mesh_names[-1].add(name)

    def lookup(self, name: str) -> object | None:
        for frame in reversed(self.frames):
            if name in frame:
                return frame[name]
        return None

    def read(self, name: str) -> object | None:
        for depth in reversed(range(len(self.frames))):
            if name in self.frames[depth]:
                value = self.frames[depth][name]
                for region in self.regions[depth + 1 :]:
                    value = value if region is None else region.read(name, value)
                return value
        return None

    def lookup_mesh(self, name: str) -> object | None:
        for frame, mesh_names in reversed(tuple(zip(self.frames, self.mesh_names))):
            if name in frame:
                return frame[name] if name in mesh_names else None
        return None

    def fork(self) -> LexicalScope:
        return LexicalScope(
            tuple(self.frames) + ({},),
            tuple(self.mesh_names) + (set(),),
            tuple(self.regions) + (None,),
        )

    def push_frame(self, region: RegionCaptures | None = None) -> None:
        self.frames.append({})
        self.mesh_names.append(set())
        self.regions.append(region)

    def pop_frame(self) -> dict[str, object]:
        if len(self.frames) == 1:
            raise RuntimeError("cannot pop the root lexical frame")
        self.mesh_names.pop()
        self.regions.pop()
        return self.frames.pop()

    def pop_region(self) -> tuple[dict[str, tuple[object, object]], dict[str, object]]:
        """Close a region: its (parameter, argument) slots by name, and the names its body bound."""
        slots = dict(sorted(self.regions[-1].slots.items()))
        return slots, self.pop_frame()

    def items(self):
        merged: dict[str, object] = {}
        for frame in self.frames:
            merged.update(frame)
        return merged.items()


class FunctionRole(StrEnum):
    ROOT = "root"
    VARIANT = "variant"
    CONVERTER = "converter"


@dataclass
class ParserState:
    """Mutable state owned by one Function parse."""

    mesh_coordinates: dict[tuple[int, int], object] = field(default_factory=dict)
    opened_mesh: bool = False
    unscoped_call: ast.AST | None = None
    body_type: object | None = None

    def record_body_type(self, body_type: object | None) -> None:
        self.body_type = body_type

    def forget_body_type(self) -> None:
        self.body_type = None

    def cache_mesh_coordinate(self, key: tuple[int, int], coordinate: object) -> None:
        self.mesh_coordinates[key] = coordinate

    def open_mesh(self) -> None:
        self.opened_mesh = True

    def note_unscoped_call(self, node: ast.AST) -> None:
        self.unscoped_call = node


@dataclass(frozen=True)
class LoopFrame:
    kind: str
    target: str
    induction_var: object
    start: object
    extent: object
    step: object


@dataclass(frozen=True)
class FuncContext:
    """Function-level authored inputs known before walking a FunctionDef."""

    dialect: TypingLiteral["hir", "tir"]
    role: FunctionRole = FunctionRole.ROOT
    closure: Mapping[str, object] = field(default_factory=dict)
    topologies: Mapping[str, object] = field(default_factory=dict)
    source_filename: str = "<string>"
    module_scope: object | None = None
    module: ModuleBuildContext | None = None
    base: object | None = None
    key: object | None = None
    target: object | None = None
    meshes: Mapping[str, object] = field(default_factory=dict)
    output_count: int = 1
    source_file: str | None = None
    hardware_context: Mapping[str, object] = field(default_factory=dict)
    binding_name: str | None = None
    base_name: str | None = None
    function_kind: str | None = field(default=None, repr=False)
    state: ParserState = field(default_factory=ParserState)

    def __post_init__(self) -> None:
        role = self.role
        if self.function_kind is not None and role is FunctionRole.ROOT:
            role = self.function_kind
        if isinstance(role, str) and role not in {item.value for item in FunctionRole}:
            role = (
                FunctionRole.ROOT if role in {"func", "prim_func", "kernel"} else FunctionRole(role)
            )
        if role is not self.role:
            object.__setattr__(self, "role", role)
        if self.function_kind is None:
            object.__setattr__(
                self,
                "function_kind",
                "prim_func"
                if role is FunctionRole.ROOT and self.dialect == "tir"
                else "func"
                if role is FunctionRole.ROOT
                else role.value,
            )

    @property
    def specializations(self) -> tuple[object, ...]:
        return () if self.role is not FunctionRole.VARIANT or self.key is None else (self.key,)

    @property
    def converter(self) -> object | None:
        return self.key if self.role is FunctionRole.CONVERTER else None


@dataclass
class AuthoredInferContext(typeinfer.TypeInferContext):
    """Type inference while a function is parsed; it carries the parsed function's target."""

    def capture(self, param: expr.Var, value: expr.Expr) -> None:
        """Every context of the function shares the aliases, so an open region can still grow."""
        self.loop_aliases[id(param)] = self.capture_root(value)


@dataclass(frozen=True)
class ModuleFunctionValidationRule:
    STATEMENT: ClassVar[str] = (
        "A module function must satisfy its root, variant, or converter role before mutation."
    )

    def apply(
        self,
        function: object,
        *,
        context: FuncContext,
        module: ModuleBuildContext,
    ) -> object:
        module.check_function(function, context)
        return function


@dataclass(frozen=True)
class ModuleFunctionRegistrationRule:
    STATEMENT: ClassVar[str] = "A validated module function must be recorded in declaration order."

    def apply(
        self,
        function: object,
        *,
        context: FuncContext,
        module: ModuleBuildContext,
    ) -> object:
        module.record_function(function, context)
        return function


@dataclass(frozen=True)
class ModuleFinalizationRule:
    STATEMENT: ClassVar[str] = (
        "A module declaration must contain valid unique members and a resolvable entry."
    )

    def apply(self, cls: type, *, module: ModuleBuildContext) -> object:
        return module.build_module(cls)


def binding_error(role: FunctionRole, binding: str, owner: str | None) -> str:
    return f"@module {owner or '<module>'!r}: duplicate {role.value} binding {binding!r}"


@dataclass
class ModuleBuildContext:
    """Authoring ledger for one Python ``@module`` class body.

    The context is deliberately independent from recursive ``MatchContext``.
    It is created while the decorator expression is evaluated, looked up by
    declaring frame during class-body execution, and consumed exactly once by
    :meth:`finalize`.
    """

    owner_frame: FrameType
    owner_name: str | None = None
    closure: Mapping[str, object] = field(default_factory=dict)
    source_filename: str = "<string>"
    module_scope: LexicalScope = field(default_factory=LexicalScope)
    entry: str | None = None
    target: object | None = None
    topologies: tuple[object, ...] | None = None
    roots: list[object] = field(default_factory=list)
    bindings: dict[str, FunctionRole] = field(default_factory=dict)
    binding_values: dict[str, object] = field(default_factory=dict)
    owned: dict[int, FunctionRole] = field(default_factory=dict)
    variant_keys: dict[int, set[object]] = field(default_factory=dict)
    converter_keys: dict[int, set[str]] = field(default_factory=dict)
    declarations: list[object] = field(default_factory=list)
    children: dict[str, object] = field(default_factory=dict)
    meshes: dict[str, object] = field(default_factory=dict)
    consumed: bool = False
    FUNCTION_RULES: ClassVar[tuple[object, ...]] = (
        ModuleFunctionValidationRule(),
        ModuleFunctionRegistrationRule(),
    )
    FINALIZATION_RULES: ClassVar[tuple[object, ...]] = (ModuleFinalizationRule(),)

    @property
    def functions(self) -> tuple[object, ...]:
        """The prototypes parsed so far, which a function body may reference by name."""
        return tuple(self.roots)

    def name_owner(self, name: str) -> None:
        self.owner_name = name

    def function_context(
        self,
        *,
        dialect: TypingLiteral["hir", "tir"],
        role: FunctionRole,
        binding_name: str,
        closure: Mapping[str, object] | None = None,
        base: object | None = None,
        key: object | None = None,
        output_count: int = 1,
        source_file: str | None = None,
    ) -> FuncContext:
        topology_scope = {
            types.topology_name(topology): topology
            for topology in (self.topologies or ())
        }
        return FuncContext(
            dialect=dialect,
            role=role,
            closure=closure if closure is not None else self.closure,
            topologies=topology_scope,
            source_filename=self.source_filename,
            module_scope=self.module_scope,
            module=self,
            base=base,
            key=key,
            target=self.target,
            meshes=self.meshes,
            output_count=output_count,
            source_file=source_file,
            hardware_context=target_hardware_context(self.target),
            binding_name=binding_name,
        )

    def validate_function(self, function: object, context: FuncContext) -> None:
        self.FUNCTION_RULES[0].apply(function, context=context, module=self)

    def check_function(self, function: object, context: FuncContext) -> None:
        role = context.role
        binding = context.binding_name or getattr(function, "name", "<anonymous>")
        if role is FunctionRole.ROOT:
            if binding == "_":
                raise ValueError(
                    f"@module {self.owner_name or '<module>'!r}: a root binding may not be named '_'"
                )
            if binding in self.bindings:
                raise ValueError(binding_error(role, binding, self.owner_name))
            if any(
                getattr(root, "name", None) == getattr(function, "name", None)
                for root in self.roots
            ):
                raise ValueError(
                    binding_error(role, getattr(function, "name", binding), self.owner_name)
                )
            return
        base = context.base
        expected_base = runtime.PrimFunction if context.dialect == "tir" else runtime.Function
        if base is None or not isinstance(base, expected_base):
            raise ValueError(f"{role.value} {binding!r}: base is not a matching Function")
        if getattr(base, "sealed", False):
            raise RuntimeError(f"base {base.name!r}: cannot register {role.value} after seal")
        if binding == "_" and role is FunctionRole.VARIANT:
            raise ValueError(f"base {base.name!r}: a variant binding may not be named '_'")
        if binding in self.bindings and role is not FunctionRole.CONVERTER:
            raise ValueError(binding_error(role, binding, self.owner_name))
        if role is FunctionRole.VARIANT:
            if getattr(function, "body", None) is None:
                raise ValueError(f"base {base.name!r}: a variant must have a real body")
            keys = self.variant_keys.setdefault(id(base), set())
            key = context.key
            if key in keys:
                raise ValueError(f"base {base.name!r}: duplicate specialization key {key!r}")
            return
        if getattr(function, "body", None) is None:
            raise ValueError(f"base {base.name!r}: a converter must have a real body")
        key = context.key
        if not isinstance(key, str):
            raise TypeError(f"base {base.name!r}: converter weight key must be str")
        keys = self.converter_keys.setdefault(id(base), set())
        if key in keys:
            raise ValueError(f"base {base.name!r}: duplicate converter weight {key!r}")

    def commit_function(self, function: object, context: FuncContext) -> None:
        self.FUNCTION_RULES[1].apply(function, context=context, module=self)

    def record_function(self, function: object, context: FuncContext) -> None:
        role = context.role
        binding = context.binding_name or getattr(function, "name", "<anonymous>")
        if role is FunctionRole.ROOT:
            self.roots.append(function)
            self.bindings[binding] = role
            self.binding_values[binding] = function
            return
        base = context.base
        assert base is not None
        if role is FunctionRole.VARIANT:
            base.add_variant(function)
            self.variant_keys.setdefault(id(base), set()).add(context.key)
        else:
            base.add_converter(context.key, function)
            self.converter_keys.setdefault(id(base), set()).add(context.key)
        self.bindings[binding] = role
        self.binding_values[binding] = function
        self.owned[id(function)] = role

    def finalize(self, cls: type) -> object:
        value: object = cls
        for rule in self.FINALIZATION_RULES:
            value = rule.apply(value, module=self)
        return value

    def build_module(self, cls: type) -> object:
        if self.consumed:
            raise RuntimeError(
                f"@module {self.owner_name or cls.__name__!r}: declaration context already consumed"
            )
        self.consumed = True
        consume_module_context(self)
        functions: list[object] = []
        children = self.children
        wrappers: dict[int, str] = {}
        methods: dict[str, object] = {}
        for name, value in vars(cls).items():
            if name == "__call__":
                raise TypeError(
                    f"@module {cls.__name__!r}: a class-body __call__ has no effect "
                    "-- name the method `forward` instead"
                )
            if name.startswith("__") and name.endswith("__"):
                continue
            if isinstance(value, (runtime.Module, runtime.ModuleList)):
                children[name] = child_slot(name, value, wrappers)
            elif (
                isinstance(value, (tuple, list))
                and value
                and all(isinstance(item, runtime.Module) for item in value)
            ):
                raise TypeError(
                    f"@module {cls.__name__!r}: member {name!r} is a list/tuple of Modules; "
                    "use ModuleList(definition, N) instead"
                )
            elif isinstance(value, (runtime.Function, runtime.PrimFunction)):
                if id(value) in self.owned:
                    continue
                functions.append(value)
            elif isinstance(value, types.Mesh):
                self.meshes[name] = value
            elif getattr(value, "is_deferred", False):
                continue
            elif callable(value):
                methods[name] = value
            else:
                raise TypeError(
                    f"@module {cls.__name__!r}: member {name!r} is a "
                    f"{type(value).__name__}, not an @func / @prim_func result, a "
                    "Module / ModuleList, a Mesh, or a plain function; a "
                    "@module class body may contain only these member kinds"
                )
        for binding, role in self.bindings.items():
            value = vars(cls).get(binding)
            expected = self.binding_values.get(binding)
            if role is not FunctionRole.CONVERTER and value is not expected:
                raise ValueError(
                    f"@module {cls.__name__!r}: registered {role.value} {binding!r} "
                    "was overwritten or aliased"
                )
        for name, child in children.items():
            self.module_scope.define(name, child)
        for declaration in self.declarations:
            parsed = declaration.parse()
            if declaration.role is FunctionRole.ROOT:
                functions.append(parsed)

        names = [getattr(fn, "name", None) for fn in functions]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"@module {cls.__name__!r}: duplicate function name(s) {duplicates} "
                "(a class-body alias of a DSL function is not allowed)"
            )
        if not functions and not children and not methods:
            raise TypeError(
                f"@module {cls.__name__!r}: empty class body; declare a Function, "
                "child Module, or orchestration method"
            )
        if self.entry is not None and self.entry not in names:
            raise ValueError(
                f"@module {cls.__name__!r}: entry {self.entry!r} names no collected function (have {names})"
            )
        result = runtime.Module(
            name=cls.__name__,
            functions=tuple(functions),
            entry=self.entry,
            children=children,
            target=self.target,
            topologies=self.topologies,
            methods=methods,
        )
        return result


class ModuleContexts:
    """The module declarations whose class bodies are currently executing."""

    def __init__(self) -> None:
        self.contexts: list[ModuleBuildContext] = []

    def register(self, context: ModuleBuildContext) -> None:
        self.contexts.append(context)

    def consume(self, context: ModuleBuildContext) -> None:
        try:
            self.contexts.remove(context)
        except ValueError:
            pass

    def for_frame(self, frame: FrameType | None) -> ModuleBuildContext | None:
        while frame is not None:
            if "__qualname__" in frame.f_locals:
                for context in reversed(self.contexts):
                    if context.owner_frame is frame.f_back:
                        context.name_owner(frame.f_locals["__qualname__"].rsplit(".", 1)[-1])
                        return context
                return None
            if frame.f_code.co_name == "<module>":
                return None
            frame = frame.f_back
        return None


MODULE_CONTEXTS = ModuleContexts()


def child_slot(name: str, value, wrappers: dict[int, str]):
    """The ``Module.children`` value a class-body member *name* declares.

    One ``ModuleList`` wrapper names one slot; *wrappers* records the slot
    each wrapper already took.
    """
    if isinstance(value, core.Module):
        return value
    if id(value) in wrappers:
        raise ValueError(
            f"ModuleList is already in slot {wrappers[id(value)]!r}; cannot also use slot {name!r}"
        )
    wrappers[id(value)] = name
    return value.slot


def register_module_context(context: ModuleBuildContext) -> None:
    MODULE_CONTEXTS.register(context)


def create_module_context(
    *,
    entry: str | None = None,
    target: object | None = None,
    topologies: tuple[object, ...] | None = None,
    closure: Mapping[str, object] | None = None,
    owner_frame: FrameType | None = None,
    owner_name: str | None = None,
    source_filename: str = "<string>",
) -> ModuleBuildContext:
    """Create and register a context from a module decorator expression."""
    frame = owner_frame or sys._getframe(1)
    context = ModuleBuildContext(
        owner_frame=frame,
        owner_name=owner_name,
        closure=closure or {},
        source_filename=source_filename,
        entry=entry,
        target=target,
        topologies=topologies,
    )
    register_module_context(context)
    return context


def module_context_for_frame(frame: FrameType | None) -> ModuleBuildContext | None:
    return MODULE_CONTEXTS.for_frame(frame)


def consume_module_context(context: ModuleBuildContext) -> None:
    MODULE_CONTEXTS.consume(context)


@dataclass(frozen=True)
class MatchContext:
    """Inherited context for one recursive grammar position."""

    function: FuncContext | None
    module: ModuleBuildContext | None
    situation: str
    role: str | None = None
    binding_name: str | None = None
    lexical_scope: LexicalScope = field(default_factory=LexicalScope)
    parent: MatchContext | None = None
    values: Mapping[str, object] = field(default_factory=dict)

    @classmethod
    def from_function(cls, function: FuncContext) -> MatchContext:
        scope = LexicalScope()
        context = cls(
            function=function,
            module=None,
            situation="function",
            role="function",
            lexical_scope=scope,
            values=function.hardware_context,
        )
        for name, mesh in function.meshes.items():
            node = ast.Name(id=name)
            topologies = resolve_mesh_topologies_at(
                mesh.topologies, function.topologies, node, context
            )
            parent = with_declared_topologies(mesh.parent, node, context)
            scope.define_mesh(name, dataclasses.replace(mesh, topologies=topologies, parent=parent))
        scope.define(
            TYPE_INFER_CONTEXT,
            AuthoredInferContext(module=function.module, mesh_scope=None, target=function.target),
        )
        return context

    def child(
        self,
        *,
        situation: str,
        role: str | None = None,
        binding_name: str | None = None,
        values: Mapping[str, object] | None = None,
        lexical_bindings: Mapping[str, object] | None = None,
        isolated_scope: bool = False,
        function: FuncContext | None = None,
        module: ModuleBuildContext | None = None,
    ) -> MatchContext:
        merged = dict(self.values)
        if values:
            merged.update(values)
        switching_function = function is not None and function is not self.function
        if switching_function:
            scope = LexicalScope()
            scope.define(
                TYPE_INFER_CONTEXT,
                AuthoredInferContext(
                    module=function.module,
                    target=function.target,
                ),
            )
        else:
            scope = self.lexical_scope.fork() if isolated_scope else self.lexical_scope
        if lexical_bindings:
            for name, value in lexical_bindings.items():
                scope.define(name, value)
        return MatchContext(
            function=function or self.function,
            module=module or self.module,
            situation=situation,
            role=role,
            binding_name=binding_name,
            lexical_scope=scope,
            parent=self,
            values=merged,
        )

    def resolve_static(self, node: ast.AST, expected: type[T] | tuple[type[Any], ...]) -> T:
        if not isinstance(node, (ast.Name, ast.Attribute)):
            raise ParseError.from_node(node, self, "static references use Name or Attribute")
        value = resolve_reference(node, self)
        if not isinstance(value, expected):
            raise ParseError.from_node(
                node,
                self,
                f"static reference resolved to {type(value).__name__}, "
                f"expected {expected_name(expected)}",
            )
        return value


@dataclass(frozen=True)
class AstChild:
    name: str
    pattern: AstPattern[Any]
    node: ast.AST
    situation: str
    role: str | None = None
    values: Mapping[str, object] = field(default_factory=dict)
    isolated_scope: bool = False
    function_context: FuncContext | None = None
    module_context: ModuleBuildContext | None = None
    lexical_bindings: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class AstMatch(Generic[T]):
    pattern: AstPattern[T]
    pattern_id: str
    node: ast.AST
    captures: Mapping[str, object]
    branch_id: str
    children: tuple[AstChild, ...] = ()
    construct_context: MatchContext | None = None

    def construct(self, children: Mapping[str, object], context: MatchContext) -> T:
        pattern_constructor = getattr(self.pattern, "construct", None)
        if not callable(pattern_constructor):
            raise TypeError(f"Pattern {type(self.pattern).__name__} has no construct method")
        value = attach_authored_metadata(
            pattern_constructor(self, children, context), self.node, context
        )
        for rule in self.pattern.RULES:
            value = rule.apply(value, match=self, context=context)
        return attach_authored_metadata(value, self.node, context)


class ParseError(expr.IRError):
    """A grammar or context rule failure anchored to an authored AST node."""

    def __init__(
        self,
        *,
        node: ast.AST,
        context: MatchContext,
        detail: str | None = None,
    ):
        span = authored_span(node, context)
        location = "" if span is None else f" at {span.file}:{span.line}:{span.column}"
        message = detail or f"no AST pattern matched situation {context.situation!r}"
        if context.role:
            message += f" (role {context.role!r})"
        super().__init__(message + location, span=span)
        self.node = node
        self.context = context
        self.detail = detail

    @classmethod
    def from_node(
        cls, node: ast.AST, context: MatchContext, detail: str | None = None
    ) -> ParseError:
        return cls(node=node, context=context, detail=detail)


class DeclarationOrderError(ParseError):
    """A name a function body uses before the @module declaration that binds it.

    It is not a failed alternative: a call pattern does not fall back to
    another reading of the name.
    """


def resolve_mesh_topologies_at(topologies, declared, node, context):
    """Resolve mesh topologies and anchor declaration errors to *node*."""
    try:
        return resolve_mesh_topologies(topologies, declared)
    except KeyError as error:
        raise ParseError.from_node(
            node,
            context,
            f"topology {error.args[0]!r} not declared by @module",
        ) from error
    except TypeError as error:
        raise ParseError.from_node(node, context, str(error)) from error


def with_declared_topologies(value, node, context):
    """*value* with each Mesh it carries naming its topologies from the @module.

    A Mesh names its topologies by string until a module says which topologies
    those are. The walk follows IR fields only: the parent of a slice, the layout
    and mesh of a ShardLayout, both sides of a ComposedLayout and the layout of
    each tensor in a type. A Topology object stays as written, and a part with
    nothing to resolve keeps its identity. A Mesh parent takes no part in
    equality, so each part is compared by identity.
    """
    if context.function is None:
        return value
    declared = context.function.topologies

    def resolved(item):
        if isinstance(item, types.Mesh):
            topologies = item.topologies
            if any(isinstance(topology, str) for topology in topologies):
                topologies = resolve_mesh_topologies_at(topologies, declared, node, context)
            parent = None if item.parent is None else resolved(item.parent)
            return replaced(item, topologies=topologies, parent=parent)
        if isinstance(item, types.ShardLayout):
            return replaced(item, layout=resolved(item.layout), mesh=resolved(item.mesh))
        if isinstance(item, types.ComposedLayout):
            return replaced(item, inner=resolved(item.inner), outer=resolved(item.outer))
        if isinstance(item, (types.TensorType, types.TupleType)):
            return utils.map_tensor_types(
                item, lambda leaf: replaced(leaf, layout=resolved(leaf.layout))
            )
        return item

    return resolved(value)


def replaced(value, **fields):
    """*value* with *fields*, or *value* itself when it already holds each of them."""
    if all(getattr(value, name) is held for name, held in fields.items()):
        return value
    return dataclasses.replace(value, **fields)


def unclaimed_detail(node: ast.AST) -> str | None:
    """Describe a node no pattern would take, when its shape says enough.

    This is the only place where "no alternative is left" is a fact rather than
    a position in one choice, so it is the only place a description may be
    derived from the node instead of stated by a pattern.
    """
    if not isinstance(node, ast.Call):
        return None
    try:
        callee = ast.unparse(node.func)
    except (TypeError, ValueError):
        callee = type(node.func).__name__
    keywords = [keyword.arg or "**" for keyword in node.keywords]
    stated = f"keywords {keywords!r}" if keywords else "no keywords"
    return f"unsupported call {callee!r} ({len(node.args)} positional, {stated})"


def parse_node(pattern: AstPattern[T], node: ast.AST, context: MatchContext) -> T:
    """Select, recursively construct, and apply rules for one local pattern."""
    matched = pattern.match(node, context)
    if isinstance(matched, MatchFailure):
        raise ParseError.from_node(node, context, matched.render())
    if matched is None:
        raise ParseError.from_node(node, context, unclaimed_detail(node))
    active_context = matched.construct_context or context
    children: dict[str, object] = {}
    for child in matched.children:
        if child.name in children:
            raise RuntimeError(f"duplicate AstChild name {child.name!r}")
        binding_name = None
        if child.name == "value":
            binding_name = matched.captures.get("name")
            if binding_name is None:
                names = matched.captures.get("names")
                if isinstance(names, tuple):
                    binding_name = ", ".join(names)
        child_context = active_context.child(
            situation=child.situation,
            role=child.role,
            binding_name=binding_name,
            values={
                **child.values,
                **(
                    matched.pattern.child_values(matched, child, children, active_context)
                    if hasattr(matched.pattern, "child_values")
                    else {}
                ),
            },
            lexical_bindings=child.lexical_bindings,
            isolated_scope=child.isolated_scope,
            function=child.function_context,
            module=child.module_context,
        )
        children[child.name] = parse_node(child.pattern, child.node, child_context)
    return matched.construct(children, active_context)


def expected_name(expected: type | tuple[type, ...]) -> str:
    if isinstance(expected, tuple):
        return " | ".join(item.__name__ for item in expected)
    return expected.__name__


def refuse_later_declaration(node: ast.Name, context: MatchContext) -> None:
    """Refuse a name this @module declares by a function not parsed yet.

    A parsed declaration is already in the module scope; one not parsed yet is
    declared later, which the language refuses (declare before use) rather
    than reading a global or closure value of the same name.
    """
    function = context.function
    module = None if function is None else function.module
    for declaration in getattr(module, "declarations", ()):
        if (
            declaration.binding_name == node.id
            and declaration.role in (FunctionRole.ROOT, FunctionRole.VARIANT)
            and declaration.parsed is None
        ):
            raise DeclarationOrderError.from_node(
                node,
                context,
                f"{node.id!r} is declared later in @module {module.owner_name!r}; declare it before use",
            )


def resolve_reference(node: ast.AST, context: MatchContext) -> object:
    def external_value(value):
        for rule in ReferencePattern.REFERENCE_RULES:
            value = rule.apply(value, node=node, context=context)
        return value

    if isinstance(node, ast.Name):
        lexical = context.lexical_scope.read(node.id)
        if lexical is not None:
            return lexical
        function = context.function
        module = context.module
        module_scope = (
            function.module_scope
            if function is not None
            else module.module_scope
            if module is not None
            else None
        )
        if isinstance(module_scope, Mapping) and node.id in module_scope:
            return external_value(module_scope[node.id])
        lookup = getattr(module_scope, "lookup", None)
        if callable(lookup):
            try:
                value = lookup(node.id)
            except (KeyError, ValueError):
                pass
            else:
                if value is not None:
                    return external_value(value)
        refuse_later_declaration(node, context)
        closure = (
            function.closure
            if function is not None
            else module.closure
            if module is not None
            else {}
        )
        if node.id in closure:
            return external_value(closure[node.id])
        raise ParseError.from_node(node, context, f"undefined static name {node.id!r}")
    if isinstance(node, ast.Attribute):
        owner = resolve_reference(node.value, context)
        if isinstance(owner, core.Module):
            try:
                child = owner.children.get(node.attr)
                return child if child is not None else owner.lookup(node.attr)
            except ValueError as error:
                raise ParseError.from_node(node, context, str(error)) from error
        try:
            return getattr(owner, node.attr)
        except AttributeError as error:
            raise ParseError.from_node(
                node, context, f"{type(owner).__name__} has no attribute {node.attr!r}"
            ) from error
    raise ParseError.from_node(node, context, "expected static Name or Attribute")


def is_allocation_callee(node: object, context: MatchContext) -> bool:
    """Recognize the allocation spelling on the T dialect, including imported aliases."""
    if not isinstance(node, ast.Attribute) or node.attr != "alloc_tensor":
        return False
    try:
        return resolve_reference(node.value, context) is sys.modules.get("tilefoundry.dsl.T")
    except DeclarationOrderError:
        raise
    except ParseError:
        return False


BINARY_OPERATORS: Mapping[type[ast.operator], Callable[[Any, Any], Any]] = MappingProxyType(
    {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
)
UNARY_OPERATORS: Mapping[type[ast.unaryop], Callable[[Any], Any]] = MappingProxyType(
    {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
        ast.Not: operator.not_,
    }
)


@dataclass(frozen=True)
class CanonicalDTypeRule:
    STATEMENT: ClassVar[str] = "A dtype must resolve to a canonical DType."

    def apply(self, value, *, match, context):
        if not isinstance(value, runtime.DType):
            raise ParseError.from_node(match.node, context, "dtype did not construct DType")
        canonical = runtime.dtype_members().get(value.name)
        if canonical is not value:
            raise ParseError.from_node(match.node, context, f"non-canonical dtype {value.name!r}")
        return value


@dataclass(frozen=True)
class LayoutShapeRule:
    STATEMENT: ClassVar[str] = "A layout must have a valid non-boolean shape."

    def apply(self, value, *, match, context):
        if value is not None and not isinstance(value, runtime.LayoutBase):
            raise ParseError.from_node(match.node, context, "layout did not construct LayoutBase")
        if value is not None and not isinstance(value.shape, tuple):
            raise ParseError.from_node(match.node, context, "layout shape is not a tuple")
        return value


@dataclass(frozen=True)
class LayoutPositionRule:
    STATEMENT: ClassVar[str] = "A layout must be legal for its parser position."

    def apply(self, value, *, match, context):
        if context.role in {"storage", "dtype", "shape"}:
            raise ParseError.from_node(match.node, context, "layout used in a non-layout role")
        return value


@dataclass(frozen=True)
class StorageValueRule:
    STATEMENT: ClassVar[str] = "Storage must resolve to a StorageKind."

    def apply(self, value, *, match, context):
        if not isinstance(value, runtime.StorageKind):
            raise ParseError.from_node(match.node, context, "storage did not construct StorageKind")
        return value


@dataclass(frozen=True)
class TensorPositionRule:
    STATEMENT: ClassVar[str] = "A tensor type's storage must be legal for its dialect and position."

    def apply(self, value, *, match, context):
        if context.role == "storage":
            raise ParseError.from_node(match.node, context, "TensorType used in a storage role")
        allowed = context.values.get("allowed_storage")
        if allowed is not None and value.storage not in allowed:
            rendered = tuple(str(item) for item in allowed)
            raise ParseError.from_node(
                match.node,
                context,
                f"storage {value.storage} is not allowed by hardware context {rendered}",
            )
        return value


@dataclass(frozen=True)
class ShapeDimRule:
    STATEMENT: ClassVar[str] = "A shape dimension must be an integer, DimVar, or expression."

    def apply(self, value, *, match, context):
        value = runtime.normalize_dim(value)
        if isinstance(value, bool) or not isinstance(value, (int, runtime.DimVar, runtime.Expr)):
            raise ParseError.from_node(
                match.node,
                context,
                f"shape dimension must be int, DimVar, or Expr, got {type(value).__name__}",
            )
        return value


@dataclass(frozen=True)
class ShapeTupleRule:
    STATEMENT: ClassVar[str] = "A shape must construct a tuple of dimensions."

    def apply(self, value, *, match, context):
        if not isinstance(value, tuple):
            raise ParseError.from_node(match.node, context, "shape is not a tuple")
        return value


__all__ = [
    "AstChild",
    "AstMatch",
    "AstNodePattern",
    "AstPattern",
    "AstRule",
    "AuthoredInferContext",
    "BINARY_OPERATORS",
    "BindPattern",
    "BranchPattern",
    "CanonicalDTypeRule",
    "CapturePattern",
    "ChildPattern",
    "ChoiceFailure",
    "ChoicePattern",
    "ConditionPattern",
    "ElementPattern",
    "ExternalMeshTopologyRule",
    "FieldPattern",
    "FuncContext",
    "FunctionRole",
    "LayoutPositionRule",
    "LayoutShapeRule",
    "LazyPattern",
    "LexicalScope",
    "LiteralPattern",
    "LoopFrame",
    "MatchContext",
    "MatchFailure",
    "ModuleBuildContext",
    "ModuleContexts",
    "OptionalPattern",
    "DeclarationOrderError",
    "ParseError",
    "PatternFailure",
    "PredicatePattern",
    "ReferencePattern",
    "RegionCaptures",
    "RepeatPattern",
    "SequencePattern",
    "ShapeDimRule",
    "ShapeTupleRule",
    "StorageValueRule",
    "TYPE_INFER_CONTEXT",
    "TensorPositionRule",
    "UNARY_OPERATORS",
    "attach_authored_metadata",
    "authored_source_range",
    "child_slot",
    "constant",
    "consume_module_context",
    "create_module_context",
    "infer_call",
    "is_allocation_callee",
    "module_context_for_frame",
    "parse_node",
    "register_module_context",
    "resolve_mesh_topologies_at",
    "resolve_reference",
    "runtime",
    "slice_size",
    "target_hardware_context",
    "with_declared_topologies",
]


def constant(value):
    if isinstance(value, bool):
        dtype = runtime.DType.bool
    elif isinstance(value, int):
        dtype = runtime.DType.i64
    elif isinstance(value, float):
        dtype = runtime.DType.f32
    else:
        raise TypeError(type(value).__name__)
    return runtime.Constant(
        type=runtime.TensorType.from_scalar(dtype, storage=runtime.StorageKind.UMAT),
        value=value,
    )


def infer_call(operation, args, context):
    placeholder_type = getattr(operation, "type", None)
    if placeholder_type is None and args:
        placeholder_type = args[0].type
    if placeholder_type is None:
        placeholder_type = runtime.TensorType.from_scalar(runtime.DType.f32)
    placeholder = runtime.Call(type=placeholder_type, target=operation, args=tuple(args))
    infer_context = context.lexical_scope.lookup(TYPE_INFER_CONTEXT)
    if not isinstance(infer_context, runtime.TypeInferContext):
        infer_context = runtime.TypeInferContext()
    inferred = runtime.inference_type(placeholder, infer_context, owns_body=True)
    return dataclasses.replace(placeholder, type=inferred)


def slice_size(begin, end, stride, context, node):
    try:
        value = runtime.normalize_dim(
            runtime.slice_size(
                runtime.dim_expr(begin),
                runtime.dim_expr(end),
                runtime.dim_expr(stride),
            )
        )
    except (TypeError, ValueError) as error:
        raise ParseError.from_node(node, context, str(error)) from error
    if isinstance(value, runtime.Constant):
        return value.value
    return value
