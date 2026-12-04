# TileFoundry Spec — core_ir

Defines the shared node algebra — `Module` / `Expr` / `IRMetadata` / `Op` /
`Call` / `Var` / `Constant` / `Tuple` — that both HIR and TIR consume.
`core_ir` is the shared node algebra layer. It is not a standalone IR. HIR and TIR each extend it with their own `Function` container and their own `Op` / `Stmt`
subclasses. The [types](./types.md) spec defines the types that `Expr.type` carries. The [shard](./shard.md) spec defines the distributed layout layer. `Stmt` is not in this spec. It lives only in [tir §1](./tir.md#1-tir-stmt-hierarchy) as a TIR-only base class.

```mermaid
flowchart TB
    Module["<b>Module</b>"]
    Expr["<b>Expr</b>"]
    IRMetadata["<b>IRMetadata</b>"]
    Op["<b>Op</b>"]
    Call["<b>Call</b>"]
    Var["<b>Var</b>"]
    Constant["<b>Constant</b>"]
    Tuple["<b>Tuple</b>"]
    Expr --> Var
    Expr --> Constant
    Expr --> Tuple
    Expr --> Call
    Expr -. metadata .-> IRMetadata
    Call -. target .-> Op
```

`Module.functions` mixes HIR `Function` (an `Expr`) and TIR `PrimFunction`
(a `Stmt`), so the diagram draws no edge from `Module` to `Expr`
([§1](#1-module)).

## 1. `Module`

```python
class Module:
    """Contain one execution domain and its owned module tree.

    Attributes:
        name: attribute; Definition name, independent of instance slot keys.
        functions: attribute; Heterogeneous HIR and TIR function container.
        entry: attribute; Optional public entry-function name.
        children: attribute; Slot keys mapped to a shared Module or a tuple of them.
        target: attribute; Declared hardware target, or None to inherit.
        topologies: attribute; Declared hierarchy, None to inherit, or an empty tuple.
        blackbox: attribute; Whether the Module presents an opaque boundary to autodiff and memory analysis.
        metadata: attribute; Target and compiler-option metadata.
        methods: attribute; Plain Python orchestration methods.
    """

    name: str
    functions: tuple[core.Function | core.PrimFunction, ...]
    entry: str | None = None
    children: dict[str, Module | tuple[Module, ...]] = field(default_factory=dict)
    target: Target | None = None
    topologies: tuple[Topology, ...] | None = None
    blackbox: bool = False
    metadata: dict[str, object] = field(default_factory=dict)
    methods: Mapping[str, object] = field(default_factory=dict)

    @property
    def weights(self) -> Mapping[str, TensorType]: ...
    def resolve_target(self) -> Target: ...
    def effective_topologies(self) -> tuple[Topology, ...]: ...
    def resolve_topology(self, name: str) -> Topology: ...
    def owns(self, function: object, *, derived: bool = False) -> bool: ...
    def load(self, resource) -> "LoadedModule": ...
    def prepare(
        self, raw, out_dir: str, *, device: str = "cpu"
    ) -> None: ...
```

- constraints:
  - the top-level compilation unit (parser output; pass input/output).
    Constructing a `Module` **seals** its functions: each base function and
    its specialization variants are finalized. Variants may be added to a base
    only while authoring, before the base enters a `Module`; adding one after
    sealing is an error ([hir §1.1](./hir.md#11-function)).
  - a `Module` is the execution domain of the functions it owns. The Module, not the functions, declares the `Target` and the ordered `Topology` hierarchy. A Module is a static definition, not an invocation. Owning a `Function`, attaching a child, or declaring a `Target` or hierarchy never begins or counts an invocation. Python-to-HIR entry and HIR-to-HIR device calls are specified in [hir §1.1](./hir.md#11-function).
  - `children` maps instance slot keys to a `Module` (a single slot) or a
    non-empty tuple of `Module`s (an indexed slot). Definitions and function
    bodies remain shared; placing a definition creates no copy and no parent
    backlink ([§1.3](#13-modulelist)).
  - a child MAY declare its own Target. Holding the child does not type its bodies again. A call of a child function gets its type from the callee body. This typing uses the callee's effective Target and the call's own argument types ([hir §1.1](./hir.md#11-function)). The typing writes the caller's `Call.type` and nothing in the child.
  - `owns(function)` MUST use identity. It MUST accept the Module's direct functions and their specialization variants. With `derived=True`, the check MUST also follow a rebuilt function's recorded origin ([hir §2](./hir.md#2-function-specialization-api)). It MUST follow the whole chain, not only the first edge, because a rebuild may itself be rebuilt. Equal copies and same-name functions from another Module MUST remain unowned.

- `parse_module` (see [parser §2](./parser.md#2-syntax-and-rules)) returns a `Module`.
- A bare `@func` / `@prim_func` returns a `Function` / `PrimFunction`; only the
  compile entry (`normalize_to_module`) wraps it in an implicit single-function
  `Module` whose `entry` names that function.
- Same-module calls resolve through the Module's declared prototypes, not Python closures. A call MUST name a prototype declared earlier in the same `@module`. A bare function's body MUST NOT call another function.
- `topologies` is the execution domain's complete ordered hierarchy.
  `with Mesh(("cta",), layout=...)` inside a function body names one of the effective topologies and creates a lexical mesh binding.

**Effective context.** `target` and `topologies` record what a Module
*declares*, not what it resolves to. A visitor carries the effective declarations in its current `valuation.Context`. It does not copy them onto shared definitions or Functions.

- constraints:
  - `topologies = None` declares nothing and inherits the nearest instance declaration. `topologies = ()` declares an explicitly topology-free domain. An explicit tuple replaces the inherited hierarchy whole. It does not extend the hierarchy. A declared tuple MUST NOT repeat a topology name.
  - `resolve_topology(name)` returns the single declared topology with that exact name. It MUST fail when there is none. The failure MUST name the available topologies.
  - `metadata` carries target / compiler-option configuration, never
    semantic topology / mesh information.
  - `blackbox = True` marks the Module as an opaque local boundary: its HIR functions MAY declare `pass` bodies with explicit return annotations, memory analysis charges only its boundary parameter reads and return writes without allocating internal temporaries, `differentiate` skips differentiating inside its entry ([passes §7.4](./passes.md#74-differentiate)), and type checking enforces distributed rank ownership by refusing hidden cross-rank collectives (`all_gather`, `all_reduce`, `reduce_scatter`, or cross-mesh transfers without an explicit outer `Reshard`).
  - A `children` key is the class-body attribute name. `Module.name` remains
    the definition name. Instance resource paths append that key, followed by
    the element index for an indexed slot, e.g. `layers.3.input_norm.w`.
  - A definition may occupy several single slots or occur repeatedly in an
    indexed slot, sharing Functions. One class-body `ModuleList` wrapper
    MUST NOT be bound to two different keys.
    Rebuilding a Module with the same slot key MUST remain valid.
  - Lists and tuples of Modules in a class body MUST be refused with guidance
    to use `ModuleList(definition, N)`.
  - `methods` collects plain Python functions (orchestration methods, e.g.
    `forward` / `init_caches`; collection rule in
    [parser §3](./parser.md#3-implementation-overview)). Function, child and
    method names MUST be disjoint at one Module's own level
    ([§1.1](#11-function-access)).
  - `weights` is a derived property, not a stored field. Each access unions every function's `ConstTensor` params (`Var.is_const`), in (function order, param order). The same name in two functions MUST carry an identical `TensorType`, or the access raises. The IR has no `states` field or persistent-state concept. A tensor that must survive across steps (e.g. a KV cache) is an ordinary `Tensor` param. The caller passes it in and receives it back ([runtime §1.3](./runtime.md#13-runtimedecoratorpy)).

#### Target inheritance

A Module's target declaration belongs to its execution domain and is resolved
by the visitor from the callee declaration or the inherited caller context.

- constraints:
  - `resolve_target()` MUST return the exact instance this Module declared. It MUST NOT reconstruct or replace an equal value. Inherited context belongs to the visitor's `valuation.Context`, not the shared Module.
  - Callee context inheritance and call compatibility follow
    [hir §1.1](./hir.md#11-function).
  - `resolve_target()` on a Module with no declaration MUST be refused. A root Module MUST declare a target, for example with `target=cpu.Target()`. Declaring a Module does not require a target. A shared definition inherits context
    when a visitor enters it through a caller.
  - A Target declaration MUST be a constructed Target instance; a string MUST
    be refused rather than resolved or constructed.

#### Default step

A Module's optional `entry` determines whether it exposes a default execution
step.

- constraints:
  - When `entry` is present, it MUST name a function in `functions`.
    `entry_function()` MUST return that function. `tilefoundry.build(...)` and the emitter MUST start there. Other functions enter the output only when
    reachable from `entry`.
  - When `entry` is omitted (`None`), the Module MUST have no default step.
    `entry_function()` and an unqualified evaluator call MUST be refused. The refusal MUST name the Module's functions and explain that the caller selects one by name. Each function remains reachable by name. A Module that composes children in an orchestration method has no single step to nominate. The caller invokes that host Python method by name and does not select it as an evaluator target.

### 1.1 Function access

A `Module` mirrors the model it describes: a caller reaches a kernel, a child
component, or an orchestration step through the same attribute surface.

Each `name` maps to at most one entry among `Module.functions`,
`Module.children`, and `Module.methods`. The names in these three MUST be disjoint at one Module's own level. Construction raises `ValueError` otherwise. Within `functions`, shape-specialization variants live inside the `Function.variants` of that entry ([hir.md §1.1](./hir.md#11-function)). They are never separate same-name entries.

- constraints:
  - `mod.lookup(name)` returns the function named `name`. It raises unless exactly one function matches. It searches only this Module's own `functions`. It returns the `Function` / `PrimFunction` node itself. A `FunctionRef`
  resolves by [§1.4](#14-function-references).
  - `mod.entry_function()` returns the function named by `entry`.
  - Python attribute access `mod.<name>` resolves, in order, a function, a
  child module, or a method named `<name>`. It MUST raise `AttributeError` when none match or when more than one same-kind entry shares the name. A **function** name resolves to the `Function` / `PrimFunction` node itself, like `lookup`. An HIR `Function` is callable as one
  `interfaces.evaluator.evaluate` step. A `Module` is likewise callable when it declares
  an `entry`, with one argument for every declared parameter. A **child module** name resolves to that child
  `Module` for a non-indexed slot or its tuple of `Module`s for an indexed slot.
  A **method** name
  resolves to the class-body function bound like an instance method
  (`m.forward(...)`). Names beginning with `_` are never functions, modules, or
  methods and resolve by normal attribute rules. A module then reads like the model it mirrors: `decoder.layer0.attention`.

### 1.2 Definition call paths

`tilefoundry.interfaces.valuation.collect_functions(root)` enumerates each declared
function once by identity, in DFS first-instance order. It returns a
`dict[FunctionRef, valuation.Context]`, including HIR Functions and PrimFunctions,
keyed by the root-relative reference ([§1.4](#14-function-references)). The context records the current Module,
function, effective target, and effective topologies. Shared definitions use the first
path for generated names, including indexed segments such as `layers.0.run`.

### 1.3 `ModuleList`

```python
class ModuleList:
    """Declare one instance slot in a class body.

    Attributes:
        elements: attribute; Shared definitions in instance order.
        indexed: attribute; Whether source calls require an element index.
    """

    elements: tuple[Module | type[runtime.Module], ...]
    indexed: bool

    def __init__(self, definition, count=MISSING): ...
```

- constraints:
  - A `ModuleList` is the class-body spelling of a slot, not an `Expr`;
    `@module` stores its definition or tuple of definitions in `children`.
    Its elements MUST be non-empty. Semantic
    Module slots MUST contain only Module definitions. Runtime twin
    declarations use runtime.Module subclasses through the same list surface
    ([runtime §1.3](./runtime.md#13-runtimedecoratorpy)).
    A supplied count MUST be a positive integer, excluding bool.
    One Module without a count creates a non-indexed slot; a count or a tuple
    creates an indexed slot, preserving element order and repeated references.
  - Construction and attachment MUST NOT resolve element entries. A container
    without an entry MAY occupy a slot. Calling a container without an entry
    MUST report the usual no-entry error.
  - A constant index MUST be in `[0, N)`, not wrapped. A variable index MUST be an integer
    scalar and all elements MUST reference the same definition by identity.
  - A single slot MUST NOT be indexed; an indexed slot MUST NOT be called
    without an index. HIR calls only the instance entry, not other methods.

### 1.4 Function references

```python
class FunctionRef(Expr):
    """Name a callee by its slot path and function name.

    Attributes:
        path: attribute; Child slot path from the caller's Module.
        name: attribute; Function name in the reached Module; None names its entry.
    """

    path: tuple[str | int | None, ...] = ()
    name: str | None = None
```

- constraints:
  - It is the one leaf that names a callee: HIR `Call.target`
    ([§2.1](#21-call)), TIR `Evaluate.callable` and the TIR `Launch` callee
    ([tir §2.1](./tir.md#21-functionref)). It holds names only: no Module, no
    callee object and no type (`type` is always `None`).
  - `path` is relative to the caller's Module; an empty path stays in it. A
    `str` segment enters a child slot. An `int` segment selects one instance. A `None` segment marks a run-time index. The call gives that index as a leading operand. The parser builds the path from the authored slot names and subscripts, left to right. It folds an integer scalar constant subscript into an `int` segment. Index rules are in [§1.3](#13-modulelist).
  - `name` is the canonical `name` of a function in the reached Module; `None`
    names that Module's entry. It names a prototype, never a variant: dispatch
    picks the variant.
  - `core.resolve(scope, ref)` is the only resolver; verify, the evaluator and
    codegen use it from the current context's Module `scope`, so rebuilt module
    trees remain authoritative. Each `str` segment MUST select a child slot. `name` MUST select exactly one function in the reached Module. Resolution MUST NOT search descendants by an unqualified name.
    Failures MUST include the complete path; same-named functions in different
    child modules are distinct functions.
  - `qualified_name` is the dotted spelling (`layers.0.run`, `*` for a
    run-time index) that C symbols and runtime names use; DSL printing is owned
    by [inspection](./inspection.md).

## 2. `Expr`

```python
class IRMetadata:
    """Describe one immutable expression annotation."""


    def resolve(self, ctx) -> IRMetadata: ...

class BindingMetadata(IRMetadata):
    """Describe an authored SSA binding name.

    Attributes:
        name: attribute; Authored binding name.
    """

    name: str

class SourceSpanMetadata(IRMetadata):
    """Describe an authored source range.

    Attributes:
        file: attribute; Source file.
        line: attribute; Starting line.
        column: attribute; Starting column.
        end_line: attribute; Optional ending line.
        end_column: attribute; Optional ending column.
    """

    file: str
    line: int
    column: int
    end_line: int | None = None
    end_column: int | None = None
```

- constraints:
  - the immutable base of every typed annotation stored on an `Expr`: typed
    fields and an optional `resolve(ctx)` interpretation. The default returns
    the same record. Analysis supplies the context; environment-dependent
    records use that context's bound Scope. Core MUST NOT import analysis to
    interpret metadata. Text and JSON rendering belong to inspection ([inspection §2.8](./inspection.md#28-record-comment-forms)). A record MUST NOT carry a rendering, a key name, or a family name of its own.
  - `BindingMetadata` is the authored SSA label. The parser maps explicit DSL
    `loc=` syntax and inferred assignment names to this metadata; there is no
    parallel `Expr.loc` field.
  - `SourceSpanMetadata` records the parser source range before type inference.
    Its file, line, and start column identify the physical authored file position;
    the start column is one-based. `end_column`, when present, is the physical
    source-file offset using Python AST's exclusive-end convention.
  - `RangeMetadata(lo, hi)` (in `ir/expr/metadata.py`) records conservative
    half-open value bounds `[lo, hi)`; type inference attaches it.

```python
class Expr:
    """Provide the mutable base for every typed expression.

    Attributes:
        type: attribute; Expression type.
        metadata: attribute; Typed expression annotations.
    """

    type: Type
    metadata: tuple[IRMetadata, ...] = ()
```

- constraints:
  - base of every expression node; concrete subclasses are dialect-owned, not
    introduced per Op (value-producing Ops appear as `Call` nodes).
  - `type` and `metadata` may be updated by the authorised typing and analysis
    passes; expression equality remains structural and metadata is excluded.
  - `metadata` contains only `IRMetadata` values. It contains at most one value of each exact concrete metadata class. Invalid entries or duplicate classes raise `VerifyError`. The error includes `SourceSpanMetadata` or `BindingMetadata` context when it is available.
  - `metadata` MUST NOT participate in expression equality, hashing, or repr.

```python
def get_metadata(expr: "Expr", cls: type[T], *, ctx=None) -> T | None: ...
def remove_metadata(expr: "Expr", cls: type[IRMetadata]) -> "Expr": ...
def binding_name(expr: "Expr") -> str | None: ...
def describe_value(expr: "Expr") -> str: ...
def diagnostic_location(expr: "Expr") -> str | None: ...
def span_text(expr: "Expr", *, column: bool = True, short: bool = False) -> str | None: ...
def source_metadata(expr: "Expr") -> tuple[IRMetadata, ...]: ...

class Annotated:
    def attach_metadata(self, value: IRMetadata) -> None: ...
    def detach_metadata(self, cls: type[IRMetadata]) -> None: ...
```

`Expr` and `PrimFunction` inherit `Annotated`.

- constraints:
  - `get_metadata` and `remove_metadata` match an exact concrete class, not
    subclasses, and never mutate the input expression.
  - `get_metadata` returns the unique matching definition record or `None`. With
    `ctx`, it returns `record.resolve(ctx)`; context-independent records return
    themselves. Resolving MUST NOT mutate the shared definition record.
  - `remove_metadata` returns a copy without the matching value; when the class
    is absent it returns the input expression unchanged.
  - `Annotated.attach_metadata` and `Annotated.detach_metadata` perform those exact-class updates
    in place for passes that annotate the caller's IR. Attaching replaces any
    existing value and appends the new value after the retained metadata.
  - `binding_name` returns the authored SSA label. `span_text` writes the
    source span as `file:line:column`, without the column when `column` is
    false and with the file's base name when `short`. `diagnostic_location`
    prefers that span and falls back to that label. `source_metadata`
    copies only binding/span metadata when a compiler pass synthesizes a
    replacement expression.
  - `describe_value` returns one diagnostic line with the source span when
    present, the binding name or `<unnamed>`, and the Call target or Expr class.

`Expr` always carries a `type`: `TensorType` / `TupleType`, with `TupleType.Void` for no result
([types §2](./types.md#2-tensortype) / [types §4](./types.md#4-dim--symbolic-shape-dimensions)
/ [types §6](./types.md#6-void-result)). A multi-output Op produces a single `Call` whose `type` is `TupleType`. Consumers project one field through the
`tuple_get_item` Op (a regular registered Op, not an `Expr` subclass).

Dialect specs own the dialect-specific `Expr` subclasses, not this spec. HIR owns `Function`, `LoopRegion`, and `MeshRegion` ([hir §1](./hir.md#1-hir-expr-constructs)). TIR owns its TIR-specific `Expr` constructs ([tir](./tir.md)). The similarly-shaped TIR statement keeps the name `MeshScope` ([tir §1.2](./tir.md#12-structural-stmts-ircore)). It binds a `Var` over a `Sequential` body. `MeshRegion` folds a region into one value.

### 2.1 `Call`

```python
class Call(Expr):
    """Represent an Op invocation.

    Attributes:
        target: attribute; Op, or FunctionRef naming the called function.
        args: attribute; Input expressions in parameter order.
    """

    target: Op | FunctionRef
    args: tuple[Expr, ...]
```

- constraints:
  - A `FunctionRef` target ([§1.4](#14-function-references)) takes its run-time
    indices (`ref.indices(args)`), one per `None` segment, first; the rest
    (`ref.arguments(args)`) bind the callee's parameters.
  - A named reference supplies every parameter in the current instance: the
    direct call `helper(x)` is `FunctionRef((), "helper")`. An instance entry
    call (`name` is `None`) supplies only the entry's non-ConstTensor
    parameters. Implicit constants come from that instance's resource path.
    `child(x)` is `FunctionRef(("child",), None)`. `layers[2](x)` is
    `FunctionRef(("layers", 2), None)`. `layers[i](x)` is
    `FunctionRef(("layers", None), None)` with `i` as the first operand.
  - Generic traversal visits `args` only; it MUST NOT traverse the definitions
    a `FunctionRef` names.
  - a value-form `Call` has a result type other than `TupleType.Void`. TIR anchors it with `LetStmt`.
    A Stmt-position effect invocation is `Evaluate(op, args)`.
  - A `Call` MUST NOT appear as a top-level Stmt directly.
  - Normally, `len(args)` MUST equal the number of `kind="input"` ParamDefs on
    `target`. A sole input annotated `Tuple[T]` describes a variadic sequence,
    and every flattened argument corresponds to that ParamDef.
  - Each argument MUST satisfy its corresponding input ParamDef's pattern /
    typeinfer rule.

### 2.2 `Var` / `Constant` / `Tuple`

```python
class Var(Expr):
    """Represent a named value.

    Attributes:
        name: attribute; Value name.
        type: attribute; Declaration-side type.
        is_const: attribute; Whether this is an external constant parameter.
    """

    name: str
    type: Type
    is_const: bool = False

class Constant(Expr):
    """Represent a literal value.

    Attributes:
        value: attribute; Literal payload.
    """

    value: object

class Tuple(Expr):
    """Represent a value-level aggregate.

    Attributes:
        elements: attribute; Aggregate elements in field order.
    """

    elements: tuple[Expr, ...]
```

- constraints:
  - `Tuple` is an `Expr` in the IR graph, distinct from the `TupleType` it carries.
  - `Var.is_const` MUST be preserved for HIR function parameters. It MUST mark an external constant tensor parameter. It MUST NOT embed a tensor payload or change the parameter's `TensorType`.

### 2.3 `Op`

`Op` is a value class (it describes an op's signature and attributes)
— not an `Expr` subclass. A `Call` carries an `Op` instance in its
`target` field. The custom-op mechanism is declared here: parameters are
`ParamDef` class attributes discovered through reflection, and a class is
registered with `@register_op`.

```python
class ParameterInfo:
    """Describe the public reflection view of one Op parameter.

    Attributes:
        name: attribute; Declared parameter name.
        kind: attribute; Whether the parameter is an input or attribute.
        type: attribute; Declared Python annotation.
    """

    name: str
    kind: Literal["input", "attribute"]
    type: object


class Op:
    """Describe an operation signature and its attribute values."""

    def __init__(self, **attrs): ...


def parameters_of(cls: type) -> list[ParameterInfo]: ...
```

- constraints:
  - most Ops are pure.
  - resource-introducing Ops (e.g. `tir.memory.AllocTensor`) with
    positional-identity requirements MUST be anchored by a `LetStmt`
    (see [tir §2.3](./tir.md#23-tir-ops)).

```python
class MemoryEffect(Flag):
    READ = auto()
    WRITE = auto()


class ParamDef:
    """Declare one Op input or attribute.

    Attributes:
        kind: attribute; Whether the parameter is an input or attribute.
        annotation: attribute; Python value-family annotation.
        pattern: attribute; Optional input-type predicate.
        optional: attribute; Whether None is accepted.
        default: attribute; Call-site default or the required-value sentinel.
        effect: attribute; Declared storage effect, or None when undeclared.
    """

    kind: Literal["input", "attribute"]
    annotation: type = field(default=object)
    pattern: Pattern | None = None
    optional: bool = False
    default: Any = MISSING
    effect: MemoryEffect | None = None
```

- constraints:
  - a single Op parameter descriptor; the order of input-kind ParamDefs fixes `Call.args` position.
  - `MemoryEffect` is a `Flag` with `READ` and `WRITE`; an input may declare
    either or both. `None` means undeclared, while the zero flag is invalid.
    Attributes cannot carry a memory effect.

Registration assigns one owner to each `(dialect, namespace, name)` in the
DSL tree. Documentation category is independent of the namespace path.

```python
def register_op(
    cls: type | None = None,
    *,
    dialect: str,
    category: str,
    namespace: str = "",
    name: str | None = None,
    aliases: Mapping[str, Mapping[str, Any]] | None = None,
) -> Any:
    """Expose an operation at a unique dialect namespace and name."""
    ...


def register_type(*, dialect: str, namespace: str) -> Callable[[type], type]:
    """Expose a declaration type without attaching operation metadata."""
    ...
```

- constraints:
  - `register_op` MUST require explicit `dialect` and `category`. A module path MUST NOT supply either. `namespace` is a dot-separated path, empty at the dialect root. An omitted `name` uses the lowercase class name. The schema MUST retain the namespace path. Printers MUST emit the full dialect, namespace and name, so the printed call resolves to that record.
  - `register_type` MUST place the class under its exact class name without
    building an `OpSchema`.
  - A duplicate key or a record/namespace collision MUST raise `ValueError`
    naming the existing owner. Each key MUST have exactly one record.

Example:

```python
# example
@register_op(dialect="tf", category="math")
class Binary(Op):
    lhs  = ParamDef(kind="input", pattern=is_ranked_tensor())
    rhs  = ParamDef(kind="input", pattern=is_ranked_tensor())
    kind = ParamDef(kind="attribute", annotation=BinaryKind)

@register_op(dialect="tf", category="tensor")
class ReduceSum(Op):
    input    = ParamDef(kind="input", pattern=is_ranked_tensor())
    axis     = ParamDef(kind="attribute", annotation=int)
    keepdims = ParamDef(kind="attribute", annotation=bool, default=False)
```

**Instantiation**:

- An Op with no `kind="attribute"` parameter returns the same
  singleton from each `Op()` call.
- An Op with attributes (e.g. `Binary`, `ReduceSum`) carries the
  attribute values on the instance: `Binary(kind=BinaryKind.ADD)` /
  `ReduceSum(axis=1, keepdims=True)`.

#### Surface aliases (`register_op(..., aliases=...)`)

Aliases are declared together with their canonical operation:

```python
@register_op(dialect="tf", category="math", namespace="", name="binary",
             aliases={"add": {"kind": BinaryKind.ADD}})
class Binary(Op):
    lhs = ParamDef(kind="input")
    rhs = ParamDef(kind="input")
    kind = ParamDef(kind="attribute", annotation=BinaryKind)
```

Each alias inherits the canonical dialect, namespace
and category, and fixes declared attribute values. Its signature reuses the
canonical ParamDefs except for fixed attributes. The builder accepts remaining
attributes only and MUST reject attempts to override fixed attributes.
Alias schemas have `op_class=None`, `alias_of` equal to the canonical class and
`fixed_attrs` recording the bindings. The class keeps its canonical schema, which `schema_of` returns.
Canonical and alias registration is atomic: any collision or invalid binding
MUST leave the registry unchanged.

`get_registered_name(value)` in `ir.expr.register` is the sole
registered-name formatter for operations and exported declaration types. A registered
class returns its canonical identity. An instance selects the first alias whose
fixed attributes match its own parameters, in declaration order, and otherwise
returns its class's canonical identity. Callers do not supply an attribute map. Unregistered classes, including
unregistered subclasses of registered classes, MUST raise `ValueError`.
Registered enum members print as their registered type name plus member name.

#### Input position and form

The order of `kind="input"` ParamDefs determines `Call.args`
position: `call.args[i]` corresponds to the `i`-th input ParamDef
from `parameters_of(type(op))`.

An Op is **value-form** when its `Call` produces an observable
result the IR consumes — `Call.type` is then `TensorType` or
`TupleType`. An Op is **effect-form** when it performs an in-place
effect (e.g. `tir.memory.Copy`) and produces no readable value (`TupleType.Void`, [types §6](./types.md#6-void-result)). In Stmt position, an effect-form Op appears as `Evaluate(op, args)`
([tir §1.4](./tir.md#14-evaluate)).

### 2.4 `Printable` and `PrinterBase`

```python
class PrinterBase(ABC):
    """A printer: the one entry that writes a value as source text."""

    @abstractmethod
    def print(self, value, ctx=None, indent: str = "") -> str: ...

class Printable(ABC):
    """A value that writes itself, handing the values it holds to *printer*."""

    @abstractmethod
    def print(self, printer: PrinterBase, ctx=None) -> str: ...
```

- constraints:
  - Both live in `ir/core/inspection.py` and import no printer. An IR value can print itself without an `ir` to `inspection` dependency. A concrete printer depends on these interfaces, not on the value's class.
  - `PrinterBase.print` is a printer's one public entry. A printer hands a
    `Printable` itself and the caller's `ctx`; it does not recognise a value by
    a method name it happens to have.
  - `Printable.print` writes the value and prints every value it holds with
    `printer.print(value, ctx)`, so imports and names land in the caller's
    context.

## 3. `Pattern`

`pattern.Pattern` is the reusable predicate carrier shared by parser dispatch
and specialization dispatch. The package `tilefoundry.ir.pattern` is reached
only as a namespace: `from tilefoundry.ir import pattern`, then
`pattern.Range(...)`, `pattern.Wildcard("n")`, `pattern.Matcher()`.

```python
class Pattern:
    """Carry a reusable dispatch predicate."""

    def match(self, subject, captures=None) -> Match | None: ...
```

- constraints:
  - a successful match returns a truthy `Match` carrying named captures;
    failure is `None`.

The implementation is split by responsibility under `ir/pattern/`:

- `pattern.py` defines the composable classes `pattern.Or`, `pattern.And`,
  `pattern.Sequence`, `pattern.Switch`, `pattern.Range`, `pattern.Layout`,
  `pattern.Swizzle`, `pattern.ComposedLayout`, `pattern.Mesh`,
  `pattern.ShardLayout`, `pattern.Tensor`, `pattern.Wildcard` and
  `pattern.Star`. It also defines the computed-condition base `pattern.Predicate`, the integer `pattern.Term` expressions, and the Boolean `pattern.Formula` predicates written over named bindings.
- `predicates.py` defines the named layout predicates `pattern.Forward`,
  `pattern.Injective`, `pattern.WholeVectors`, `pattern.Strided`,
  `pattern.BoxDims` and `pattern.TensorMap`, and the tensor predicate
  `pattern.Ranked`. It also owns the `pattern.is_ranked_tensor(**fields)` and
  `pattern.is_scalar_tensor(**fields)` factories.
- `solve.py` evaluates and solves formulas against bindings, returning
  `pattern.UNKNOWN` where the solver cannot decide.
- `match.py` owns the `Pattern` base, the public `pattern.Matcher` and structural
  `Refusal` evidence.
  An unstated (`None`) pattern field admits any value. Pattern nodes carry data
  only; declaration text and refusal text belong to inspection
  ([inspection §2.9](./inspection.md#29-pattern-declaration-reports)).
- `constraint.py` owns cross-operand `Constraint`, `DistinctConstraint`,
  `SameConstraint`, and `SameModesConstraint` values.
- `utils.py` owns specialization naming, dimension lookup, and the shared
  execution-mesh and variant helpers.

`Pattern.match(subject, captures=None)` is the public facade. It creates one `pattern.Matcher` for that match. The matcher dispatches along the pattern class's MRO. It owns the bindings, matched-node memo, deferred predicates, and branch rollback. Nested patterns stay in that matcher instead of creating their own
capture dictionaries. Effect-Op verification reuses one matcher across all
operands of a call, so later operands see bindings established by earlier ones.

An unnamed `pattern.Wildcard()` admits any value. A named
`pattern.Wildcard(name)` also binds that value; every occurrence of the same
name must match the same value. Named wildcards form integer `Term`
expressions with `+`, `-`, `*`, `//`, and `%`; comparisons form a `Formula`,
and `&`, `|`, and `~` combine formulas. `In`, `Table`, `Bits`, `ForAll`,
`Sum`, and `Count` cover membership, lookup, dtype width, and tuple captures.
Python truth testing and chained comparisons are rejected. Callers must use the formula operators, not `and`, `or`, or Python `in`.

`Predicate.holds(subject, bindings)` returns true, false, or `None` when names
needed by the predicate remain unbound. Ground formulas are evaluated at the
pattern node that owns them, so a failed formula can reject an alternative.
Only unresolved formulas are deferred; after structural matching they are
compiled into one OR-Tools CP-SAT model. An infeasible model is a mismatch,
while an `UNKNOWN` solver result remains explicitly unknown rather than being
reported as false. A refusal records the failed pattern, its subject,
and a snapshot of the bindings; inspection decides how to render that
evidence. `pattern.Tensor` matches fields in the order dtype, storage, shape,
then layout. When an unbound `pattern.Switch` rejects every branch, the refusal
records that switch itself rather than a failed pattern inside one branch.
Structural refusals render the subject and pattern; predicate refusals render
the predicate that actually failed, including the false conjunct of a formula.
The hand-written predicates in
`predicates.py` read the layout itself, including its coalesced runs and
algebraic properties; `Formula` predicates instead read names bound by
structural patterns.

`pattern.Layout` optionally matches a bare `Layout`'s nested `shape` and
`strides`, then applies its tuple of predicates. `pattern.ComposedLayout`,
`pattern.ShardLayout`, and `pattern.Tensor` likewise apply their own predicate
tuples after their structural fields match. Omitting both layout structural
fields leaves the structure unconstrained and lets predicates read through
supported composed or sharded forms. `Forward()` and `Injective()` express the
corresponding computed properties; they are not implicit.
When both structural fields are present, they are matched as paired CuTe modes
while preserving their authored nesting. A `pattern.Star(p)` in the same
position of both fields consumes zero or more modes and applies `p` to every consumed mode. Each tuple may contain at most one star. Bindings below a star
are tuples, and a name may not occur both below and outside a star.
`pattern.Layout.from_layout(layout, ...)` constructs the exact bare or composed
pattern for an authored layout, preserving its nested structure and the
explicitly supplied predicate table. `Forward(per_mode=True)` and
`Injective(per_mode=True)` check each top-level mode independently.
`ComposedLayout(None, 0, L)` and `L` are equivalent for both `pattern.Layout`
and `pattern.ComposedLayout`: a bare layout supplies an identity inner and zero
offset to a composed pattern. An omitted `pattern.ComposedLayout.inner` remains
unconstrained and therefore admits any inner, including a swizzle. To require
no swizzle, state `pattern.Swizzle(0, 4, 3)`; its zero-bit variant also matches
an identity (`None`) inner. The three swizzle fields may themselves be
patterns.
`pattern.Mesh` rejects any supplied layout predicate that exposes
`per_mode=False`. An empty predicate table is allowed. It never changes the supplied pattern
implicitly. Predicates on a surrounding `pattern.ComposedLayout` instead
check the whole matched layout. Execution-mesh declarations may admit leading
modes with `pattern.Star`; operand mesh declarations keep their exact mesh axis
structure because shard attrs refer to those mesh axes.
A wildcard in `pattern.Mesh.topologies` selects the innermost execution topology and binds its one-name tuple. Reusing that wildcard in an operand mesh requires the same topology. Valid topology names and extents come from the module's Target
Facts, as specified in [target §11](./target.md#11-target-facts-projection).
`pattern.ShardLayout` names the same `layout`, `attrs`, and `mesh` fields as
`ShardLayout`: `layout` and `mesh` are nested patterns, while `attrs` remains
an exact structural value. Its mesh pattern may use the bare/composed identity
equivalence above when stating sliced forms.

Two consumer surfaces:

- **Parser dispatch** — `ParamDef.pattern` ([§2.3](#23-op)) is matched against an
  argument's `Expr.type` during parameter checking. Subclasses used:
  `pattern.Tensor(shape?, dtype?, storage?, layout?)` (any rank), and
  `pattern.And(parts)` (conjunction). Two factories construct convenience patterns. `is_scalar_tensor(**fields)` returns `pattern.Tensor(shape=(), **fields)` for rank-0 tensors. `is_ranked_tensor(**fields)` returns a `pattern.Tensor` with a `Ranked` predicate. That pattern MUST reject rank-0.
  A tensor rank is stated by giving `shape` that many positions; wildcard
  positions constrain only the sequence length. An omitted shape admits any
  rank. During selection, `umat` satisfies any concrete storage requirement
  because its storage is undecided; lowering MUST materialize it before TIR.
  During effect-Op verification, input patterns match in `ParamDef` order against
  one shared capture environment. A later operand can therefore require a value
  captured by an earlier operand.
- **Specialization dispatch** — patterns appearing in
  `core.Function.specializations` ([hir.md §1.1](./hir.md#11-function))
  and `core.PrimFunction.specializations` describe which runtime
  shape range a variant covers. The HIR→TIR lowering inspects each
  pattern's fields directly; it does not call `match`.

### 3.1 `Range`

```python
class Range(Pattern):
    """Match a closed integer range, optionally naming a dimension.

    Attributes:
        dim_var: attribute; Specialization dimension name, or empty otherwise.
        lo: attribute; Optional inclusive lower bound.
        hi: attribute; Optional inclusive upper bound.
    """

    dim_var: str = ""
    lo: int | None = None
    hi: int | None = None
```

- constraints:
  - At least one of `lo` and `hi` MUST be stated. Each stated bound MUST be a
    plain `int` (`bool` is rejected), and two stated bounds MUST satisfy
    `lo <= hi`. `pattern.Range(lo=k)` and `pattern.Range(hi=k)` are one-sided.
  - A specialization states both bounds and a non-empty `dim_var`: the name
    of the `DimVar` the range applies to. The lowering resolves it to a runtime
    `ShapeOf(param, axis)` by walking the enclosing function signature.
  - A two-sided interval is closed `[lo, hi]`; a single-point range is `[k, k]`.
  - `match(value)` succeeds for an `int` value `v` iff every stated bound
    admits it. The `dim_var` field does not participate in `match`.
  - The pattern references a `DimVar` by name only. The envelope of
    the named dim lives on the `DimVar(name, lo, hi)` itself (see
    [types.md §4](./types.md#4-dim--symbolic-shape-dimensions)); the
    `pattern.Range` carries the per-variant sub-range. Envelope
    containment (`pattern ⊆ DimVar envelope`) is checked in
    signature context — by the `@tilefoundry.func` validator and the
    HIR→TIR lowering — not by `pattern.Range.__post_init__`.

## 4. Shared operation kinds

```python
class BinaryKind(enum.Enum):
    """Enumerate pointwise binary operation kinds shared by HIR and TIR."""

    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    FLOOR_DIV = "floor_div"
    MOD = "mod"
    MIN = "min"
    MAX = "max"
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"
    AND = "and"
    OR = "or"


class UnaryKind(enum.Enum):
    """Enumerate pointwise unary operation kinds shared by HIR and TIR."""

    NEG = "neg"
    ABS = "abs"
    RSQRT = "rsqrt"
    CAST = "cast"
    NOT = "not"
    RELU = "relu"
    SQUARE = "square"
    EXP = "exp"
    LOG = "log"
    CEIL = "ceil"
    ROUND = "round"
    EXP2 = "exp2"
    LOG2 = "log2"


class ReduceKind(enum.Enum):
    """Enumerate reduction operation kinds shared by HIR and TIR."""

    MEAN = "mean"
    SUM = "sum"
    ABS_MAX = "abs_max"
    MAX = "max"
    MIN = "min"


class PoolKind(enum.Enum):
    """Enumerate window pooling kinds shared by HIR and TIR."""

    MAX = "max"
    AVG = "avg"
```

- constraints:
  - These enums MUST be the single shared kind vocabulary carried by HIR and TIR generic operations. Lowering MUST preserve a kind without remapping it.
  - The member names and string values above are the complete built-in sets.
