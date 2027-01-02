# TileFoundry Spec — tir (`@prim_func` imperative IR)

TIR is the imperative target IR. A `@tilefoundry.prim_func` body parses
into TIR. TIR has no value return; effect-form Ops carry
the work, structural Stmts carry control flow.

- **Container**: `core.PrimFunction(name, params, body, output_count, target)`.
  `body` is a `Sequential`; the function returns no value.
- **Stmt tree**: function bodies are nested Stmts only. Exprs appear
  inside Stmt fields (e.g. `LetStmt.value`, `For.start`).
- **Effect Ops** (`Copy`, `Fill`, `Cast`, `ReLU`, `Reduce`, ...)
  are Ops registered with `@register_op`; in Stmt position they are invoked as
  `Evaluate(op, args)` ([§1.4](#14-evaluate)).
- **Allocation** is a structural `Allocate(var)` statement that declares
  tensor storage ([§1.2](#12-structural-stmts-ircore)).
- **Value Ops** (`Span`, `PtrOf`, `TensorView`)
  are anchored by `LetStmt` so their result `Var` has stable
  identity. `PtrOf` and `TensorView` may also nest in the pointer of a
  `TensorView` ([§1.3](#13-primfunction)).
- **No HIR Ops** reach TIR. A program is TIR before the pass pipeline
  ([passes](./passes.md)) reads it.

## 1. TIR Stmt hierarchy

### 1.1 `Stmt`

```python
class Stmt:
    """Provide the abstract base for every TIR statement.

    Attributes:
        loc: attribute; Optional non-semantic debug location.
    """

    loc: str | None = None
```

- constraints:
  - the abstract base of every TIR Stmt subclass; HIR has no `Stmt`.

```mermaid
flowchart TB
    Stmt["<b>Stmt</b>"]
    Sequential["<b>Sequential</b> (Stmt)"]
    Allocate["<b>Allocate</b> (Stmt)"]
    CtrlStmts["<b>control-flow stmts</b><br/>For / While / If / MeshScope / LetStmt / Return"]
    PrimFunction["<b>PrimFunction</b> (Stmt)"]
    EvaluateStmt["<b>Evaluate</b> (Stmt)<br/>invokes an Op or function symbol"]

    Stmt --> Sequential
    Stmt --> Allocate
    Stmt --> CtrlStmts
    Stmt --> PrimFunction
    Stmt --> EvaluateStmt
```

### 1.2 Structural Stmts (`ir.core`)

```python
class Sequential(Stmt):
    """Contain a statement sequence.

    Attributes:
        body: attribute; Statements in execution order.
    """

    body: tuple[Stmt, ...]

class Allocate(Stmt):
    """Declare storage for a tensor variable."""

    var: Var

class LetStmt(Stmt):
    """Bind a variable for the following statements of its enclosing Sequential.

    Attributes:
        var: attribute; Bound variable.
        value: attribute; Bound expression.
    """

    var: Var
    value: Expr

class For(Stmt):
    """Represent a counted loop.

    Attributes:
        induction_var: attribute; Loop variable.
        start: attribute; Initial value.
        stop: attribute; Exclusive bound.
        step: attribute; Increment.
        body: attribute; Loop body.
    """

    induction_var: Var
    start: Expr
    stop: Expr
    step: Expr
    body: Sequential

class While(Stmt):
    """Represent a conditional loop.

    Attributes:
        cond: attribute; Loop condition.
        body: attribute; Loop body.
    """

    cond: Expr
    body: Sequential

class If(Stmt):
    """Represent conditional control flow.

    Attributes:
        cond: attribute; Branch condition.
        then_body: attribute; Taken body.
        else_body: attribute; Untaken body.
    """

    cond: Expr
    then_body: Sequential
    else_body: Sequential

class MeshScope(Stmt):
    """Scope a mesh binding over a body.

    Attributes:
        mesh: attribute; Compile-time mesh.
        binding: attribute; Lexical mesh binding.
        body: attribute; Scoped statements.
    """

    mesh: Mesh
    binding: Var
    body: Sequential

class Return(Stmt):
    """Terminate a value-less primitive function."""
```

- constraints:
  - the structural (control-flow / binding) Stmt family; bodies are `Sequential`.
  - `MeshScope.mesh` carries the `Mesh` object; the `binding` `Var` scopes it
    inside `body`. When the function's target supplies topology facts, every
    topology in the mesh MUST be named in those facts.
  - `For` runs its body for each index from `start` by `step` while the index is
    below `stop`. `step` MUST be at least 1. Type inference rejects a known step below 1, also in a loop that runs no round. Any other step
    below 1 in a loop that is reached is an error that generated code does not
    check.

`Allocate.var.type` gives the shape, element type, layout, and storage.
The authored form is `x = T.alloc_tensor(tensor_type=Tensor[...])` and the
tensor type may also be positional. The call spelling is valid only as the
whole right-hand side of an assignment to one name. Canonical printing uses
`tensor_type=`. The variable is a binding site and traversal has no children
or expression fields for the statement.

### 1.3 `PrimFunction`

```python
class PrimFunction(Stmt):
    """Contain one effect-only TIR function.

    Attributes:
        name: attribute; Function name.
        params: attribute; Parameters, with trailing outputs.
        body: attribute; Function body.
        output_count: attribute; Number of trailing output parameters.
        target: attribute; Compilation target for this function.
        specializations: attribute; Shape patterns a variant is specialized for.
        variants: attribute; Specialization variants of this base function.
        source_file: attribute; Absolute path of the C++ file that holds the body.
        metadata: attribute; Non-semantic function-level analysis records.
        sealed: attribute; Whether `add_variant` is closed; excluded from equality.
        display_name: attribute; Optional display label; excluded from equality.
    """

    name: str
    params: tuple[Var, ...]
    body: Sequential
    output_count: int = 1
    target: Target = field(default_factory=cpu.Target)
    specializations: tuple[pattern.Pattern, ...] = ()
    variants: tuple[PrimFunction, ...] = ()
    source_file: str | None = None
    metadata: tuple[IRMetadata, ...] = ()
    sealed: bool = False
    display_name: str | None = None
```

The DSL spelling `prim_func(output_count=N)` records the trailing output tensor
parameters, omitting opaque object parameters; omitting it means one output.
`prim_func(source_file="f.cuh")` takes the body from a C++ function template that has
the name of the function. The path is relative to the Python file.

- constraints:
  - itself a `Stmt`, not a separate top-level node; returns no value.
  - `add_variant` MUST raise `RuntimeError` once `sealed`. Each variant carries
    exactly one `pattern.Range` in `specializations`. Its dimension variable
    MUST be derivable from the base parameters. `inference_type` checks
    each variant with the rules below.
  - A function with `source_file` MUST have the DSL body `...`, an empty `body`, and no
    variants. The C++ function receives the parameters in order, each as its typed tensor
    view. A host can launch the function, and a kernel can call it.

`typeinfer.inference_type(fn, ctx=None)` checks the body (`ctx` is the
`TypeInferContext` of the Module declaring `fn`; without it no reference is
resolved and an `Evaluate(FunctionRef)` is rejected):

- **Fresh `Var` identity**. The same `Var` object MUST NOT be bound
  by more than one `Allocate` / `LetStmt` / `For` / `MeshScope` across the
  function. Parameters seed the bound set.
- **Lexical uses**. A `Var` MUST be visible in the scope that binds it. Let
  values and loop bounds are checked before their binders enter scope. A
  variable declared by `Allocate` or `LetStmt` is visible from the next statement
  to the end of its enclosing `Sequential`; branch, loop, and mesh bindings do
  not escape.
  Every variant uses its own parameters.
  Expression fields, including intrinsic statements and Return, MUST contain
  IR nodes; lowering recipes are rejected. Op and FunctionRef callables are
  permitted.
- **`LetStmt` typing**. `LetStmt.var.type` MUST equal the typeinfer
  of `LetStmt.value`. The value MUST NOT be a `Var` with `TensorType`
  whose storage is other than `umat`.
- **`Allocate` typing**. `Allocate.var.type` MUST be a `TensorType` with
  concrete storage other than `umat`.
- **Bound values**. A rank-one or higher tensor, a memory view, a tuple, or an
  opaque object MUST be a `Var` or `Constant` when it appears as an `Evaluate` argument, a `Tuple`
  element, the tuple selected by `TupleGetItem`, or the result of
  `TupleGetItem` used as another Op's argument. Scalar arithmetic may nest.
  Coordinate tuples and pointers may nest in Ops such as `PtrOf`, `TensorView`
  and `Slice` ([§2.3](#23-tir-ops)).
- **`MeshScope` mesh in scope**. Any embedded `ShardLayout` MUST
  reference one of three meshes. The first is a mesh on the active TIR `MeshScope` traversal cache.
  The second is the composition of consecutive meshes of that stack. Either
  can be projected onto the topologies named by the layout, keeping the
  projected mesh axes and unit selection. The third is a parameter's
  `ShardLayout.mesh`.
- **Loop and branch typing**. `For.start`, `.stop`, `.step`, and the induction
  variable MUST be integer scalars. A constant step MUST be at least 1.
  `MeshCoord` in a loop bound follows the same type rule as any other coordinate
  use. `If` and `While` require bool scalar conditions.
- **`Evaluate.callable`**. When `callable` is a `FunctionRef`
  ([§2.1](#21-functionref)), its callee MUST be a `PrimFunction`. An HIR
  callee is valid only as a `Launch` callee. `args` follow
  [core-ir §2.1](./core-ir.md#21-call), and `ref.arguments(args)` MUST strictly
  equal, in count and canonical type, the parameters the call supplies.
  An Op invocation in an `Evaluate` MUST infer a `TupleType.Void` result.
  When `callable` is an instruction Op, type inference visits a temporary
  Call with that Op and the operands. Its declared execution mesh MUST match
  the enclosing mesh and its operands MUST be reachable from that scope.
  Each operand MUST describe exactly one tile of its instruction. For atom
  calls, matching reads it over the execution mesh at its stated shape.
  A context-dependent operand pattern MAY resolve itself against the callable
  before matching. Every input operand MUST match its `ParamDef.pattern` and every
  declared `between` relation MUST hold. A per-Op type rule registered via
  `typeinfer.register(Op)` MAY impose additional constraints. An effect Op
  with neither an input pattern nor a `between` relation MUST register a type rule.
  Host `Launch` is checked instead as a function invocation ([§2.3](#23-tir-ops)).

### 1.4 `Evaluate`

```python
class Evaluate(Stmt):
    callable: Op | FunctionRef
    args: tuple[Expr, ...]      # the callable's operands in ParamDef / parameter order
```

- constraints:
  - TIR's single Stmt-position wrapper for a no-result invocation. Type inference and
    lowering dispatch on `type(callable)`.

The `callable` is one of:

- an effect-form `Op` (e.g. `tir.memory.Copy`,
  `tir.reduce.Reduce`, `tir.launch.Launch` [§2.3](#23-tir-ops)). `args` are
  the Op's operands in `ParamDef` order. Type inference follows
  [§1.3](#13-primfunction).
- a `FunctionRef` ([§2.1](#21-functionref)) naming a callee `PrimFunction`
  in the caller's `Module` tree ([§1.3](#13-primfunction)). `args` follow
  [core-ir §2.1](./core-ir.md#21-call), the final `output_count` tensor positions
  binding output buffers (opaque object parameters are omitted). These device calls remain in one Module tree; they
  MUST NOT become launches. Printing follows
  [inspection §2.5](./inspection.md#25-mesh-bindings-and-file-header).

Scheduled lowering follows [passes §7.1](./passes.md#71-converthirtotir).

### 1.5 `Sync`

`Sync` is a mesh-scoped barrier. It is an **effect-form op** (`tir.sync.Sync`),
authored `T.sync(m)`, and appears in Stmt position wrapped by `Evaluate`
([§1.4](#14-evaluate)) like any other effect op. The surface is **only**
`T.sync(m)` / `T.sync(m[slice])` — there is no `m.sync()` receiver form.

```python
class Sync(Op):
    """Effect form; mesh-scoped barrier op ``tir.sync.Sync``, authored ``T.sync(m)``.

    Attributes:
        mesh: attribute; the (possibly sliced) mesh the barrier synchronizes.
    """

    mesh: Mesh
```

- constraints:
  - a mesh-scoped barrier; in Stmt position it is wrapped by `Evaluate`. The
    unit set, barrier mapping, and named-barrier id rules are below.

#### `mesh` — the threads that execute

- `mesh` is the (possibly sliced) mesh `Sync` synchronizes. `T.sync(m)`
  synchronizes the whole mesh; `T.sync(m[1:3, :])` synchronizes the constant
  sliced mesh that the slice selects.
- A **mesh slice is a compile-time descriptor.** The parser evaluates `m[...]`
  via `Mesh.__getitem__` into a sliced `Mesh`. Its `layout` is a
  **`ComposedLayout`** that records the sub-box of units (the affine "mesh
  scope" case `image(c) = offset + outer(c)`). `outer` holds the selected per mesh axis extents
  over the parent strides. `offset` holds the slice origin (linear thread index of
  the first unit). `inner` is the identity. An un-sliced mesh's
  `layout` is a plain `Layout`. A sliced mesh is still a `Mesh`. The slice never
  becomes an IR/SSA value.
- The **unit set** comes from the existing layout algebra
  (`shard.md`). The linear thread ids of the units are `offset +
  outer(coord)` over `outer`'s domain. For an un-sliced mesh, they are the plain `layout` at `offset 0`.
  `base` is the minimum. `count = size(outer)`. The block
  domain is the product of the topology extents. `classify` / `sync_scope`
  supply the barrier kind to type inference and code generation.
- **Legal slices.** The type rule accepts a mesh equal to an
  enclosing mesh, sliced or not: a sync on the current sliced scope names that
  scope. It accepts another sliced mesh only if its
  `ComposedLayout` `layout` reconstructs as a constant slice of an enclosing
  full mesh `e`. The slice MUST have the same strides as the enclosing mesh.
  The per mesh axis sub-extents MUST be bounded by `e`'s shape.
  The offset MUST decompose into in-range per mesh axis starts.
  The **full topology tuple** + names MUST be equal.
  The proof rebuilds `e[key]` and compares, so a forged
  slice cannot pass.

The target's type rule determines which unit sets have a supported
barrier. Lowering MUST synchronize exactly those units; unsupported
sets MUST be rejected rather than broadened or split. Hardware barrier choice,
identifier allocation, and cross-device occupancy requirements belong to the
target implementation.

#### Design rationale

The threads that execute are a compile-time constant, so the mesh and any
slice of it is a descriptor, not an SSA value. One shared routine derives the
barrier kind from that set for both type inference and code generation.

### 1.7 `Abort`

```python
class Abort(Op):
    message: str = ""
```

- constraints:
  - a terminating effect Op on believed-unreachable paths, anchored in Stmt
    position by `Evaluate`.

- Target lowering MUST emit a terminating failure for a runtime hit.

### 1.8 `@intrinsic` — user-defined effect Stmts

```python
# example
@intrinsic
def <name>(<param>: Expr, ...) -> None: ...
```

- constraints:
  - the signature defines the synthesized Stmt subclass. The body supplies
    its type rule, which returns `TupleType.Void` after running the body.
  - parser dispatch uses the function's snake-case name.
  - parameters are annotated `Expr`. The return annotation is `None`.

## 2. TIR Expr and callable constructs

### 2.1 `FunctionRef`

TIR names a callee by the shared `FunctionRef`
([core-ir §1.4](./core-ir.md#14-function-references)). Where HIR calls a slot
only through its entry, TIR MAY also name a declared
function of the reached Module:

```text
a.layers[2].run(x)          -> Evaluate(FunctionRef(("a", "layers", 2), "run"), (x,))
a.layers[i].run(x)          -> Evaluate(FunctionRef(("a", "layers", None), "run"), (i, x))
launch(layers[0].run, ...)  -> Evaluate(Launch, (FunctionRef(("layers", 0), "run"), ...))
```

### 2.2 `ShapeOf`

```python
class ShapeOf(Expr):
    """Produce one runtime tensor extent.

    Attributes:
        param: attribute; Tensor variable visible at the use.
        axis: attribute; Tensor axis.
    """

    param: Var
    axis: int

def shape_of(param: Var, *, axis: int) -> ShapeOf: ...  # exported by tilefoundry.dsl
```

`shape_of(x, axis=0)` is the authored and printed spelling of this TIR
expression. The parser MUST accept it, and printing followed by re-import
MUST preserve it. It is distinct from HIR `tf.shape_of`.

- constraints:
  - `type` is a rank-0 `i64` `TensorType` (scalar) in `rmem`: one runtime tensor extent.
    Like every dimension, it is an operand of dimension arithmetic and comparisons.
  - it carries the `RangeMetadata` of the extent `param.type` states at `axis`,
    where `dim_range` gives that extent one.
  - Type inference resolves `param` as a visible tensor `Var`. The `axis`
    MUST be a valid axis index of its inferred type.
  - the type is the only record that an axis is open.
  - A `PrimFunction` MUST
    NOT carry a second parameter for an extent that its own types already
    state as a `DimVar`.
  - The convention expands the tensor parameter into a
    pointer plus one extent per open axis
    ([codegen §4.4](./codegen.md#44-signatures)). No parameter name is
    reserved. A user parameter named `<something>_shape_<n>` is an ordinary
    parameter.

### 2.3 TIR Ops

The binding rule in [§1.3](#13-primfunction) governs where Value Ops may nest.
Effect Ops appear in Stmt position as `Evaluate(op, args)`
([§1.4](#14-evaluate)). Each Op's full contract lives here, in its catalog entry
below; code carries only a one-line purpose docstring
([SPEC-RULES](../SPEC-RULES.md)).

The canonical inspection surface covers every Op in this catalog. Printing and
re-importing a TIR program MUST reach a fixed point. Value Ops remain assignment
forms. Effect Ops remain statement forms. Enum-valued attributes use their
named enum members. The printed program imports the owning enum.

- `TensorType.storage` is a `StorageKind` ([types §2](./types.md#2-tensortype)).
  A memory-resident TIR tensor MUST carry a concrete level. The unmaterialized
  `umat` ([types §2](./types.md#2-tensortype)) is an HIR-only value. It MUST
  already be materialized to a concrete level in TIR and never appears there.
- `Reshard` ([hir §1.3](./hir.md#13-op)) does not appear in TIR. A layout change
  is a `TensorView` here and allocates and copies nothing; a storage change is
  an `Allocate` plus `Evaluate(Copy, ...)`.

#### Memory Ops (`tir.memory.*`)

##### Span
```python
class Span(Op):
    """Value form; re-interpret a memory region as a typed tensor.

    Attributes:
        x: input; the memory region being re-interpreted.
    """

    x: Tensor
```
- constraints: []

##### PtrOf
```python
class PtrOf(Op):
    """Value form; take the device address of a tensor.

    Attributes:
        tensor: input; the tensor whose device address is taken.
    """

    tensor: Tensor
```
- constraints:
  - returns `PointerType(tensor.dtype, tensor.storage)`; it does not preserve
    the tensor's shape or layout in the pointer type.

##### TensorView
```python
class TensorView(Op):
    """Value form; construct a logical tensor over a typed pointer.

    Attributes:
        pointer: input; a ``PointerType`` value, an smem byte offset or a gmem address.
        dtype: optional attribute; element type stated for a numeric address.
        storage: optional attribute; storage stated for a numeric address.
        layout: attribute; the view descriptor.
        shape: attribute; logical shape, optionally inherited from ``PtrOf``.
    """

    pointer: object
    dtype: str | None = None
    storage: StorageKind | None = None
    layout: object
    shape: tuple | None = None
```
- constraints:
  - An explicit `shape` is authoritative. If omitted, it is inherited only
    when the input syntax is exactly `T.ptr_of(tensor)`, from that tensor's
    `TensorType.shape`. No other pointer provenance and no layout is inspected
    to guess a shape.
  - A constant integer input is a byte offset from the kernel's dynamic shared-memory
    base. It MUST state `dtype`, `storage="smem"`, and `shape`; booleans and
    non-integer numeric addresses are invalid.
  - An `i64` scalar input that is not a constant is an address in gmem. It MUST state
    `dtype`, `storage="gmem"`, and `shape`.
  - A `PointerType` input MAY restate `dtype` or `storage`, but any stated value
    MUST equal the pointer descriptor.
  - Trailing coordinate inputs are not supported on pointer views.
  - `T.ptr_of` MAY point at an allocated `ShardTensor`. The view rebuilds over
    the engine pointer. It does not reuse the existing shard layout.

##### Remote
```python
class Remote(Op):
    """Value form; the part of a tensor that the units at the named mesh coords hold.

    Attributes:
        source: input; a tensor with a strided `ShardLayout`.
        coords: input; one integer for each entry of `axes`.
        axes: attribute; the names of the mesh axes.
    """

    source: Tensor
    coords: tuple
    axes: tuple[str, ...]
```

`T.remote(source, (u,), axes=("g",))` is the part of the unit at coord `u` on mesh axis `g`. `s`
is the stride of the mode that the axis splits. `p` is the pointer that this unit holds, and `own` is its coord on
the axis. The part at coord 0 starts at `base`, and the part at `u` starts at `base + u * s`. The
owner of the storage decides `s` and `p` ([terms §3](./terms.md#3-data)).

| Topology of the axis | `s` | `p` | Start of the part at `u` |
|---|---|---|---|
| finer than the owner | The distance in one allocation | `base` | `p + u * s` |
| the owner or coarser, accessible | The distance between two adjacent allocations | `base + own * s` | `p + (u - own) * s` |
| the owner or coarser, not accessible | None | The start of the own part | None |

When `remote` names more than one axis, each axis adds its own distance.

What a unit holds selects the form that reads the part of a different unit.

| The unit holds | Form |
|---|---|
| A tensor whose type states `s` | `remote` |
| One pointer, and `s` as a value | A `TensorView` with one more mode of stride `s`, then a slice |
| One pointer for each part, at unequal distances | A `TensorView` over the pointer of that part |
| Storage that is not accessible on the axis | A copy to storage that is accessible, then one of the forms above |

```python
# example
# 3 cards; each card holds a part of shape (H, W); m.g is the coord of this card
T.remote(a, (u,), axes=("g",))  # a: shape (3 @ m.g, H, W), strides (s, W, 1)

cards = T.tensor_view(T.ptr_of(b), layout=((3, H, W), (s, W, 1)), shape=(3, H, W))
T.ptr_of(cards[k : k + 1, 0:1, 0:1])  # the part of card u
# k = u                    b starts at the part of card 0
# k = u - m.g              b starts at the own part
# k = (u - m.g + 3) % 3    b starts at the own part, and the cards are in ring order

T.tensor_view(starts[u], dtype="f32", storage="gmem", layout=((H, W), (W, 1)), shape=(H, W))
```

- constraints:
  - `coords` MUST have one integer for each axis in `axes`. `axes` MUST name each axis only once.
  - Each named axis MUST split `source`, MUST be the only axis that splits its mode, and MUST
    have the extent of the mode. The storage MUST be accessible on the axis.
  - A storage MUST be accessible on each axis that is finer than its owner.
  - On an axis of the owner or of a coarser topology, the storage MUST be gmem and `s` MUST NOT
    be zero. The default of `s` is zero on such an axis: each unit then sees only its own part.
  - The caller MUST put adjacent allocations at equal distances. An element MUST have the same
    offset in each allocation. The compiler does not check these two conditions.
  - The result has no mode for a named axis. It stays distributed on the other axes.

Mesh-scoped Copy and Fill use a shared mesh wildcard, specialized from the Target's
`MemoryExecutionFacts`. They require a contiguous run and sharded register
operands on that same topology. The module's Target Facts validate topology names
and extents; memory declarations do not enumerate backend topology names.

##### Copy
```python
class Copy(Op):
    """Effect form; byte-equivalent copy between two tensors.

    Attributes:
        src: input; Copy source.
        dst: input; Copy destination.
    """

    src: Tensor
    dst: Tensor
    execution_mesh: pattern.Mesh | None
```
- constraints:
  - `src` declares `READ`; `dst` declares `WRITE`.
  - Without an execution mesh, Copy executes once for the entire function on
    whole tensors; only equal shape and dtype are required, without Target Facts.
    Each Target's codegen decides which forms it can emit and MUST refuse
    unsupported forms clearly.
  - With an execution mesh, the copy is split among its executing threads.
  - With a mesh, both operands are whole-byte tensors in gmem, smem, or rmem, with equal
    dtype. Their storages MAY be equal; same-storage copy is still a byte move.
  - `src` and `dst` MUST have equal logical shapes for every storage direction.
    Copy's access relation pairs the same logical coordinate on both ends.
    A caller that changes shape MUST state that shape in its source or destination
    view. Copy does not infer a reshape from the runtime's enumeration order.
  - `execution_mesh` is the mesh declaration shared by every rmem operand's
    `pattern.ShardLayout.mesh`.

##### Fill
```python
class Fill(Op):
    """Effect form; broadcast a scalar value into a tensor.

    Attributes:
        tensor: input; destination tensor.
        value: input; rank-0 scalar broadcast into ``tensor``.
    """

    tensor: Tensor
    value: Tensor
    execution_mesh: pattern.Mesh
```
- constraints:
  - `tensor` declares `WRITE`; `value` declares `READ` and MUST be scalar.
  - `value`'s dtype MUST equal the destination dtype. The parser assigns authored
    numeric constants the destination dtype. An integer destination MUST reject
    constants that cannot be represented exactly. A floating-point destination
    rounds to its dtype. Boolean literals retain their boolean dtype.
  - `execution_mesh` is the same mesh referenced by `tensor` when it is rmem;
    the scalar carries no shard mesh.

##### Cast

`Cast` lives in `tir.cast`; it is listed here beside the memory Ops.

```python
class Cast(Op):
    """Effect form; convert a register tile to ``dtype``."""

    src: Tensor
    dst: Tensor
    dtype: DType
    execution_mesh: pattern.Mesh
```
- constraints:
  - `src` declares `READ`; `dst` declares `WRITE`; both are rmem tensors.
  - the operands have equal shapes and distinct dtypes.
  - `dtype` is required and equals the destination dtype.
  - both operand shard layouts reference the same `execution_mesh` declaration.

#### NN Ops (`tir.nn.*`)

##### ReLU
```python
class ReLU(Op):
    """Effect form; pointwise ``max(src, 0)`` written into ``dst``.

    Attributes:
        src: input; input tensor.
        dst: input; destination tensor.
    """

    src: Tensor
    dst: Tensor
```
- constraints:
  - `src` declares `READ`; `dst` declares `WRITE`; both are rmem tensors. A tile held elsewhere
    is moved in and out by `Copy`, which schedule inserts from this declaration.

#### Tensor Ops (`tir.reduce`, `tir.dot`)

##### Reduce

```python
class Reduce(Op):
    """Effect form; generic axis reduction dispatched by the ``kind`` tag.

    Attributes:
        src: input; reduction source.
        dst: input; reduction destination.
        workspace: input; optional staging buffer sized by lowering.
        axes: attribute; reduced-axis tuple.
        keepdim: attribute; whether reduced axes remain with extent one.
        kind: attribute; ``ReduceKind`` tag.
    """

    src: Tensor
    dst: Tensor
    workspace: Tensor | None = None
    axes: tuple
    keepdim: bool
    kind: ReduceKind
```
- constraints:
  - `src` declares `READ`, `dst` `WRITE`, and `workspace` `READ | WRITE`. `src` and `dst` may
    live in any storage; `workspace` is an optional smem staging buffer.
  - both dtypes are f32, f16, or bf16.
  - `axes` and `keepdim` determine the destination shape. Kept axes have extent one;
    otherwise they are removed.
  - `src` and `dst` carry a `ShardLayout` over one thread mesh; `src`'s layout carries no swizzle
    and no offset.
  - `Reduce` carries no dispatch parameter; runtime selects the strategy.
  - The target determines whether staging is needed and sizes the workspace
    from the source execution mesh. This declaration exposes no runtime tier.

##### Dot

`dst = sum(lhs * rhs)` in one statement, and not an `elementwise` followed by a
`Reduce`: materialising the product first would cost a register per element of
the row.

```python
class Dot(Op):
    """Effect form; fused multiply-contract over the mesh axes the meshes contract.

    Attributes:
        lhs: input; left operand.
        rhs: input; right operand.
        dst: input; the destination cell.
        workspace: input; optional shared staging buffer.
    """

    lhs: Tensor
    rhs: Tensor
    dst: Tensor
    workspace: Tensor | None = None
```
- constraints:
  - `lhs` and `rhs` declare `READ`; `dst` declares `WRITE`; `workspace` declares `READ | WRITE`.
    `lhs`, `rhs`, and `dst` may live in any storage; `workspace` is smem.
  - **No axes attribute.** The operands' meshes already state the contraction
    mesh axes; restating them would introduce a second source for one fact.
  - `lhs` and `rhs` contract over the same number of *local* elements: the fold
    walks one operand's length and indexes the other with it. Their global
    shapes may differ. In the canonical matrix-vector call they differ: the mesh splits a row
    of the matrix, and the vector is broadcast.
  - `dst` is one cell. A contraction leaves a total, and every unit leaves
    holding it. A wider destination is not a wider result. It has cells that the op
    never writes.
  - An optional smem workspace stages partial results when the target's
    lowering requires it. Such staging requires a `ShardLayout` on `lhs`,
    whose execution mesh determines the workspace and synchronization.
  - The operands need not agree in dtype: accumulation is f32 whatever is
    loaded.

#### Generic kind-tagged effect Ops (`tir.arith`)

`Binary` / `Unary` are effect-form Ops that dispatch on a kind enum rather than
per-op classes; they appear as `Evaluate(op, args)`. `BinaryKind` /
`UnaryKind` / `ReduceKind` are compiler-wide tag enums shared across HIR and
TIR; lowering preserves the kind value without re-mapping. Their owning
definitions are [core-ir §4](./core-ir.md#4-shared-operation-kinds).

`Binary` and `Unary` live in `tir.arith`; `Where`, `Clamp`, `Arange` and `Cast` in
`tir.where`, `tir.clamp`, `tir.arange` and `tir.cast`.

`Binary`, `Unary`, `Where`, `Clamp`, `Cast`, `ReLU`, and `Reduce` are target-neutral
instruction declarations (`OpCapability(None)`) with registered access
relations. Schedule discovery and an explicit `tf.schedule` consume the same
contracts as TIR type inference. The five elementwise declarations use the
thread mesh named by their rmem operands. `Reduce` instead walks the source
coordinates and collapses its declared axes into the destination. Its optional
workspace is an operand only when the call supplies it.

##### Clamp

```python
class Clamp(Op):
    """Effect form; clamp a source tensor into a destination.

    Attributes:
        min_val: attribute; Lower bound.
        max_val: attribute; Upper bound.
        src: input; Source tensor.
        dst: input; Destination tensor.
    """

    min_val: float
    max_val: float
    src: Tensor
    dst: Tensor
```

- constraints:
  - `src` declares `READ`; `dst` declares `WRITE`; both are rmem tensors. A tile held elsewhere
    is moved in and out by `Copy`, which schedule inserts from this declaration.
  - `src` and `dst` MUST carry the same dtype; the effect writes
    `min(max(src, min_val), max_val)` elementwise into `dst`.

##### Binary
```python
class Binary(Op):
    """Effect form; pointwise binary operation ``dst = lhs <kind> rhs``.

    Attributes:
        lhs: input; left-hand operand.
        rhs: input; right-hand operand.
        dst: input; destination operand.
        kind: attribute; ``BinaryKind`` tag.
    """

    lhs: Tensor
    rhs: Tensor
    dst: Tensor
    kind: BinaryKind
```
- constraints:
  - `lhs` and `rhs` declare `READ`; `dst` declares `WRITE`; all three are rmem tensors. A tile held
    elsewhere is moved in and out by `Copy`, which schedule inserts from this declaration.
  - Both `lhs` and `rhs` MUST support right-aligned broadcasting, including
    missing axes, size-1 axes, and rank-0 scalars. `dst.shape` MUST equal the
    broadcast of their shapes. Operand order MUST be preserved for every kind.
  - Lowers to the binary runtime family without per-kind TIR classes.

##### Where

`Where(cond, lhs, rhs, dst)` writes `lhs` where `cond` is true and `rhs`
otherwise. Its capability is target-neutral and its operands are registers
on the executing thread mesh. `cond` MUST have bool dtype; the data branches
and destination MUST have the same dtype. All three inputs use right-aligned
broadcasting, and `dst` MUST have their broadcast shape. HIR Where lowers to
this effect-form instruction.

##### Arange

`T.arange(dst, start=0, step=1)` writes `start + i * step` into coordinate
`i` of a one-dimensional `i32` or `i64` register destination. It is a
WRITE-effect instruction available on every target. `start` and `step` are
static integers. Candidate admission MUST refuse a symbolic HIR start, with a reason naming `start`. Its schedule evaluator returns the
same typed sequence. It uses the ordinary registered-op parser and printer.

##### Unary
```python
class Unary(Op):
    """Effect form; pointwise unary operation ``dst = <kind>(src)``.

    Attributes:
        src: input; input operand.
        dst: input; destination operand.
        kind: attribute; ``UnaryKind`` tag, including rsqrt.
    """

    src: Tensor
    dst: Tensor
    kind: UnaryKind
```
- constraints:
  - `src` declares `READ`; `dst` declares `WRITE`; both are rmem tensors. A tile held elsewhere
    is moved in and out by `Copy`, which schedule inserts from this declaration.
  - Lowers to the unary runtime family without per-kind TIR classes.

#### `Launch`

Effect Op for a host-side launch of a device kernel (CPU entry only, no value).
The callee `FunctionRef` and grid/block extents flow through the `Evaluate` args.
The Op attributes carry the non-grid/block launch config.

The shared `LaunchAttrs` descriptor carries target-owned selector values:

```python
class LaunchAttrs:
    """Carry authored launch attribute selector/value pairs.

    Attributes:
        entries: attribute; Selector/value pairs interpreted by target lowering.
    """

    entries: tuple[tuple[Enum, object], ...] = ()
```

The target interprets each selector and rejects unsupported values. These
are authored-IR selectors, not a target registration API. Codegen reads the
launch geometry from the `Launch` and emits it into the host entry and the preamble
of the device source, rather than carrying it as runtime metadata.

```python
class Launch(Op):
    """Effect form; host launch of a device kernel, producing no value.

    Attributes:
        cluster: attribute; optional cluster extents.
        dynamic_smem: attribute; dynamic shared-memory byte count.
        stream: attribute; optional stream handle.
        attrs: attribute; remaining ``LaunchAttrs`` launch configuration.
    """

    cluster: tuple | None = None
    dynamic_smem: int = 0
    stream: object | None = None
    attrs: LaunchAttrs = LaunchAttrs()

# Evaluate(Launch(...), (FunctionRef(callee), grid_x, grid_y, grid_z, block_x, block_y, block_z, *forwarded_args))
```

- constraints:
  - appears only in a CPU (host) entry body; grid/block extents are launch config,
    not kernel parameters. Per-arg / per-attribute rules below.

`Launch` appears only in a CPU (host) entry body, as `Evaluate(Launch(...),
args)` with `args = (FunctionRef(callee), grid_x, grid_y, grid_z, block_x,
block_y, block_z, *forwarded_args)`:

- **callee**: `args[0]` MUST be a `FunctionRef` ([§2.1](#21-functionref)). It MUST resolve to
  a device `PrimFunction` whose target is not CPU, or to a HIR `Function`. The callee comes from
  the Module of the calling host function. A launch names a function with
  constant indices. The parser refuses a bare slot (`launch(child, ...)`) and a
  run-time index. Type inference refuses a `Launch` whose path has a `None`
  segment, even without a Module context.
  The host-entry pass writes and checks a HIR callee's forwarded args
  ([passes §7.3](./passes.md#73-inserthostentrypass)). Type inference
  resolves the selector and checks each forwarded argument's form and storage.
- **grid / block**: `args[1:7]` are the grid then block extents in the fixed
  order `grid_x, grid_y, grid_z, block_x, block_y, block_z`. Type inference
  requires each extent to be an integer scalar. An extent can read a runtime
  tensor size with `ShapeOf` ([§2.2](#22-shapeof)). A `DimVar` in an extent
  reads the first forwarded tensor axis that the callee declares with it, and
  the host does not compare the other axes that state it. These are
  launch configuration, not kernel parameters: the device observes geometry
  through the codegen `topology_size` / `topology_shape` accessors, never as
  arguments.
- **forwarded args**: the remaining `args` bind the callee's parameters, one
  each, in declaration order. A tensor argument MUST be in global or host
  memory. A launch can also forward an opaque object. For a `PrimFunction`
  callee, the count MUST equal the parameter count and each canonical type
  MUST match its parameter's. An extent that the callee's types leave open is not
  among them. It travels with the pointer that the convention expands that
  parameter into ([codegen §4.4](./codegen.md#44-signatures)). The host reads it off the
  tensor that it holds.
- **attributes**: `cluster`, `dynamic_smem`, `stream`, and `attrs` carry the
  non-grid/block launch configuration. A `cluster` / `stream` / `attrs` value
  the active target does not support MUST be rejected in target lowering.

#### Execution meshes

Target admission metadata uses `OpCapability`. Its optional `declaration` and
`attribute` fields bind a named variant declaration back to its registered Op;
consumers enumerate those records directly from the Op registry. Capability
metadata does not control presentation: instruction reports group by the Op
schema's `category` and sort by its `name` within each category.

An instruction Op reserves the class-body name `execution_mesh` for the mesh
that executes one issue. A fixed instruction declaration MAY state a concrete
`Mesh`. An Op with a caller-selectable execution mesh MAY state a `ParamDef` whose
pattern is a `pattern.Mesh`. An element-wise Op MAY point directly at the
same `pattern.Mesh` used by its operand shard declarations. A declaration
MAY use an `pattern.Or` of mesh patterns when it supports distinct execution
topologies. The target's type rule enforces any topology-specific restrictions.
These are the supported forms. An instruction whose `execution_mesh` has another form MUST be
rejected by name rather than treated as running on arbitrary threads.

An operand that carries a `ShardLayout` and executes element-wise MUST use that
same execution-mesh pattern in `pattern.ShardLayout.mesh`. Unsharded gmem and
smem operands carry no holder mesh; the execution declaration does not invent
one for them. Plain operands read their state through
[shard §6.1](./shard.md#61-shard-attr-semantics) and match Broadcast only on
mesh axes that do not separate storage copies.

#### Async copy Ops (`tir.async_copy.*`)

Non-blocking gmem→smem staging. A producer executes copies and commits groups.
A consumer waits on the group queue.

##### CopyAsync

```python
ASYNC_WIDTHS = (4, 8, 16)


class CopyAsync(Op):
    """Effect form; async gmem→smem copy, non-blocking.

    Attributes:
        src: input; gmem staging source.
        dst: input; smem staging destination.
        index: optional third positional input; rank-1 i32/i64 row indices.
        fill: attribute; optional out-of-range row value.
    """

    src: Tensor
    dst: Tensor
    index: Tensor | None = None
    fill: float | None = None
    execution_mesh: pattern.Mesh
```
- constraints:
  - `src` is gmem and `dst` is smem, with the same dtype. Each layout MUST
    admit the same width from `ASYNC_WIDTHS` and MUST walk the same tile
    mode at step 1. For a `ShardLayout`, vector width is read from the whole
    tile layout; its other strides ensure every unit's start is
    aligned. Two split layouts compare their tile modes only when their mesh
    and shard attrs are identical.
  - With `index`, only dim 0 is gathered: `dst[r] = src[index[r]]`.
    It is the third positional input: `T.copy_async(src, dst, index, fill=0)`.
    `src`, `dst`, and `index` MUST each have a plain layout or a pure
    Broadcast ShardLayout. They MUST NOT have Split or Partial attributes. The type rule
    MUST reject other distributions and identify the operand. This restriction
    does not apply to transfers without an index.
    The index MUST be rank-1 i32 or i64, and `dst` MUST have shape
    `(index.shape[0], *src.shape[1:])`. Without `index`, `fill` MUST be `None`.
    With a stated `fill`, an index below zero or at least `src.shape[0]`
    MUST fill the whole destination row. The transfer MUST NOT read the source for that row.
  - Indexed transfers MUST partition destination vectors among executing
    threads. Vectors MUST stay inside a row; their width is chosen statically
    from inner contiguous runs and row-stride alignment, using `ASYNC_WIDTHS`.
    An invalid row MUST use the stated fill value without reading the source.
  - Indexed schedules produce one `CopyAsync` instruction, whether the
    index names all selected rows or the author schedules one index slice
    per loop iteration. Lowering MUST NOT split rows or introduce predicate
    operands. Schedule evaluation MUST agree with dim-0 IndexSelect,
    including its out-of-range fill behavior.
  - A later read of `dst` is ordered by `CpAsyncCommit` followed by
    `CpAsyncWait`.
  - `execution_mesh` states the threads that execute the copy. The gmem and smem operands are
    unsharded and therefore declare no separate holder mesh.

##### CpAsyncCommit

```python
class CpAsyncCommit(Op):
    """Effect form; close the current in-flight async-copy group."""
```
- constraints:
  - Later `CpAsyncWait` counts committed groups.

##### CpAsyncWait

```python
class CpAsyncWait(Op):
    """Effect form; wait until at most ``n`` committed groups remain in flight.

    Attributes:
        n: attribute; most-recent committed groups allowed to remain in flight.
    """

    n: int = 0
```
- constraints:
  - `n` is a non-negative compile-time count.
  - `n = 0` drains every outstanding committed group.
