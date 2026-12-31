# TileFoundry Spec — Type System

```mermaid
flowchart TB
    Type["<b>Type</b><br/>(union alias)"]
    TensorType["<b>TensorType</b>"]
    TupleType["<b>TupleType</b>"]
    CallableType["<b>CallableType</b>"]
    PointerType["<b>PointerType</b>"]

    DType["<b>DType</b>"]
    dim["<b>dim ops</b>"]
    Layout["<b>Layout family</b><br/>(see shard)"]

    TensorType -. member of .-> Type
    TupleType -. member of .-> Type
    CallableType -. member of .-> Type
    PointerType -. member of .-> Type

    DType -. dtype .-> TensorType
    dim -. shape elements .-> TensorType
    Layout -. layout .-> TensorType
    DType -. dtype .-> PointerType

    TensorType -. element of .-> TupleType
    Type -. return type and parameter types .-> CallableType
```

## 1. `Type`

```python
Type = TensorType | TupleType | CallableType | PointerType | ObjectType
```

---

### 1.1 `PointerType`

```python
class PointerType:
    """Typed physical-memory engine consumed by ``T.tensor_view``."""

    dtype: DType
    storage: StorageKind
```

- constraints:
  - `dtype` is the element type read through the pointer.
  - `storage` is concrete and normalized to `StorageKind`; `None` is invalid.
  - A pointer carries no logical shape or layout. `TensorView` supplies those
    facts when it reconstructs a tensor value.

---

### 1.2 `ObjectType`

```python
class ObjectType:
    kind: str
```

- constraints:
  - An object is opaque: equality and hashing use only `kind`. It carries no
    shape, element type, layout or storage. The target owns its representation.
  - The DSL and canonical printer use `Object["kind"]`, for example
    `Object["cuda.tensor_map"]`. Type visitors and mutators treat it as a leaf.
  - An object can be a TIR binding or parameter. Host launch forwards its
    address through a `const void*` C ABI parameter, without tensor device or
    extent checks. Runtime tensor signatures omit object parameters;
    `output_count` counts the trailing tensor parameters.

---

## 2. `TensorType`

```python
class TensorType:
    """Describe a tensor's logical type.

    Attributes:
        shape: attribute; Logical shape, invariant under sharding, storage, and layout.
        dtype: attribute; Element dtype.
        layout: attribute; Layout-family member, or no assigned layout.
        storage: attribute; Abstract result residency or unmaterialized residency.
    """

    shape: tuple[ShapeDim, ...]
    dtype: DType
    layout: LayoutBase | None
    storage: StorageKind

    @classmethod
    def from_scalar(
        cls,
        dtype: DType,
        layout: LayoutBase | None = None,
        storage: StorageKind = StorageKind.UMAT,
    ) -> "TensorType": ...

    @classmethod
    def from_umat_scalar(cls, dtype: DType = DType.i64) -> "TensorType": ...

    @classmethod
    def from_umat_tensor(cls, shape: tuple, dtype: DType = DType.i64) -> "TensorType": ...
```

- constraints:
  - A *scalar* is `TensorType(shape=(), ...)` — a rank-0 tensor. There
    is no separate `Scalar` type.
  - After type inference, each tensor value MUST carry a concrete `LayoutBase`
    from [shard §2](./shard.md#2-layout-hierarchy), with no omitted strides.
    Parameter annotations keep the authored constraint, including a completely
    omitted layout. Function calls compare arguments against the annotation. A
    declared `layout=None` imposes no layout constraint. This is a signature
    rule, not a physical layout. Authored layouts receive concrete strides at
    construction (`Layout(shape)`: [shard §9](./shard.md#9-layout-construction-and-algebra));
    standalone inference gives an omitted layout a separate default value type.
    Type inference reports an incomplete value type with its source location.
    Layout readers MUST consume the stored layout directly: defaults are
    materialized by producers or standalone annotation binding, never by
    consumers.
  - `storage` is a `StorageKind` (`gmem` / `smem` / `rmem` / `host` / `tmem` /
    `umat`). A concrete level (`gmem` / `smem` / `rmem` / `host` / `tmem`) is the
    value's **abstract result residency**. The abstract result residency is where
    the result tensor logically lives. It is not the transient register/ALU
    staging any individual step happens to use. `umat` marks an **unmaterialized**
    (storage-polymorphic)
    value not yet committed to a concrete residency. A source value literal
    carries `storage=umat`, as do shape elements. An unmaterialized value MUST be
    resolved to a concrete residency (or otherwise materialized) before codegen
    consumes it ([§10](#10-unmaterialized-values)).
  - `Layout(shape)` gives compact row-major strides, CuTe `LayoutRight`. A static extent 1 gets stride 0.
  - The layout functions are a port of CuTe. [shard §9](./shard.md#9-layout-construction-and-algebra)
    lists each function and its CuTe header.
  - A layout result of a CuTe function MAY have a scalar shape. It has one mode.
  - For plain `Layout` / `ComposedLayout`, `layout.shape` MUST have the same rank
    and logical extents as `shape`. The layout describes the value whose type
    carries it. Consumers use this common contract rather than inspecting a
    `ComposedLayout` component.
  - For `ShardLayout`, `TensorType.shape` remains the logical shape;
    `ShardLayout.layout.shape` is the sharding-internal / per-shard
    layout shape and need not match `shape` axis-by-axis. `Reshard`
    preserves the logical shape; logical-shape rewrites go through
    `hir.tensor.Reshape`.
  - `Layout` / `ComposedLayout` MUST be injective ([shard §2](./shard.md#2-layout-hierarchy)).
  - A rank-0 tensor is well-formed. A rank-0 tensor with `storage=umat` is the
    unmaterialized shape-element form; a rank-0 tensor with a concrete memory
    `StorageKind` is an ordinary scalar holding one element.

Enforcement is owned by [tir §1.3](./tir.md#13-primfunction) / [hir §1.3](./hir.md#13-op),
dispatched per [visitor-registry](./visitor-registry.md).

### 2.1 Recursive local projection

`local_type_of` lives in `ir/utils/local.py` and is exported as
`utils.local_type_of`. The size helpers of [§2.2](#22-logical-size) live in
`ir/utils/sizes.py`. `tensor_types` lives in `ir/utils/leaves.py`. `ir.utils`
exports these functions the same way.

```python
def local_type_of(
    type: Type, *, topology: str | None = None, topologies: tuple[Topology, ...] = ()
) -> Type:
    """Project every tensor leaf to what one unit holds.

    Args:
        type: Type to project.
        topology: Topology whose unit is being projected. When
            omitted, every Split divides and the logical rank is preserved.
        topologies: The Module's declared topologies, coarsest first, with
            resolved extents. The topology level of each is its position here.

    Returns:
        The recursively projected type.
    """
    ...


def topology_level(topology: str, topologies: tuple[Topology, ...]) -> int:
    """Return the position of *topology* in the Module's *topologies*, coarsest first."""
    ...
```

- constraints:
  - `topology_level` MUST refuse a name that *topologies* does not declare and
    *topologies* that repeat a name. `(cta, thread)` gives cta 0 and thread 1.
  - With `topology`, `local_type_of` MUST recursively project every tensor
    leaf and rebuild `TupleType` structure. A `Split` at `topology` or a
    coarser topology level MUST divide; a finer `Split`, `Broadcast`, and
    `Partial` MUST NOT.
  - Without `topology`, every `Split` MUST divide. In this form, the returned
    tensor layout MUST be `None`. The tensor's logical rank MUST remain
    unchanged. This form
    is the logical-axis projection used by relation construction.
  - Each resolved nested `ShardLayout` MUST be applied exactly once per layer.
    This holds when it is held directly or as the outer of a static-offset
    `ComposedLayout(inner=None, ...)`.
    Every mesh axis MUST state its own extent. Local projection MUST use
    that extent. Local projection MUST NOT substitute a target or topology
    capacity. A stated
    static extent that does not divide the split dimension MUST raise. A
    symbolic tensor axis or mesh extent MUST be bound before local projection.
  - Every mesh axis of a Mesh carrying one topology MUST be read at that topology. A Mesh carrying multiple topologies remains a valid Mesh. Local
    projection MUST reject such a Mesh when asked for a unit count by topology
    name. Local projection MUST NOT assign one of its modes to a guessed topology
    ([shard §5](./shard.md#5-mesh)).
  - The result MUST remain an ordinary IR Type and MUST NOT introduce a
    consumer-specific tensor type.
  - Unresolved layouts and local extents that are not concrete non-negative
    integers MUST raise at the projection boundary.

### 2.2 Logical size

```python
def numel(type: Type) -> int:
    """Return the logical element count over all tensor leaves.

    Args:
        type: Type to measure.

    Returns:
        The logical element count.
    """
    ...

def tensor_bytes(type: Type) -> int:
    """Return the logical byte size over all tensor leaves.

    Args:
        type: Type to measure.

    Returns:
        The logical byte size.
    """
    ...

def tensor_types(type: Type) -> tuple[TensorType, ...]: ...
def bytes_by_storage(type: Type, *, umat_level: str | None = None) -> dict[str, int]: ...
```

- constraints:
  - Both MUST sum over the tensor leaves of a `TupleType`. Both MUST report `0`
    for a type with no tensor leaf.
  - Both MUST reject a symbolic or negative extent (`ValueError`) and MUST NOT
    skip it. Both MUST report `0` for a concrete zero extent.
  - `tensor_bytes` MUST round a sub-byte dtype up to whole bytes per leaf.
  - They state the logical size, the same for every backend, and MUST NOT live
    in a target package.
  - `tensor_types` MUST return those same tensor leaves in tuple field order.
  - `bytes_by_storage` MUST group their logical bytes by storage name. A `UMAT`
    leaf contributes nothing unless the caller supplies the level where it is
    materialized.

### `StorageKind` and `resolve_storage`

`StorageKind` is the type-system vocabulary for abstract tensor residency.
Target lowering decides whether a concrete level is supported by the active
target; storage resolution does not perform target capability validation.

```python
class StorageKind(IntEnum):
    """Memory-space level (backend-generic)."""

    HOST = 1
    GMEM = 2
    SMEM = 3
    RMEM = 4
    TMEM = 5
    UMAT = 6

    def __str__(self) -> str: ...


def resolve_storage(value: "str | StorageKind | None") -> "StorageKind | None":
    """Normalize a surface storage specification."""
    ...
```

- constraints:
  - `StorageKind` is defined and owned by `ir/expr/storage.py`.
  - The member values and `str` spellings are `HOST=1` / `host`,
    `GMEM=2` / `gmem`, `SMEM=3` / `smem`, `RMEM=4` / `rmem`,
    `TMEM=5` / `tmem`, and `UMAT=6` / `umat`.
  - `resolve_storage` MUST pass through `None` and a `StorageKind` instance.
    It MUST accept exactly the canonical strings `host`, `gmem`, `smem`,
    `rmem`, `tmem`, and `umat`. It MUST reject other strings and non-storage
    values. Matching is case-sensitive.
  - The storage vocabulary is closed at the IR type boundary. It MUST NOT
    provide target-specific registration or capability validation.

---

## 3. `DType`

```python
class DType:
    """Describe an element type.

    Attributes:
        name: attribute; Canonical DSL spelling.
        bit_width: attribute; Stored bits per element.
        value_dtype: attribute; DType of the decoded value.
    """

    name: str
    bit_width: int


class FloatDType(DType):
    """Describe a floating-point element type.

    Attributes:
        exponent_bits: attribute; Number of exponent bits.
        mantissa_bits: attribute; Number of explicit mantissa bits.
    """

    exponent_bits: int
    mantissa_bits: int


class PaletteDType(FloatDType):
    """Describe floating-point values stored as indices into a palette of ``value_type`` values."""

    value_type: str


class IntegerDType(DType):
    """Describe an integer element type.

    Attributes:
        signed: attribute; Whether the integer representation is signed.
    """

    signed: bool


class BoolDType(DType):
    """Describe the boolean element type."""
```

The canonical descriptors are:

| Surface | Descriptor class | `bit_width` | Family-specific facts |
| --- | --- | ---: | --- |
| `DType.f64` | `FloatDType` | 64 | `exponent_bits=11`, `mantissa_bits=52` |
| `DType.f32` | `FloatDType` | 32 | `exponent_bits=8`, `mantissa_bits=23` |
| `DType.f16` | `FloatDType` | 16 | `exponent_bits=5`, `mantissa_bits=10` |
| `DType.f16p4` | `PaletteDType` | 4 | `value_dtype=f16`, `exponent_bits=5`, `mantissa_bits=10` |
| `DType.f16p6` | `PaletteDType` | 6 | `value_dtype=f16`, `exponent_bits=5`, `mantissa_bits=10` |
| `DType.f16p8` | `PaletteDType` | 8 | `value_dtype=f16`, `exponent_bits=5`, `mantissa_bits=10` |
| `DType.bf16` | `FloatDType` | 16 | `exponent_bits=8`, `mantissa_bits=7` |
| `DType.fp8e4m3` | `FloatDType` | 8 | `exponent_bits=4`, `mantissa_bits=3` |
| `DType.f8e8m0` | `FloatDType` | 8 | `exponent_bits=8`, `mantissa_bits=0` |
| `DType.f4e2m1` | `FloatDType` | 4 | `exponent_bits=2`, `mantissa_bits=1` |
| `DType.i8` | `IntegerDType` | 8 | `signed=True` |
| `DType.u8` | `IntegerDType` | 8 | `signed=False` |
| `DType.i16` | `IntegerDType` | 16 | `signed=True` |
| `DType.u16` | `IntegerDType` | 16 | `signed=False` |
| `DType.u32` | `IntegerDType` | 32 | `signed=False` |
| `DType.i32` | `IntegerDType` | 32 | `signed=True` |
| `DType.i64` | `IntegerDType` | 64 | `signed=True` |
| `DType.bool` | `BoolDType` | 1 | none |

- constraints:
  - `DType` MUST be an immutable descriptor hierarchy, not an `enum.Enum`.
  - Each surface value MUST be a process-lifetime singleton whose `name` equals
    the attribute spelling after `DType.`.
  - The table above is the complete built-in set. The type system MUST NOT
    expose custom registration or Enum-style `.value`, `__members__`, indexing,
    or iteration surfaces.
  - `DType.from_name(name)` is the single string → descriptor resolution
    surface. It MUST reject an unknown name and name the valid set in the
    diagnostic. Every string-accepting surface (annotations, sugar, `Tensor[...]`)
    MUST resolve through it.
  - Descriptor equality and hashing MUST use the complete descriptor fields.
  - `DType` is independent of `layout` and `storage`.
  - `value_dtype` MUST return the descriptor itself for direct representations.
    For `PaletteDType`, `bit_width` counts index bits in memory, and
    `value_dtype` MUST be the fp16 type used for decoded arithmetic and host tensors.
    The palette can hold at most `2**bit_width` distinct values. The target defines
    the placement of the palette and any padding. Generic `Cast` does not encode
    or decode a palette. A palette tensor is not a differentiation input.
  - `fp8e4m3` is the canonical fp8 spelling; no alternate fp8 spelling (e.g.
    `f8e4m3`) exists.
  - `fp8e4m3`, `f8e8m0`, and `f4e2m1` are low-precision dtypes: logical element
    types whose values enter and leave a computation through `Cast`. Type
    inference treats them like any other element type.
  - The evaluator supports `Cast` to and from `fp8e4m3` and `f8e8m0`; `f4e2m1`
    has no evaluator `Cast`, so evaluating a `Cast` targeting `f4e2m1` raises an
    unsupported-dtype error.

---

## 4. `dim.*` — symbolic shape dimensions

`shape` elements are values of the `ShapeDim` family:

- a plain Python `int` for fully static dims;
- a `DimVar(name, lo, hi)` value type (`expr.DimVar`) for
  bounded dynamic dims; and
- a `Call` of an `expr.Dim*` Op (e.g. `DimAdd` / `DimMul`) for derived
  dim expressions, returning a rank-0 integer `Expr` of dtype
  `i64` and `storage=umat`. This rank-0 unmaterialized scalar type
  (`shape=()`, `layout=Layout(())`, `storage=umat`) has exactly one
  constructor, `TensorType.from_umat_scalar(dtype)`.

```python
ShapeDim = int | DimVar | Expr


class DimConst(Op):
    """Produce a constant symbolic dimension.

    Attributes:
        value: attribute; Integer dimension value.
    """

    value: int


class DimVar(Op):
    """Produce a bounded named symbolic dimension.

    Attributes:
        name: attribute; Non-empty symbolic name.
        lo: attribute; Inclusive lower bound.
        hi: attribute; Inclusive upper bound.
    """

    name: str
    lo: int
    hi: int


class DimAdd(Op):
    """Produce the sum of two dimensions.

    Attributes:
        a: input; Left operand.
        b: input; Right operand.
    """

    a: Expr
    b: Expr


class DimSub(Op):
    """Produce the difference of two dimensions.

    Attributes:
        a: input; Left operand.
        b: input; Right operand.
    """

    a: Expr
    b: Expr


class DimMul(Op):
    """Produce the product of two dimensions.

    Attributes:
        a: input; Left operand.
        b: input; Right operand.
    """

    a: Expr
    b: Expr


class DimFloorDiv(Op):
    """Produce the floor quotient of two dimensions.

    Attributes:
        a: input; Dividend.
        b: input; Divisor.
    """

    a: Expr
    b: Expr


class DimMod(Op):
    """Produce the remainder of the floor quotient of two dimensions: zero or the divisor's sign.

    Attributes:
        a: input; Dividend.
        b: input; Divisor.
    """

    a: Expr
    b: Expr


class DimMin(Op):
    """Produce the minimum of two dimensions.

    Attributes:
        a: input; Left operand.
        b: input; Right operand.
    """

    a: Expr
    b: Expr


class DimMax(Op):
    """Produce the maximum of two dimensions.

    Attributes:
        a: input; Left operand.
        b: input; Right operand.
    """

    a: Expr
    b: Expr


def simplify_dim(kind: str, args: tuple) -> Expr:
    """Build a dimension operation; the service of ``tilefoundry.services``.

    Args:
        kind: One of "add", "sub", "mul", "floordiv", "mod", "min" and "max".
        args: Operation operands.

    Returns:
        The canonical call, or NotImplemented when an operand is not a dimension.
    """
    ...


def is_dimension(value) -> bool:
    """Return whether a value is a valid dimension expression.

    Args:
        value: Candidate value.

    Returns:
        Whether the value belongs to the dimension-expression family.
    """
    ...


def minimum(a, b) -> Expr:
    """Build a symbolic minimum.

    Args:
        a: Left dimension.
        b: Right dimension.

    Returns:
        The folded constant or symbolic minimum.
    """
    ...


def maximum(a, b) -> Expr:
    """Build a symbolic maximum.

    Args:
        a: Left dimension.
        b: Right dimension.

    Returns:
        The folded constant or symbolic maximum.
    """
    ...


def ceildiv(a, b) -> Expr:
    """Build symbolic ceiling division.

    Args:
        a: Dividend dimension.
        b: Divisor dimension.

    Returns:
        The folded constant or symbolic ceiling quotient.
    """
    ...
```

- constraints:
  - Construction sites MUST use `TensorType.from_umat_scalar(dtype)` for rank-0
    shape-element tensors (`storage=umat`), so structural type equality holds
    across layers.
  - `DimVar` MUST use a non-empty `name` and plain integer `lo` and `hi` bounds
    satisfying `lo <= hi`. Its envelope is closed, `[lo, hi]`; `[k, k]` is
    the fixed symbolic dimension `k`.
  - `DimVar` identity MUST be canonical per `(name, lo, hi)`. Same-name
    dimensions in one function signature MUST agree on bounds.
  - Producers of arithmetic dimension calls MUST route construction through
    `simplify_dim`. A `DimVar` and the `Call` produced by dimension arithmetic
    both support continued `+`, `-`, `*`, `//`, and `%` construction, including
    the reflected forms. Other `Call` values do not support this arithmetic.
    A rank-0 integer `Var`, a leaf of the normal form below, supports it with a
    non-boolean integer, an integer-valued `Constant` or another such `Var`. Any
    other `Var` does not. With a `DimVar` or a dimension `Call` on the other side,
    that operand's own operators build the expression.
  - `simplify_dim` MUST only construct dimension arithmetic. It wraps raw integer
    operands as integer `Constant` values and rejects boolean operands. It MUST
    NOT fold constants or apply algebraic identities.
  - Every dimension stored in an IR type or op attribute MUST use the one
    `normalize_dim` isl affine normal form. This covers function signatures,
    inferred types, layouts, topology and mesh entries, and op attributes. It
    does not cover dimension expressions used as `Expr` operands, such as a
    `Slice` start address. All-constant expressions normalize to plain Python
    integers. Runtime scalar `Var` leaves MUST be represented by object identity,
    not name. Repeated uses of one value then cancel, and distinct same-named
    values stay distinct. Normalization MUST NOT apply `DimVar` envelope
    bounds. Expressions outside the affine subset or not decodable as one
    `ShapeDim` MUST remain unchanged.
  - `is_dimension` MUST accept non-boolean integers, `DimVar`, integer-valued
    `Constant`, and recursively valid calls to the seven dimension arithmetic
    operations. It MUST reject other values.
  - `has_symbolic_dims(value)` MUST report whether a `DimVar` is reachable, not
    whether dimension arithmetic contains a runtime `Expr`. A dimension call
    recursively checks its operands; non-dimension expressions do not become
    symbolic merely by participating in that arithmetic.
  - `ceildiv(a, b)` composes add, subtract and floor-divide; it is not a distinct Op.
  - `substitute_dims` and `canonicalize_dims` take any of the eight type
    classes and return another value as it is. Each uses a
    `types.TypeMutator` subclass. `canonicalize_dims` leaves a `TensorType` or `TupleType` whose
    entries are all integers unchanged. It normalizes any other entry, including
    one built only from runtime scalars and constants with no `DimVar`. It
    normalizes a `Topology`, `Layout` or `Mesh` even when every entry is a constant.
  - `is_dimension`, `minimum`, `maximum` and `ceildiv` live in
    `ir/dim/simplify.py` and `has_symbolic_dims` in `ir/dim/substitute.py`;
    `ir.dim` exports them.
  - `ir.expr.dim` MUST own the dimension IR definitions and their structural
    predicates without depending on isl or on a type. Construction belongs to
    `ir.dim.simplify`, reached by the lower layers through the `simplify_dim`
    service. `ir.dim.isl_interop` ([§11](#11-isl-interoperability)) owns conversion
    between dimension and shape IR values and isl. It also owns affine
    normalization, shape-domain construction, and conservative value-range
    queries. Lower layers reach it through the `normalize_dim` and `dim_range`
    services.

---

## 5. `TupleType`

```python
class TupleType:
    """Describe a tuple of result types.

    Attributes:
        fields: attribute; Field types in result order.
    """

    fields: tuple[TensorType | "TupleType" | CallableType, ...] = ()
```

- constraints:
  - A multi-output Op (e.g. [hir](./hir.md) `tensor.Split`) has
    `Call.type: TupleType` whose fields correspond to the outputs. A
    single-output Op has `Call.type: TensorType`. The typeinfer rule
    decides; see [visitor-registry §4](./visitor-registry.md#4-instance-1--typeinfer).
  - `TupleType` MUST NOT appear as the input type of any other Op. A
    tuple is consumed only via the `tuple_get_item` Op
    ([core-ir](./core-ir.md)). The exception for tuple-of-`Expr` formal
    parameters (e.g. `Concat`, `Stack`) is owned by
    [hir §1.3](./hir.md#13-op).

---

## 6. Void result

`TupleType.Void` is a class constant of `TupleType`. Its value is the `TupleType` with no fields. It is built on first access.

```python
# example
TupleType.Void == TupleType(())
```

- constraints:
  - `TupleType.Void` is the result type of an effect-form Op.
  - An effect-form Op produces no readable value. It appears in Stmt position as `Evaluate(op, args)`.
  - Compare a type with `TupleType.Void` by `==`. Object identity is not part of the contract.
  - The printer writes `TupleType.Void` as `None`.

---

## 7. `CallableType`

```python
class CallableType:
    """Describe the type of a callable expression.

    Attributes:
        return_type: attribute; Callable result type.
        parameters: attribute; Parameter types in declaration order.
    """

    return_type: Type
    parameters: tuple[Type, ...]
```

- constraints:
  - `CallableType` is the type of any Expr that represents a callable
    value. The producers are [hir §1.1](./hir.md#11-function) `core.Function` and
    `core.PrimFunction` (through `callable_type_for_prim_function`).
  - `parameters` is a tuple of parameter **types**; parameter names
    are not part of the type. Names live on `Function.params`
    (`Var.name`) at the IR level.
  - `CallableSignature` in `tilefoundry.codegen.signature`
    ([codegen §4.4](./codegen.md#44-signatures)) is a separate construct, not a
    `CallableType`; its `TensorSignature` records are `(name, type: TensorType)`.

---

## 8. Tensor type convenience constructors

```python
class TensorType:
    @classmethod
    def from_shape(
        cls,
        shape: tuple,
        dtype: DType = DType.f32,
        storage: str | StorageKind = "gmem",
        layout: object = None,
    ) -> TensorType:
        """Build a plain tensor type.

        Args:
            shape: Logical tensor shape.
            dtype: Element dtype.
            storage: Abstract tensor residency.
            layout: Optional unsharded layout.

        Returns:
            The tensor type.
        """
        ...


def make_shard_tensor_type(
    shape: tuple,
    dtype: DType = DType.f32,
    storage: str | StorageKind = "gmem",
    mesh: Mesh | None = None,
    attrs: tuple = (),
) -> TensorType:
    """Build a canonical sharded tensor type.

    Args:
        shape: Logical tensor shape.
        dtype: Element dtype.
        storage: Abstract tensor residency.
        mesh: Optional sharding mesh.
        attrs: Shard attributes in mesh-axis order.

    Returns:
        The plain or canonically sharded tensor type.
    """
    ...
```

- constraints:
  - `TensorType.from_shape` MUST preserve `shape` as a tuple and pass the remaining
    fields to `TensorType`.
  - `make_shard_tensor_type` MUST return a plain tensor type (layout
    `Layout(shape)`) when `mesh` is `None` or `attrs` is empty. Otherwise it
    MUST build the layout through `ShardLayout.from_logical`. It lives in
    `ir/utils/local.py`. It is exported as `utils.make_shard_tensor_type`.

## 9. Callable type projection

```python
def callable_type_for(params, return_type: Type) -> CallableType:
    """Project parameters and a return type into a callable type.

    Args:
        params: Parameter values whose types are projected.
        return_type: Callable result type.

    Returns:
        The callable type.
    """
    ...


def callable_type_for_prim_function(fn) -> CallableType:
    """Project a TIR primitive function into a callable type.

    Args:
        fn: Primitive function to project.

    Returns:
        The callable type with a unit result.
    """
    ...
```

- constraints:
  - `callable_type_for` MUST preserve parameter order and project only each
    parameter's `.type`; parameter names are not part of `CallableType`.
  - `callable_type_for_prim_function` MUST use `TupleType.Void` as the return type.

---

## 10. Unmaterialized values

`UMAT` states that a value's residency is not decided. It does not claim that
the value is known at compile time. It does not claim that the value never
lives in memory. A shape element
read from a symbolic dimension is unmaterialized and unknown; a literal `2` is
unmaterialized and known.

Two canonical forms, and no third spelling of either:

```python
TensorType.from_umat_scalar(dtype)     # rank-0: a shape element, a dim result
TensorType.from_umat_tensor(shape, dtype) # ranked: a shape vector
```

- constraints:
  - `TensorType.storage` MUST be a `StorageKind`. There is no unset residency;
    an undecided one is `UMAT`.
  - A value whose residency is undecided MUST carry `UMAT`.
  - Shape elements and `dim.*` results MUST use `from_umat_scalar` except
    for `MeshCoord`. Its results carry `UMAT` and retain the `ShardLayout`
    with `Varying` on the mesh axes they read
    ([hir §1.3](./hir.md#13-op)).
  - Shape-vector construction sites MUST use `from_umat_tensor`. A statically
    indexed rank-0 result from a shape vector MUST use `from_umat_scalar`.
    Other ranked `Slice` views retain their derived layouts. They are not
    required to be structurally equal to `from_umat_tensor`.
  - An operand carrying `UMAT` MUST NOT be charged to a memory level by the
    residency of its own type alone. What charges it is where it is consumed
    ([analysis §1.2.1](./analysis.md#121-compute-cost)).

---

## 11. ISL interoperability

`ir.dim.isl_interop` converts IR values to isl objects and back; every analysis
service that reasons about coordinates goes through it. Within one conversion or
normalization context (one `IslParamValues` dictionary, or one Op's relations
lined up by `iterating`), one value is one isl parameter. Independent
dictionaries may name the same value differently. The dictionary maps isl
parameter name to IR value.

- constraints:
  - Every IR-to-isl conversion in `ir.dim.isl_interop` MUST be named
    `XX_to_isl_YY`, where `YY` is the isl type it returns. Each such conversion MUST take the one
    parameter dictionary `IslParamValues` (isl parameter name to IR value). Every
    isl-to-IR conversion MUST be named `isl_to_XX` and read the same dictionary.
    A conversion MUST look a leaf up by object identity. It MUST reuse the name
    the leaf already has. It MUST name a new leaf into the dictionary. The name
    MUST be one that no other value or coordinate has. A new name MUST be the
    fixed prefix `p` and a number. It MUST NOT be read off the value's own name
    or a mesh axis name. The name carries no meaning. A reader MUST NOT expect
    a particular number. Two
    distinct values sharing a `DimVar` name are two parameters. A parameter's
    stated range MUST be a constraint on the returned isl object, not a second
    record.
  - `dimension_to_isl_pw_aff(dim, values, *, coords)` MUST return one dimension
    expression as an `isl.pw_aff`. `coords` maps the identity of a value that is
    a coordinate of the space to that dimension's name. An induction variable is
    such a value. Those values are dimensions of the result, not parameters. A
    `DimFloorDiv` or `DimMod` divisor MUST have one value. A conversion reads
    that value the way it reads a constant `DimMul` operand. This includes a
    product of constants. A divisor with more than one value raises `NotImplementedError`.
    `isl_to_dimension` MUST decode an isl affine expression using `values`. An
    integer in it that an `i64` does not hold, such as the `2**63` a negated least
    `i64` divisor gives, is not decodable and raises `ValueError`, so
    normalization keeps the written form ([§4](#4-dim--symbolic-shape-dimensions)).
    `shape_to_isl_set(shape, values)` MUST return one shape's coordinate set over
    dimensions `d0` to `d{rank-1}`. A `DimVar` or rank-0 integer `Var` extent is one
    parameter for that value, bounded by the range the value states, so a stored `1 * n`
    that normalizes to `n` converts as `n`. Any other `Var` extent, such as a float, a
    boolean or a ranked one, is a `TypeError`, as for the `Var` dimension operators
    ([§4](#4-dim--symbolic-shape-dimensions)). Every `Call` extent is one opaque
    parameter for the whole extent. This includes dimension arithmetic such as `P // 4`. A
    negative static extent is an empty set and a boolean extent is a
    `TypeError`.
  - A conversion MUST raise `ValueError` when a name in `values` is also the
    name of a coordinate of the result. It MUST NOT read that parameter as the
    coordinate.
  - `layout_to_isl_map(shape, layout, values, *, divided)` MUST return the map
    from a value's logical coordinates to the flattened layout coords one unit
    holds. The map follows the regroup of [semantic-analysis §3.1](./semantic-analysis.md#31-logical-shape-to-layout-domain).
    `layout` MUST be a `ShardLayout` or a static-offset view of one; any other
    layout is a `TypeError`. The map places a `ShardLayout` whose `layout` is itself a
    `ShardLayout` layer by layer. This holds directly or as the outer of a
    static-offset `ComposedLayout(inner=None, ...)`. The map places each layer
    once, with the innermost layer's cuts outermost. This matches the
    projection of [§2.1](#21-recursive-local-projection). `divided(layer)` names
    the mesh axes of that layer whose `Split` the unit holds one part of. Each
    such mesh axis's coordinate is a `MeshCoord` parameter named into `values`. The
    parameter ranges over the mesh axis.
  - `layout_to_isl_map` MUST raise `ValueError` for static logical and layout
    sizes that differ. This check MUST run before a size-zero shape yields an
    empty map. It MUST raise the same error for a regroup that needs a symbolic
    divisor or modulus. It MUST raise the same error for a divided mode or
    mesh extent that is not static. It MUST raise the same error for mesh
    extents that do not divide their mode.
  - `dim_range(value)` MUST return conservative half-open bounds from
    `RangeMetadata` before attempting structural dimension arithmetic. A value
    with neither stored nor structurally derivable bounds returns `None`.
    Unsupported symbolic divisors remain an error rather than an unknown range.
  - A bounded non-dimension `Expr` leaf in dimension arithmetic MUST become one
    identity-deduplicated isl parameter carrying its stored bounds. An unbounded
    leaf remains an unconstrained parameter for consumers that permit one.
