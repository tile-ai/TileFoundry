# TileFoundry Spec — Codegen

Codegen turns verified, lowered `core.PrimFunction`s into a loadable artifact.
It emits per-target source. It assembles the translation unit of each target.
It links the units into one host-callable shared library.
[runtime](./runtime.md) owns the loading of that artifact as a `runtime.Module`.

```mermaid
flowchart LR
    TIR["verified <b>core.PrimFunction</b>s"]
    Emit["Target-resolved <b>CppEmitter</b>"]
    LM["<b>LinkableModule</b><br/>(per target)"]
    Link["<b>link</b>"]
    Linked["<b>LinkedModule</b><br/>artifact + metadata"]
    RM["<b>runtime.Module</b><br/>(see runtime)"]

    TIR --> Emit --> LM --> Link --> Linked
    Linked -. runtime load .-> RM
```

## 1. Pipeline

- **Input** is verified TIR for `emit="full"`. HIR `Function` signatures may
  enter codegen only with `emit="skeleton"`; HIR Ops are not emitted as bodies.
  Full emission encountering HIR reports its path and requires skeleton mode
  or prior lowering.
- `codegen.Options.emit` is `"full"` (default) or `"skeleton"` and lives in the
  compile-wide `codegen.Context`. Emitters read it through
  `emitter.program.options`.
  Skeleton emission retains function headers and replaces body statements
  with editable placeholders; target packages own their wrapper conventions.
- A module's device functions are grouped by effective topology and Target in
  source order. Each group uses the exact Target's emitter and produces one
  `LinkableModule`. All CPU entries share a group and a source file.
- The link step compiles every `LinkableModule` with its own toolchain and
  links them into one `LinkedModule` ([§4.3](#43-linkedmodule)).
- Codegen does not run passes. Codegen does not load or launch device code.
  [runtime §1.6](./runtime.md#16-compiler) owns the user-facing entry points
  (`compile` / `build` / `jit`). Codegen does not own them.
- **Host / device boundary.** A host unit invokes device code through its
  exported C ABI. A host unit MUST NOT depend on device-only types. The target-owned
  launcher reports refused launches to the host; no exception crosses that ABI.

Target packages own generator behavior, runtime type mappings and device
accessors.

## 2. Resolved code generation

Codegen base classes provide default `create` implementations; concrete Targets
bind their implementations through [target §1](./target.md#1-target).

### 2.1 Target resolution

```python
class CppEmitter(core.StmtExprVisitor[str | None]):
    @classmethod
    def create(cls, target: Target, program: Context, group: EmissionGroup) -> CppEmitter: ...

    def finish(self) -> LinkableModule: ...
```

- `link_program` MUST obtain a group's emitter through
  `group.target.resolve(CppEmitter, program, group)`, visit each function in
  group order, and call `finish()` to assemble its source.
- `CppEmitter.create` MUST raise `UnsupportedCapabilityError` with
  `<target summary>: no code generator` when the Target has no bound emitter.
  Each emitter checks its supported emission modes before writing functions.
- CPU binds `HostEmitter` and CUDA binds `CudaEmitter`. Both support
  `"full"` and `"skeleton"`. ANE assembles its own C++ source directly.
- The compile-wide context resolves the symbols, ownership, and Launch edges
  once. Unequal device Targets MUST be rejected before any emitter writes source.

### 2.2 `EmitContext`

```python
class EmitContext:
    def emit(self, line: str) -> None: ...
    def blank(self) -> None: ...
    def indent(self) -> None: ...
    def dedent(self) -> None: ...
    def source(self) -> str: ...
    def expr(self, node: Expr) -> str: ...
    def scalar(self, node: Expr) -> str: ...
    def name_for(self, var: Var) -> str: ...
    def bind(self, var: Var, value: Expr | Allocate) -> None: ...
    def bound(self, var: Var) -> Expr | Allocate | None: ...
    def frame(self) -> EmitContext: ...
```

- A context writes and indents a function's output lines. It assigns names,
  starting the generated suffixes at 1 in each function, and records each
  `LetStmt` value and `Allocate` by variable identity for `bound` queries.
- `expr` asks the emitter for text on first use of a node in the current
  frame. The frame keeps both the node and its text, keyed by node identity.
  Failed visits leave no memo entry. Operand text is generated on demand.
- `scalar` reads element zero of a stored rank-0 tensor or a tensor of
  shape `(1,)`. A rank-0 unmaterialized variable uses its reference directly.
  Other tensor shapes are refused.
- Mesh scopes and variant branches use a fresh frame with an empty expression
  memo and a copy of the enclosing indentation depth. All frames in a function
  share the output, name and binding state, and kernel parameters.
  Target-specific contexts may also carry scoped state such as CUDA mesh aliases.

### 2.3 `CppEmitter`

- An emitter visits each function with a fresh context obtained from
  `context()` and collects its completed `LinkableFunction`. `finish()`
  returns the group's `LinkableModule`.
- Target-specific methods own structural emission. `LauncherEmitter` writes
  the C ABI declaration. The device launcher emitter uses the same parameter
  list for the definition, including the unit ids and launch geometry.
- The emitter looks up Op handlers using the concrete Target and Op classes.
  [visitor-registry §6](./visitor-registry.md#6-instance-3--codegen) owns dispatch.
- `CppEmitter` writes a `For` index as an
  `int` when an `int` holds the start, the stop and the step its bounds allow,
  and every value the index can take: every value from the least start to one
  below the greatest stop, and that value plus the greatest step after the last
  round. Otherwise the index is an `int64_t`. When that last increment may pass
  an `int64_t` or the bounds are not known, the loop steps by `next_index`
  ([runtime §2.1.2](./runtime.md#212-cpuintegerh)), which ends it at the stop
  instead, so it runs the rounds the IR's loop runs. A step below 1 at run
  time is an error ([tir §1.2](./tir.md#12-structural-stmts-ircore)) that the
  loop does not check, as a zero divisor is not checked, so the index values
  above count only the steps of at least 1 that its bounds allow.
  An unsigned start, stop or step is cast to the index type.
- Dimension arithmetic computes what the IR computes, in one renderer that
  every emitter of a scalar dimension shares. It is each call `dim_range`
  reads as dimension arithmetic: a `Dim*` call, or a rank-0 integer `Binary`
  of the same kind. A step is written in `int` only
  when the bounds of its operands and its result fit one, and in `int64_t`
  otherwise. `DimFloorDiv` and `DimMod` are the truncating `/` and `%` only
  when the dividend is bounded below by 0 and the divisor by 1; otherwise they
  call `floor_div` and `floor_mod` ([runtime §2.1.2](./runtime.md#212-cpuintegerh)).
  An operand of an unsigned dtype is cast to the step's type, so no step is
  computed unsigned. A scalar comparison of two integers compares their values:
  an unsigned operand is cast to `int` when both operands are bounded within one,
  else to `int64_t`. Each of those emitters writes an integer constant through
  `integer_literal`, as a literal of a signed type that holds it. The least
  `i64` has no such literal and is written `(-9223372036854775807LL - 1)`. A
  constant past an `i64` is refused.
  Every bound is the range `dim_range` gives
  ([types §11](./types.md#11-isl-interoperability)). A value it gives none,
  such as a quotient by a divisor that is not one constant, is not bounded. The
  code computes the IR's value wherever each step's value fits an `i64`. A
  step whose value does not, such as the least `i64` divided by -1, is past
  the `i64` a dimension is ([types §4](./types.md#4-dim--symbolic-shape-dimensions)),
  and the code does not check for it.
- `LetStmt` renders the value and writes one `auto` declaration.
  Target-specific structural methods own allocation and mesh scope emission.

### 2.4 Effect Op dispatch

Effect Ops such as `Copy` and `Fill` appear in Stmt position as
`Evaluate(op, args)`. The walker dispatches on `type(callable)` through the
handler registry.

## 3. Runtime-owned op dispatch

Target runtime contracts own dispatch between their layout-specific
implementations. Core only dispatches IR nodes to registered target handlers;
it MUST NOT select a target's runtime implementation tier.

## 4. Codegen products

### 4.1 Source assembly

An emitter writes the functions in its group. `finish()` assembles the file
preamble, declarations, and definitions in that order. For a CUDA skeleton,
the device body definitions precede the kernel and launcher definitions.
The preamble carries includes, macros, and template specializations. It defines
device state only where a function uses it. External declarations that reserve
no storage may appear in every source file.

### 4.2 `LinkableFunction` and `LinkableModule`

Defined in `codegen/linkable_function.py` and `codegen/linkable_module.py`.

```python
class LinkableFunction:
    name: str
    declaration: str
    definition: str

class LinkableModule:
    target: str
    language: str
    preamble: str
    functions: tuple[LinkableFunction, ...]

    @property
    def source(self) -> str: ...

    def link(self, project: CMakeProject) -> None: ...
```

- A `LinkableFunction` records the IR name and the declaration and definition
  text. A function with no separate declaration uses an empty string.
- `target` is the generator/linker backend label, and `language` is its source
  extension. `source` joins the preamble, nonempty declarations, and nonempty
  definitions in that order, preserving function order within each part.
- The default `link(project)` adds the source as `<target>_<index>.<language>`.
  The CPU implementation uses `host.cpp`. A backend may override `link` to
  supply its compiler options, language support, and runtime include paths.

### 4.3 `LinkedModule`

The link output: a loadable artifact plus the host-visible metadata the loader
needs. Defined in `codegen/linked_module.py`.
`codegen/linked_function.py` separates each registration name from its C++ host
signature:

```python
class LinkedFunction:
    """One linked function's registration name and host signature.

    Attributes:
        name: attribute; the dotted registration name.
        signature: attribute; the host C++ calling convention and name.
    """

    name: str
    signature: CallableSignature

class LinkedModule:
    """Linked library plus its exported functions.

    Attributes:
        library_path: attribute; produced shared-library path.
        source: attribute; assembled host and device source.
        functions: attribute; the linked functions exported by the library.
    """

    library_path: Path
    source: str
    functions: tuple[LinkedFunction, ...]
```

- constraints:
  - `LinkedFunction.name` MUST be the dotted registration name;
    `signature` MUST retain the host C++ calling convention and its C++ name
    ([§4.4](#44-signatures)). `LinkedFunction.create` builds this pair from a resolved `FunctionSymbol`.
  - `LinkedModule.functions` MUST list all CPU hosts on the Module's call paths.
    It MUST put the `Module.entry` host first when present. The loader binds the
    first host ([runtime §1.4](./runtime.md#14-runtimeloaderpy)).
  - MUST carry the assembled host + device source — the diagnostic source the
    runtime exposes as `runtime.Module.source` ([runtime](./runtime.md)).

`codegen/link_module.py` exposes the whole-program and translation-unit entries:

```python
def link_program(
    mod: core.Module, *, workdir: str | Path,
    options: Options = Options(),
) -> LinkedModule: ...


def link_modules(
    modules: tuple[LinkableModule, ...], *, workdir: str | Path,
    lib_name: str, functions: tuple[LinkedFunction, ...], host: Target, host_cxx: str = "g++",
) -> LinkedModule: ...


class CMakeProject:
    def __init__(self, workdir: str | Path, lib_name: str, host_cxx: str = "g++") -> None: ...
    def add_source(self, name: str, text: str) -> None: ...
    def enable_language(self, language: str) -> None: ...
    def include(self, *dirs) -> None: ...
    def append(self, cmake_text: str) -> None: ...
    def build(self, functions: tuple[LinkedFunction, ...]) -> LinkedModule: ...
```

- constraints:
  - `link_program` MUST emit one `LinkableModule` per device context group.
    It MUST combine all selected CPU entries into one host group and
    one `host.cpp`.
  - `link_modules` MUST create one `CMakeProject`, invoke each module's
    `link(project)`, then call `host.resolve(LinkedModule, project, functions)`.
    The default `LinkedModule.create` MUST call `project.build(functions)`; it
    MUST NOT select a backend's toolchain by Target type. Per-export metadata
    comes from the entry Target's `resolve(LinkedFunction, symbol)`.
  - `CMakeProject` MUST write unique source names, collect enabled languages and
    include directories, and append target-owned CMake commands. Its `sources`
    mapping MUST preserve source insertion order. Reusing a source name MUST
    fail rather than overwrite the previous unit.
  - Core MUST assemble one CMake project and run one configure/build sequence.
    Compiler launcher settings such as ccache MUST remain effective. Backend
    `LinkableModule` subclasses own compiler flags and include directories.
  - Each target MUST directly include its packaged runtime header. Runtime
    include directories MUST be located through `importlib.resources`.

`link_program` emits and links all CPU hosts on the Module's call paths without
loading, placing the `Module.entry` host first when present, with launcher
declarations deduplicated. Sources are written directly in `workdir`; the
library is `workdir/build/lib<root Module name>.so`. The concrete compiler
commands are not part of the contract. `build()` chooses a fresh work directory
([runtime §1.6](./runtime.md#16-compiler)); the scaffold command chooses its
output directory ([cli](./cli.md#scaffold)).

### 4.4 Signatures

The runtime uses signatures to describe compiled entries and their arguments.

```python
class TensorSignature:
    name: str
    type: TensorType

class UnitIdSignature:
    name: str
    topology: str

class CallableSignature:
    name: str
    params: tuple[TensorSignature, ...] = ()
    output_count: int = 0
    leading: tuple[UnitIdSignature, ...] = ()
```

- constraints:
  - `params` lists tensors in declaration order. `output_count` counts the
    trailing outputs. `input_count` is `len(params) - output_count`;
    `input_params` and `output_params` are the corresponding slices.
  - A `TensorSignature` retains its IR `TensorType`. Source emitters read
    the `DimVar` axes directly from each parameter's type and pass those
    extents beside the pointer in the launcher ABI.
  - `function_path(root, fn)` MUST return the root Module name followed by the
    segments of the first DFS call path for each definition. Child
    segments are slot keys and, for indexed slots, decimal indices. Variant paths add
    the display name or `v<index>` when absent. A function outside the tree
    MUST be rejected.
  - `mangle(root, fn)` MUST be the unique source of generated function-symbol
    roots: `tilefoundry_` followed by encoded path segments. C identifier
    segments retain decimal length followed by spelling. Pure decimal index
    segments use `I<decimal length>_<digits>`; all other segments raise with the
    segment and complete path. The `I` tag distinguishes indices from identifier
    length prefixes, and the underscore delimits an index's length before its
    fixed-length payload, keeping the encoding injective.
  - `export_name(root, fn)` MUST join this same path with dots. For each HIR
    call path it equals `<root name>.<call path>`.
  - function paths reuse the IR definition traversal
    ([core-ir §1](./core-ir.md#1-module)): each definition is visited once at
    its first DFS call path, including index segments. These naming functions
    live in `codegen/context_builder.py`, which produces `FunctionSymbol`
    identities. Target conventions receive the resolved symbol and target;
    they MAY append target-owned suffixes but MUST NOT reconstruct paths.
    CPU functions use the mangled root.
  - parameters codegen inserts (`tilefoundry_placement`,
    `tilefoundry_<topology>_unit_id`) and unit-owned state MUST carry the
    `tilefoundry_` prefix. Their spellings belong to their respective targets.
  - host wrappers use `export_name(root, fn)` registration names, registering
    through `Function::SetGlobal` with override enabled.
  - User parameter names are used verbatim. They MUST be C identifiers. They
    MUST NOT be C++ keywords. They MUST NOT start with `tilefoundry_`. They MUST
    NOT collide with another parameter. They MUST NOT collide with a derived
    view name (`<name>_tensor`, each dynamic `<name>_shape_<axis>`, or a sharded
    parameter's `<name>_mesh`). Errors name
    the function path and parameter.
  - The loader combines the TVM FFI registration name with the
    `LinkedFunction.signature` to obtain the runtime entry. Each leading
    argument names the topology whose unit id the host reads from a
    `Placement` ([shard §5](./shard.md#5-mesh)).

```python
def unit_id_params(
    module: core.Module, target: Target
) -> tuple[UnitIdSignature, ...]:
    """The ids a call into *module* has to carry for *target* to run it."""
    ...


class FunctionSymbolTable:
    """Separate IR and generated-name namespaces shared by every emitter."""

    by_function: Mapping[int, FunctionSymbol]
```

`build_context(module, options)` in `codegen/context_builder.py` builds the table once
per compile and holds it as `codegen.Context.symbols`. A `FunctionSymbol` pairs one
function with its `symbol`, `export_name`, `owner`, `target`, and resolved
`params`. CPU entries also carry their runtime `callable`.

- constraints:
  - `unit_id_params` is the one place that asks which topology levels supply
    their own unit ids. These are the topology levels whose `TopologyFacts`
    entry is `from_target` ([target §1](./target.md#1-target)). The result keeps
    only the topology levels that the module's program names. A topology level
    stated that way has no register that the device can read. Its id arrives
    with the call.
  - `FunctionSymbolTable.by_function` keys CPU and device functions, including
    variants, by `id(fn)`. For HIR callees, the resolved parameters are the
    variables forwarded by `Launch`. The emitter reads the symbol and
    parameters when it writes the function header and launcher.
  - Launch edges retain the caller, callee, and resolved geometry. The
    CUDA kernel selects its prototype's variants
    ([§5](#5-specialization-dispatch)).

## 5. Specialization dispatch

A specialization prototype and its variants compile to one symbol, and which
variant runs is decided on the device.

- constraints:
  - The variants of one prototype MUST agree on launch geometry. A translation
    unit states its program dimensions once for every kernel in it
    ([target](./target.md)). Thus variants that disagree on geometry cannot
    share one unit. A launch can express no other difference between variants.
  - The geometry is one. The host MUST NOT choose between variants. The host
    writes the one call that the symbol table names ([§4.4](#44-signatures)). There
    is no host-side chain over N launchers and no per-variant launcher.
  - The prototype's kernel holds every variant as a branch, taken on the extent
    the call already carries -- the parameter the open axis expands into. A
    shape outside every variant's range is a call-contract violation and the
    kernel traps.
