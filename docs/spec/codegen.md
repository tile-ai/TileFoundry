# TileFoundry Spec — Codegen

Codegen turns verified, lowered `core.PrimFunction`s into a loadable artifact.
It writes C++ for each target, then links it into one host-callable shared library.
[runtime](./runtime.md) owns the loading of that artifact as a `runtime.Module`.

```mermaid
flowchart LR
    M["<b>core.Module</b><br/>holds PrimFunctions"]
    LM["<b>LinkableModule</b><br/>holds LinkableFunctions"]
    LD["<b>LinkedModule</b><br/>holds LinkedFunctions"]
    RM["<b>runtime.Module</b><br/>(see runtime)"]

    M -- "build_module" --> LM -- "link_module" --> LD
    LD -. runtime load .-> RM
```

## 1. Pipeline

### 1.1 Execution flow

A Module that holds functions becomes a linkable Module that holds linkable
functions, and then a linked Module that holds linked functions.

```text
build_module(root) -> LinkableModule, ...
  for each Module that holds device functions, then for all host entries together:
    for each function it holds:
      build_function(function)   = target.resolve(LinkableFunction, ...)
    target.resolve(LinkableModule, root, functions)

link_module(modules) -> LinkedModule
  for each LinkableModule: module.link(project)
  for each exported function: target.resolve(LinkedFunction, function)
  target.resolve(LinkedModule, project, functions)
```

- Every target takes this path. `build_module` and `link_module` are the only
  copy of the flow, and they MUST NOT test which target they run for.
- A target takes part by binding its own subclasses of four classes
  ([target §1](./target.md#1-target)):

| Class | Its `create` | A target adds |
|---|---|---|
| `LinkableFunction` | writes one function | what its module has to know about it |
| `LinkableModule` | writes the preamble around the functions | compiler settings, in `link` |
| `LinkedFunction` | states one export | |
| `LinkedModule` | builds the project | |

- How a target writes a function is its own matter. CPU and CUDA visit it with a
  `CppEmitter` ([§2](#2-resolved-code-generation)). ANE assembles an image.
- Device functions are built before the host entries that launch them. `written`
  maps each function object to its `LinkableFunction`, so a `Launch` finds the
  launcher of its callee there: `written[core.resolve(ctx.module, launch.args[0])]`.
  A child Module that two slots name is one object. Its functions are built once,
  under the first path.
- `ctx` is the `valuation.Context` that `collect_functions` gives for the
  function: the Module that holds it and its effective topologies.
- Codegen does not run passes. Codegen does not load or launch device code.
  [runtime §1.6](./runtime.md#16-compiler) owns the user-facing entry points
  (`compile` / `build` / `jit`). Codegen does not own them.

### 1.2 Design rules

These rules keep one answer to each question. A change to codegen MUST keep them.

1. **TIR is the only input.** Codegen has no emission mode and never sees HIR. An
   HIR function MUST be refused with its path. A command that needs other output,
   such as `scaffold`, changes what lowering writes and then runs the same codegen.
2. **The IR is the only record of the program.** Codegen MUST NOT keep a table or a
   class that repeats what the IR states. The callee of a call comes from
   `core.resolve`, the parameters and the target from the function, the grid and
   the block from the `Launch`, and the topologies from `ctx`. A copy can
   disagree with the IR, and then the code is wrong without an error.
3. **A written function is a `LinkableFunction`.** It is the only place that holds
   the name, the declaration and the signature of a function. A caller reads
   the `LinkableFunction` of its callee. It MUST NOT build that text again. A target
   that needs to keep more extends the class; it MUST NOT add a table beside it.
4. **An emitter only visits one function.** One visit method writes one kind of
   node, from its first line to its last. A function outside the emitter MUST NOT
   receive a visit method as a callback. The state of a function lives in its
   `EmitContext`. An emitter keeps no state between functions.
5. **Each difference has one place.** A target extends the four classes above. A
   language structure, such as `MeshScope`, `Allocate` or `PrimFunction`, is a
   visit method of the target's emitter. An Op is a handler `(node, ctx)` in the
   registry ([visitor-registry §6](./visitor-registry.md#6-instance-3--codegen)).
6. **The verifier refuses an invalid program; codegen refuses only valid TIR that it
   cannot write.** Codegen MUST refuse it with an error. It MUST NOT write code
   whose result differs from the IR.

**Host / device boundary.** A host source invokes device code through its
exported C ABI. It MUST NOT depend on device-only types. The target-owned
launcher reports refused launches to the host; no exception crosses that ABI.

Target packages own generator behavior, runtime type mappings and device
accessors.

## 2. Resolved code generation

Codegen base classes provide `create`; concrete Targets
bind their implementations through [target §1](./target.md#1-target).

### 2.1 Target resolution

```python
def build_function(
    root: core.Module, ref: FunctionRef, ctx: valuation.Context, written: dict[int, LinkableFunction]
) -> LinkableFunction: ...

def build_module(root: core.Module) -> tuple[LinkableModule, ...]: ...
```

- `build_function` MUST obtain the function through
  `target.resolve(LinkableFunction, ctx, name, symbol, written)`, where *target* is
  the target of the function.
- `build_module` MUST return one `LinkableModule` for each Module that holds
  device functions, then one for all host entries. The root `Module.entry` MUST
  come first in its own group, whether device or host. If it is a device
  function, its group MUST precede the other device groups.
- `LinkableFunction.create` and `LinkableModule.create` MUST raise
  `UnsupportedCapabilityError` with `<target summary>: no code generator` when the
  Target binds none.
- A program MUST have exactly one device Target. Another count MUST be refused
  before any function is built.

### 2.2 `EmitContext`

```python
class EmitContext:
    symbol: str
    module: core.Module | None
    unit_ids: tuple[UnitIdSignature, ...]

    def emit(self, line: str) -> None: ...
    def emit_declaration(self, var: Var, text: str) -> None: ...
    def emit_call(self, callee: str, *operands: Expr | str) -> None: ...
    def cpp_scope(self, header: str = "") -> ContextManager[None]: ...
    def source(self) -> str: ...
    def expr(self, node: Expr) -> str: ...
    def scalar(self, node: Expr) -> str: ...
    def name_for(self, var: Var) -> str: ...
```

- `symbol` is the root of the C++ names of the function, `module` the Module that
  holds it, and `unit_ids` the ids a call has to carry. All are empty when a test
  writes one statement alone.
- Each C++ function uses one context for its output lines and variable names.
  Generated name suffixes start at 1 in each function.
- `emit_declaration` writes `auto <name> = <text>;` using the variable's C++ name.
- `emit_call` writes a C++ call statement. Each operand is an IR expression
  rendered through `expr` or C++ text inserted as supplied.
- `cpp_scope` writes the header and braces and indents the enclosed lines.
  An empty header writes an opening brace alone. An `else` or `else if`
  header follows the preceding closing brace on the same line.
- `expr` asks the emitter for operand text on demand.
- `scalar` reads element zero of a stored rank-0 tensor or a tensor of
  shape `(1,)`. A rank-0 unmaterialized variable uses its reference directly.
  Other tensor shapes are refused.

### 2.3 `CppEmitter`

- `write(fn, **state)` visits one function with a fresh context and returns that
  context, which holds the text.
- A function whose body is empty is written with its parameters bound and one
  `// TODO: <name>` line, so a scaffolded kernel can be edited there.
- Target-specific methods own structural emission. `LauncherEmitter` writes
  the C ABI declaration. The device launcher emitter uses the same parameter
  list for the definition, including the launch geometry.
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

A `LinkableModule` holds the file preamble, then its declarations, then its
definitions.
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
    function: PrimFunction | None = None
    signature: CallableSignature | None = None
    exported: bool = False

    @classmethod
    def create(cls, target, ctx, name, symbol, written) -> LinkableFunction: ...

class LinkableModule:
    target: str
    language: str
    preamble: str
    functions: tuple[LinkableFunction, ...]

    @classmethod
    def create(cls, target, root, functions) -> LinkableModule: ...

    @property
    def source(self) -> str: ...

    def link(self, project: CMakeProject) -> None: ...
```

- `name` is what the program calls the function: its dotted path from the root
  ([§4.4](#44-signatures)). `declaration` is what a caller has to see. A function
  with no separate declaration uses an empty string. `signature` states how C++
  calls it: the launcher of a kernel, or a host entry itself. `exported` is true
  for a function that the library registers. `function` is the IR function.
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
    ([§4.4](#44-signatures)). `LinkedFunction.create` takes both
    from the exported `LinkableFunction`.
  - `LinkedModule.functions` MUST list the exported functions in linkable
    module order. If `Module.entry` is exported, it MUST appear first. The
    loader binds the first export ([runtime §1.4](./runtime.md#14-runtimeloaderpy)).
  - MUST carry the assembled host + device source — the diagnostic source the
    runtime exposes as `runtime.Module.source` ([runtime](./runtime.md)).

`codegen/link_module.py` owns the link step:

```python
def link_module(modules: tuple[LinkableModule, ...], *, workdir: str | Path, name: str) -> LinkedModule: ...


class CMakeProject:
    def __init__(self, workdir: str | Path, lib_name: str) -> None: ...
    def add_source(self, name: str, text: str) -> None: ...
    def enable_language(self, language: str) -> None: ...
    def use_host_compiler(self, compiler: str) -> None: ...
    def include(self, *dirs) -> None: ...
    def append(self, cmake_text: str) -> None: ...
    def build(self, functions: tuple[LinkedFunction, ...]) -> LinkedModule: ...
```

- constraints:
  - `link_module` MUST create one `CMakeProject`, invoke each module's
    `link(project)`, then call `target.resolve(LinkedModule, project, functions)`, where
    *target* is the target of the first exported function. A program that exports
    no function MUST be refused.
    The default `LinkedModule.create` MUST call `project.build(functions)`; it
    MUST NOT select a backend's toolchain by Target type. A `LinkableModule` that needs
    another host compiler states it with `use_host_compiler` in its `link`.
  - `CMakeProject` MUST write unique source names, collect enabled languages and
    include directories, and append target-owned CMake commands. Its `sources`
    mapping MUST preserve source insertion order. Reusing a source name MUST
    fail rather than overwrite the previous unit.
  - Core MUST assemble one CMake project and run one configure/build sequence.
    Compiler launcher settings such as ccache MUST remain effective. Backend
    `LinkableModule` subclasses own compiler flags and include directories.
  - Each target MUST directly include its packaged runtime header. Runtime
    include directories MUST be located through `importlib.resources`.

Launcher declarations are deduplicated in the host source. Sources are written directly in `workdir`; the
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
    unit_ids: tuple[UnitIdSignature, ...] = ()
```

- constraints:
  - `params` lists tensors in declaration order, omitting opaque object
    parameters. Launchers pass objects as `const void*`; CPU launch passes
    their addresses without tensor storage checks. Host value emitters may
    request headers and object declaration spellings through the CPU context.
    `output_count` counts the
    trailing outputs. `input_count` is `len(params) - output_count`;
    `input_params` and `output_params` are the corresponding slices.
  - A `TensorSignature` retains its IR `TensorType`. Source emitters read
    the `DimVar` axes directly from each parameter's type and pass those
    extents beside the pointer in the launcher ABI.
  - A mode that a mesh axis of a topology in `unit_ids` splits can have a `DimVar` stride. The
    Tensor argument carries the value. After the axes of its shape, it has one axis of extent one
    for each such mesh axis, in mesh axis order, and its stride is the value. Source emitters pass
    the value beside the pointer, as they pass an extent.
  - `mangle(root, ref)` MUST be the unique source of generated function-symbol
    roots: `tilefoundry_` followed by the encoded root Module name, path segments
    and function name of the `FunctionRef`. Functions of different Modules may
    share a name, so the path is part of the symbol. C identifier
    segments retain decimal length followed by spelling. Pure decimal index
    segments use `I<decimal length>_<digits>`; all other segments raise with the
    segment and complete path. The `I` tag distinguishes indices from identifier
    length prefixes, and the underscore delimits an index's length before its
    fixed-length payload, keeping the encoding injective.
  - `export_name(root, ref, fn)` MUST be the root Module name and the path of the
    function as the Modules define it, joined with dots. A host entry that
    `InsertHostEntryPass` adds answers for the function it launches, so it uses the
    path of that function, which the pass keeps in `display_name`
    ([passes §7.3](./passes.md#73-inserthostentrypass)).
  - A `FunctionRef` is the key that `collect_functions` gives each definition: its
    first DFS call path ([core-ir §1](./core-ir.md#1-module)). A variant is a branch
    of its prototype's kernel and has no symbol. Targets MAY append target-owned
    suffixes to a symbol root but MUST NOT build paths.
  - names codegen inserts and unit-owned state MUST carry the `tilefoundry_` prefix. Their spellings belong to their respective targets.
  - host wrappers use `export_name` registration names, registering
    through `Function::SetGlobal` with override enabled.
  - User parameter names are used verbatim. They MUST be C identifiers. They
    MUST NOT be C++ keywords. They MUST NOT start with `tilefoundry_`. They MUST
    NOT collide with another parameter. They MUST NOT collide with a derived
    view name (`<name>_tensor` or each dynamic `<name>_shape_<axis>`). Errors name
    the function path and parameter.
  - The loader combines the TVM FFI registration name with the
    `LinkedFunction.signature` to obtain the runtime entry. Each entry of
    `unit_ids` names a topology whose unit id the host reads from a `Placement`
    ([shard §5](./shard.md#5-mesh)). Its `name` is the registration name of the
    function that writes the id. `load` calls it. No launch carries an id.

```python
def unit_id_signatures(
    name: str, topologies: tuple[Topology, ...], target: Target
) -> tuple[UnitIdSignature, ...]:
    """The ids to load for *target* to run the kernel *name* of *topologies*."""
    ...

```

- constraints:
  - `unit_id_signatures` is the one place that asks which topology levels supply
    their own unit ids. These are the topology levels whose `TopologyFacts`
    entry is `from_target` ([target §1](./target.md#1-target)). The result keeps
    only the topology levels that the function's Module declares. A topology level
    stated that way has no register that the device can read. `load`
    writes its id. The name of the function that writes it is the path of the
    kernel's Module and `tilefoundry_<topology>_unit_id`.

## 5. Specialization dispatch

A specialization prototype and its variants compile to one symbol, and which
variant runs is decided on the device.

- constraints:
  - The variants of one prototype MUST agree on launch geometry. A translation
    unit states its program dimensions once for every kernel in it
    ([target](./target.md)), and reads them from the `Launch` statements of those
    kernels. Launches that disagree on geometry cannot share one translation unit
    and MUST be refused. A launch can express no other difference between variants.
  - The geometry is one. The host MUST NOT choose between variants. The host
    writes one call to the prototype's launcher. There
    is no host-side chain over N launchers and no per-variant launcher.
  - The prototype's kernel holds every variant as a branch, taken on the extent
    the call already carries -- the parameter the open axis expands into. A
    shape outside every variant's range is a call-contract violation and the
    kernel traps.


CPU Copy emission delegates device tensors through the existing codegen
registry to the program's unique device Target, taken from the written device
functions. The device emitter receives the host Context and supplies the copy
call and error handling; core contains no device-specific API names. Unsupported
forms MUST fail during codegen.
