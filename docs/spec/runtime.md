# TileFoundry Spec — Runtime

This spec owns the Python runtime contract outside the IR compile pipeline
and the packaged CPU runtime headers. Target packages own their device runtime
contracts.

## 1. Python Runtime Surface

The sections are one per file, and a file with more than one class states each
under its own heading. The script `scripts/runtime_spec_surface.py` reads each signature block out of that file. It writes the block into its `<!-- generated -->` region. A file's `__all__` is what the spec states. The spec states a docstring in its own words.

### 1.1 `runtime/module.py`

An ir `Module` is the semantic definition: its @func bodies run in the evaluator. A `runtime.Module` is the runtime instance: it holds kernel bodies. The two are twins. They have the same `name`, the same child tree, and the same `entry`. `@runtime.module` / `@runtime.func`
(`tilefoundry.runtime.decorator`, below) build one twin mechanically from the
other, validated one-to-one at decoration time. The correspondence is held by
comparing the two numerically ([§1.9](#19-runtimemeasurepy)) against bounds the
comparison's caller states; a `runtime.Module` never runs the HIR evaluator.

#### `runtime.Module`

<!-- generated: py-module-Module -->
```python
# src/tilefoundry/runtime/module.py
class Module:
    name: str
    entry: str | None
    children: dict[str, Module | tuple[Module, ...]]
    module: "ir_core.Module | None" = None

    def __init__(
        self,
        name: str,
        entry: str | None = None,
        children: dict[str, Module | tuple[Module, ...]] | None = None,
    ) -> None: ...

    def forward(self, *args): ...

    def __call__(self, *args): ...

    def load(self, resource: Resource, *, placement: "types.Placement | None" = None) -> None: ...
```
<!-- /generated -->

- constraints:
  - the base class is authored like a `torch.nn.Module`: subclass it, build
    the child tree in `__init__` (children registered via `children=`), write
    the composition in `forward`. Function bodies are `runtime.Function`
    attributes called from `forward`. `@runtime.module` (below) generates
    this subclass mechanically from a semantic `Module`. This is the normal
    authoring path. A direct subclass is available for special cases
    (e.g. `CompiledModule`, below).
  - `load(resource, *, placement=None)` (base class) recurses into each child. A single slot uses `resource.subtree(key)`. Each indexed instance uses `resource.subtree(key).subtree(str(i))`. Every child receives the same *placement*. The base class itself resolves nothing. One process is one unit throughout the tree it loads. A child MUST NOT receive a placement of its own.
  - a twin with a sharded weight and no *placement* MUST refuse to read it.
    Nothing else in the system says which of the mesh's units this process
    holds. Returning the whole tensor would silently give every unit
    every other unit's data ([§1.10](#110-shardtensor)).
    Weight prefixes follow module paths, matching ir attribute addressing.
    Lifecycle: construct (structure) → `load` (remember source) → call. A
    `runtime.Module` does **not** run `prepare`; it loads straight from the
    directory the semantic side prepared ([§1.3](#13-runtimedecoratorpy)).
  - correspondence contract: the twin's `forward` and the semantic
    `evaluate(LoadedModule, ...)` MUST agree on the same inputs. `measure.check` judges this against stated bounds ([§1.9](#19-runtimemeasurepy)).
  - `module` names the authored `Module` that generated a twin. A caller that holds an implementation reaches the Module that judges it. A
    `runtime.Module` that stands for no single authored Module MUST report `None` rather than a chosen value. Examples are a compiled entry and a hand-written subclass. A caller that needs one MUST refuse instead of substituting.
  - `module` is therefore reserved on a twin. So are `bound`, `resource`,
    `placement`, `setup`, `to_local`, `from_local` and `weight_of`. A
    generated twin keeps its own state and helpers under these names. An authored `Module`
    MAY name a function, child or method `module`. A generated twin binds
    each of those as an attribute, which would shadow the field.
    `@runtime.module` MUST reject such a Module at decoration, so that no twin has a field that answers something else.
  - the base class holds no weights or resource.
  - a twin has two origins. A compiled twin comes from `tilefoundry.build` / `compile` / `jit` →
    `LinkedModule`. The loader binds a `CompiledModule` (a `runtime.Module`,
    not a `runtime.Function`) ([§1.4](#14-runtimeloaderpy)). A handwritten twin is a `@runtime.module`
    class (below). It loads from a prepared checkpoint directory via a
    `runtime.Resource` ([§1.8](#18-runtimeresourcepy)).

#### `CompiledModule`

<!-- generated: py-module-CompiledModule -->
```python
# src/tilefoundry/runtime/module.py
class CompiledModule(Module):
    def __init__(
        self, type: codegen.CallableSignature, fn: Callable, library_path: Path
    ) -> None: ...

    @classmethod
    def create(cls, target, linked: codegen.LinkedModule) -> CompiledModule: ...

    @classmethod
    def from_library(
        cls, path: str | Path, type: codegen.CallableSignature | None = None
    ) -> CompiledModule: ...

    def export_library(self, path: str | Path) -> None: ...

    def load(self, resource: Resource, *, placement: "types.Placement | None" = None) -> None: ...

    def unit_ids(self) -> tuple: ...

    def stride_variables(self, param: codegen.TensorSignature) -> "tuple[expr.DimVar, ...]": ...

    def piece(self, param: codegen.TensorSignature, arg, strides: dict[str, int]): ...

    def forward(self, *args): ...

    def alloc_outputs(self, args) -> tuple: ...
```
<!-- /generated -->

`CompiledModule.forward(*args)` uses the out-param ABI (`type.output_count`
trailing params are outputs):

- **Auto-alloc**: `len(args) == type.input_count` — allocates the outputs on
  the device of the first `torch.Tensor` among the inputs, calls the entry,
  returns result(s). With no `torch.Tensor` input it raises `TypeError`.
- **Pre-alloc**: `len(args) == len(type.params)` — uses the provided output
  tensors and returns them. Any other argument count raises `TypeError`.
- **Return**: single output → bare tensor; multiple outputs → `tuple`.
- **Unit ids**: when `type.leading` is non-empty, the call passes the unit ids of those topologies
  ahead of the arguments. It reads them from the `Placement` given to `load`. With no `Placement` the call raises `ValueError`.
- **`ShardTensor`**: the call passes the piece that the `Placement` holds. It reads each value of
  `type.strides` from the type of the `ShardTensor`. The shape, the dtype, the layout of the piece, and
  the split and stride of each unit of `type.leading` MUST be equal to those of the parameter. The
  parameter MUST have a static extent on each axis that `type.leading` splits. A parameter whose type
  has a stride of `type.strides` takes only a `ShardTensor`, also when it is an output. Else the call
  raises `ValueError`.

Output shape and dtype come from `CallableSignature.output_params` (set by
codegen from lowered IR, never guessed at runtime). This convention is specific
to `CompiledModule`; other `runtime.Module.forward` implementations are not
bound by it.

- **Create**: `create(target, linked)` loads the library of a `LinkedModule` and binds
  its first export. A Target whose entries need more state binds its own subclass.
- **Export**: `export_library(path)` copies the shared library to `path` and writes
  the entry's `CallableSignature` beside it. The signature is pickled to `<path>.pkl`.
- **Reload**: `cls.from_library(path)` reads that signature and binds the entry as
  the loader does ([§1.4](#14-runtimeloaderpy)). The caller picks the class; a
  subclass's extra state comes from its own library.

### 1.2 `runtime/function.py`

`runtime.Function` is the **base class** for a node's function body; a body
subclasses it and overrides `__call__`. A handwritten torch or another implementation
implementation takes whatever it needs (converted weights, caches) at
construction and returns its value(s) directly. `runtime.Function.type` is the
`CallableSignature` codegen produced for that function
([codegen §4.4](./codegen.md#44-signatures)).

<!-- generated: py-function -->
```python
# src/tilefoundry/runtime/function.py
class Function:
    def __init__(self, type: codegen.CallableSignature) -> None: ...

    def __call__(self, *args): ...
```
<!-- /generated -->

- constraints:
  - the base `__call__` raises; every usable body is a subclass. Agents may
    write any subclass whose `__call__` runs (torch or another implementation / …).
  - codegen produces the signature, and the runtime takes it as input. [codegen §4.4](./codegen.md#44-signatures) defines it. This spec MUST NOT redefine it.

### 1.3 `runtime/decorator.py`

<!-- generated: py-decorator -->
```python
# src/tilefoundry/runtime/decorator.py
def func(fn: Callable) -> Callable: ...


def module(sem: ir_core.Module) -> Callable[[type], type]: ...
```
<!-- /generated -->

A weight's converter is registered **per weight**, not per module:
`@<compute_fn>.converter("<weight_name>")` decorates a throwaway `def` and
registers it on the base function's `converters`
([parser §3](./parser.md#3-implementation-overview)). Its parameters are
the raw-checkpoint names, annotated like any `@func` parameter; it returns
exactly the one declared `ConstTensor`'s shape / dtype. A weight needing no
transform has no converter. Two converters registered for the same weight
name is an error.

A converter is an HIR body like any other and MAY reach another node's function.

`load` and `prepare` are methods on the IR `Module` owned by
[core-ir §1](./core-ir.md#1-module). Execution of a loaded reading is entered
through `interfaces.evaluator.evaluate`; this section defines that runtime-facing behavior
and the distinct loaded view:

```python
class LoadedModule:
    """Bind one reading of an IR Module to its resource."""

    module: core.Module
    resource: object  # a runtime.Resource
    children: dict[str, LoadedModule | tuple[LoadedModule, ...]]
    target: Target | None
    topologies: tuple[Topology, ...]
    path: str
```

`LoadedModule` is a frozen resource binding: it stores no tensors. Attribute
access resolves each name as follows. A function becomes another callable `LoadedModule` whose `entry`
names that function. A single child becomes its reading. An indexed child becomes its
ordered tuple of readings. An orchestration method binds
with `types.MethodType`. Calling a loaded module enters `evaluate` once and
passes only activations; constants come from its resource at first use.

- constraints:
  - A reading covers its own Module's declared weights and holds one reading
    per instance in `Module.children` ([core-ir §1](./core-ir.md#1-module)).
    Calls follow [core-ir §2.1](./core-ir.md#21-call), selecting the corresponding
    loaded child for an instance target. Each loop trip selects its evaluated
    index independently. A runtime index outside `[0, N)` MUST be refused with
    the slot key, index, and N.
  - Loading and preparation MUST carry the effective context under
    [core-ir §1](./core-ir.md#1-module), storing it on each LoadedModule.
    Selecting a named function from a reading MUST re-enter with that stored
    context. Definitions and bodies remain shared; independent readings of the
    same definition MUST NOT borrow each other's resources.
  - `LoadedModule.path` records only the diagnostic instance path: each single
    slot adds its key, each indexed slot adds `key.i`, joined with dots. A missing
    weight diagnostic MUST retain `missing declared weight '<name>'` and include
    the complete path-plus-weight key, e.g. `layers.3.w`. This MUST NOT extend the
    runtime.Resource protocol.
  - `Module.prepare` (semantic side, offline, once): walk every instance,
    children before their parent, using the same key and index segments as load.
    Each instance MUST run its definition's converters independently against its
    own raw subtree. For each declared weight, fetch its converter's parameters by their
    own (raw) names. `prepare` releases each single-tensor resource entry after
    reading it and assembles a one-to-many alias here via
    `torch.stack`, its only reshaping. Run the converter through
    the evaluator. Then strictly validate the result's shape and dtype
    against the weight's declared `ConstTensor` type. A weight with no
    converter is validated the same way against its raw (or stacked) value,
    unchanged. Output: one safetensors shard plus
    `model.safetensors.index.json`, keyed by clean, dot-joined module paths
    (e.g. `layers.0.attention.w_kv`). Plain directory — no content-hash cache /
    manifest. The runtime twin never prepares; both twins `load` straight
    from the directory this writes.
  - `Module.load(resource)`: bind this node to `resource` and recurse into
    each slot under its key and optional index segments, returning a frozen
    `LoadedModule` tree. It MUST NOT write bindings onto the `Module`, which
    stays pure IR. One `Module` may be read any number of times, for example with two
    checkpoints or two devices. Each reading is independent of the others.
    A definition reached from two slots therefore yields one `LoadedModule` per
    instance rather than one binding the last instance wins. This is the semantic-side
    counterpart of the `runtime.Module` twin's own `load` ([§1.1](#11-runtimemodulepy)).
  - The caller supplies `evaluate(..., device=...)`. Every activation and every
    weight the reading uses MUST already be on that device. The runtime rejects a mismatch at the
    activation binding or the weight's first use. The diagnostic names the
    offending position or weight. Neither side moves tensors implicitly.
  - state belongs to the caller. A tensor that must survive across steps (e.g. a KV
    cache) is an ordinary `Tensor` param, passed in and returned. A step MUST
    NOT mutate a tensor it was given. Such a tensor shards by the same
    mechanism as any other tensor, its own `TensorType.layout`.
  - The runtime twin's `forward` runs a registered `forward` orchestration
    method (`Module.methods`) when present, else its entry `@func`. A multi-node
    composition is chained by the caller, one `forward` per node.
    On the runtime twin, a bare step MUST be refused when neither a `forward`
    method nor an entry is present. The refusal MUST name the functions and methods to call.
    It reports no `entry` as wrong.
    On the semantic side, `evaluate(loaded)` and `loaded(...)` run `entry` when
    one is declared; neither treats a `forward` method as an implicit default.
    A caller selects another HIR function or child through `loaded.<name>` and
    calls it, while a named orchestration method remains ordinary host Python.
  - Python entry into an HIR `Function` through the runtime twin's `forward`
    is the runtime event governed by [hir §1.1](./hir.md#11-function). A
    registered plain Python orchestration method stays on the host; every
    function it calls is a separate Python-to-HIR entry. An HIR-to-HIR `Call`
    remains inside the invocation. It MUST NOT surface as another runtime
    launch merely because its callee belongs to another Module.
  - a causal-LM root MAY define `init_caches`,
    `prepare_inputs_for_generation`, and `append_cache` orchestration methods.
    `prepare_inputs_for_generation(input_ids, step, caches, *, device)` receives
    a one-dimensional `torch.Tensor` of token IDs. The model selects the token
    at `step`, reshapes it and places it. It creates all other activation inputs in
    its own `forward` order. It returns that positional tuple. The caller owns
    the cache. The caller expands only the token-ID tensor. The caller MUST NOT reconstruct a
    model's positional, rotary, scaling, or state inputs. The caller passes the active
    token-ID prefix as a view. A method MUST NOT mutate that view. A method MUST NOT retain it
    across steps. These methods bind on the runtime twin in the same way as
    `forward`.

#### `@runtime.module` / `@runtime.func`


`@runtime.module(sem)` is a class decorator that takes the semantic `Module`
instance. It returns a `runtime.Module` subclass. Its instances are the
runtime twin of *sem*, with the same function names, the same child tree, and the same entry.
`@runtime.func` tags a plain method as a kernel body: same call signature as
the semantic `@func` of the same name, weight params included.

```python
# example
@runtime.module(attention_sem)
class Attention:
    @runtime.func                                    # weight params included, in the
    def mla_kv_update(self, hidden, gamma_kv, w_kv,  # semantic @func's own order
                      cos_pos, sin_pos, kv_cache0, cur_pos, s):
        ...  # a real kernel body, e.g. a torch or another implementation implementation

    moe = SomeMoeRuntimeClass  # a @runtime.module class, not an instance
```

- constraints:
  - decoration-time validation is **strictly one-to-one**. The
    `@runtime.func` name set MUST equal `sem`'s function
    name set. The name set includes tagged methods and `runtime.Function`
    instance class attributes. Such an attribute is a heavy kernel that owns its own compilation
    state. It stands in for a `@runtime.func`. The child-attribute name set MUST equal `sem.children`'s
    key set. A name missing from either set MUST be rejected. A name extra in either set MUST be rejected. Each slot MUST
    match both its single/indexed form and its number of elements. A mismatch
    diagnostic MUST identify the key and the semantic and runtime counts.
  - Twin child declarations follow the semantic slots
    ([core-ir §1.3](./core-ir.md#13-modulelist)).
    The generated constructor MUST build one runtime instance per semantic
    element, passing `ir=<element definition>` and inherited `topologies=`.
    Child classes MUST accept both constructor keywords. A child's explicit
    topology tuple replaces inheritance; an omitted declaration MUST inherit
    from its parent twin. Sharded input and weight projection MUST use this
    stored effective tuple rather than reading context from the shared definition.
  - weights are filled by name at call time from what `load` bound, so a
    kernel method's caller passes only activations.
  - the generated class reuses orchestration methods (`forward` / `init_caches` / …) from the
    semantic `Module.methods` verbatim. The runtime side never rewrites them.
    Inside them, `self.<fn>` / `self.<child>` resolve to the
    runtime twin's own kernels / children. Absent an own `forward`, the generated
    class runs `sem.methods["forward"]` if present, else calls the entry function
    by name.

### 1.4 `runtime/loader.py`

<!-- generated: py-loader -->
```python
# src/tilefoundry/runtime/loader.py
def load_linked_module(linked: "LinkedModule", target) -> CompiledModule: ...
```
<!-- /generated -->

```
Module (IR) → codegen: per-target LinkableModule… → LinkedModule (.so + metadata)
LinkedModule → load → CompiledModule (fully-loaded, public, callable runtime.Module)
```

`LinkedModule` is a codegen product
([codegen §4.3](./codegen.md#43-linkedmodule)); the loader that turns it into a
`CompiledModule` is owned here. The loader and `LinkedModule` are not public
API; only `CompiledModule` (a `runtime.Module`) is. `load_linked_module` creates
the `CompiledModule` that the target of the entry binds. It holds
`from_library(linked.library_path, replace(entry.signature, name=entry.name))`,
where `entry` is the first export, the `LinkedFunction` for `Module.entry`.
The `name` and `entry` attributes are its registration name. Its `forward`
implements the out-param calling convention directly
([§1.1](#11-runtimemodulepy)). The compiled path has no `resource` / `weights`
(weights are ordinary entry arguments), so `load` only records the
`Placement` and recurses into no children.

#### Launcher ABI

`tilefoundry.build(mod)` runs codegen, links the artifact (see
[codegen §1.1](./codegen.md#11-execution-flow)), loads it and binds the entry. Every
Target takes this path. Users interact
only with `runtime.Module.__call__` / `runtime.Function.__call__`.

Load contract:

- codegen produces the `LinkedModule` artifact
  ([codegen §4.3](./codegen.md#43-linkedmodule))
- loading uses `tvm_ffi.load_module(...)`
- immediately after loading, entry binding uses
  `tvm_ffi.get_global_func(entry.name)`; `runtime.Module.entry` is this
  dotted registration name
- the loader keeps every library it loads until process exit, because the
  global registration table does not keep the shared library loaded
- host registration allows override: another load replaces the global entry,
  while an existing `CompiledModule` retains its own callable
- a library that lacks the entry's registration is a `RuntimeError` naming the
  library and the entry
- callable arguments are DLPack-compatible tensors; `torch.Tensor` is one
  supported caller-side provider but is not the semantic contract itself

Generated host wrappers register entry functions with TVM FFI:

```cpp
TVM_FFI_STATIC_INIT_BLOCK() {
  tvm::ffi::Function::SetGlobal(export_name,
      tvm::ffi::Function::FromTyped(entry_function, export_name), /*override=*/true);
}
```

The exported function accepts flattened input/output tensor arguments. HIR
functions may be written as `Function(params) -> tensor`, but by the runtime
boundary the TIR/codegen surface is explicit input/output parameters.

Launch geometry (grid / block extents) is embedded in the generated host entry,
or an authored `launch(...)` supplies it. Metadata never carries it past
codegen.

A refused launch MUST raise `RuntimeError` from the call and identify the
kernel and device error. Execution faults may surface asynchronously at the
next device synchronization.

### 1.5 `runtime/placement.py`

<!-- generated: py-placement -->
```python
# src/tilefoundry/runtime/placement.py
def placement_from_env(topology: str = "gpu") -> types.Placement: ...
```
<!-- /generated -->

- constraints:
  - `placement_from_env(topology)` MUST return `Placement({topology: LOCAL_RANK})`.
    A launcher such as `torchrun` sets `LOCAL_RANK` before the script runs.
  - It MUST raise `ValueError` when `LOCAL_RANK` is missing, and when it is not an
    integer. The IR type `Placement` ([shard §5.1](./shard.md#51-placement)) does
    not read the environment.

### 1.6 `compiler/`

<!-- generated: py-compile-options -->
```python
# src/tilefoundry/compiler/options.py
@dataclass(frozen=True)
class Options:
    target: tilefoundry_target.Target
    passes: passes.Options = passes.Options()
    dump: dump.Flags = dump.Flags.ALL
```
<!-- /generated -->

<!-- generated: py-compile -->
```python
# src/tilefoundry/compiler/compilation.py
def normalize_to_module(fn_or_mod: core.Function | core.Module) -> core.Module: ...


def resolve_options(
    operation: str,
    mod: core.Module,
    target: tilefoundry_target.Target | None,
    options: Options | None,
) -> Options: ...


def build(
    mod: core.Module,
    /,
    *,
    target: tilefoundry_target.Target | None = None,
    options: Options | None = None,
) -> "runtime.Module": ...


def compile(
    mod: core.Module,
    /,
    *,
    target: tilefoundry_target.Target | None = None,
    options: Options | None = None,
) -> "runtime.Module": ...
```
<!-- /generated -->

```python
# src/tilefoundry/compiler/jit_cache.py: `jit` is the one instance of `Jit`
def jit(
    fn_or_mod, /, *, target: Target | None = None, options: Options | None = None, **kwargs
) -> "runtime.Module": ...


class Jit:
    def __call__(self, fn_or_mod, /, *, target=None, options=None, **kwargs) -> "runtime.Module": ...
    def cache_clear(self) -> None: ...
    def cache_info(self) -> dict: ...  # {"size": N}
```

`tilefoundry.jit(fn_or_mod, *, target=None, options=None)` is the JIT
entry point. It accepts a `core.Function` or `Module`, normalizes to a
`Module`, compiles with cache, and returns a callable `runtime.Module`.

**Input contract**:
- Only TileFoundry IR objects (`Function` / `Module`) are accepted; anything
  else, including a raw Python function, raises `TypeError` — use `@func`
  first. An unexpected keyword raises `TypeError`.
- A stated `target` MUST be a constructed Target instance. Strings
  MUST be refused and MUST NOT select a backend or construct a Target.
- A Module-owned Target is retained as the exact instance; a conflicting
  explicit Target or `Options.target` MUST fail. With no Module Target the
  Target is the explicit one, else `Options.target`, else the host CPU
  (`resolve_options`).
- Topology is declared by the `Module`; a single-function
  `@func(topologies=...)` declares it through the implicit `Module` that
  decorator yields ([parser §2.1](./parser.md#21-syntax)).
- Mesh layout is expressed with lexical `with Mesh(...) as mesh` scopes;
  `jit()` has no `cta_mesh` / `thread_mesh` parameters.

**Pipeline**: `jit()` runs `compile()` ([passes §6](./passes.md#6-top-level-api)).
A bare `Function` input is wrapped into a single-function `Module` that
declares no execution context.

**Cache**: in-process dict cache, held by the `jit` object, keyed by
the `sha256` of `canonical_module_text`, `repr(options)`, and the text of each
`source_file`, joined by `"\0"`; the `repr` of the frozen
`compiler.Options` names the Target and every stage's option.
`canonical_module_text` includes functions, declared topology hierarchies, and
`with Mesh` scopes. Independently compiled Modules declare their execution
context ([core-ir §1](./core-ir.md#1-module)). No Python object identity
participates in the key.
`jit.cache_clear()` evicts; `jit.cache_info()` returns `{"size": N}`.

### 1.8 `runtime/resource.py`

Checkpoint aliasing is a base capability of every resource, not a wrapper
class. Both implementations below take an `alias={canonical: raw}` table.
The same lookup order resolves it.

<!-- generated: py-resource -->
```python
# src/tilefoundry/runtime/resource.py
@dataclasses.dataclass(frozen=True)
class Absolute:
    name: str


@dataclasses.dataclass(frozen=True)
class Preprocessed:
    name: "str | Absolute"
    read: Convert


def resolved_device(device: str) -> str: ...


class Resource(Protocol):
    def load(self, name: str) -> utils.torch.Tensor: ...

    def release(self, name: str) -> None: ...

    def load_group(self, name: str) -> "tuple[utils.torch.Tensor, ...] | None": ...

    def subtree(self, seg: str) -> "Resource": ...


class DictResource:
    def __init__(
        self,
        data: Mapping[str, utils.torch.Tensor],
        prefix: str = "",
        alias: AliasMap | None = None,
    ) -> None: ...

    def load(self, name: str) -> utils.torch.Tensor: ...

    def release(self, name: str) -> None: ...

    def load_group(self, name: str) -> "tuple[utils.torch.Tensor, ...] | None": ...

    def subtree(self, seg: str) -> "DictResource": ...


class SafetensorsResource:
    def __init__(
        self, ckpt_dir: str, prefix: str = "", *, device: str, alias: AliasMap | None = None
    ) -> None: ...

    def share_cache_of(self, parent: "SafetensorsResource") -> None: ...

    def index(self) -> dict[str, str]: ...

    def read_one(self, raw_key: str) -> utils.torch.Tensor: ...

    def load(self, name: str) -> utils.torch.Tensor: ...

    def release(self, name: str) -> None: ...

    def load_group(self, name: str) -> "tuple[utils.torch.Tensor, ...] | None": ...

    def subtree(self, seg: str) -> "SafetensorsResource": ...


class DrawnResource:
    def __init__(
        self,
        module: core.Module | tuple[core.Module, ...],
        generator: utils.torch.Generator,
        device: str,
        drawn: dict[str, utils.torch.Tensor] | None = None,
        prefix: str = "",
    ) -> None: ...

    def load(self, name: str) -> utils.torch.Tensor: ...

    def release(self, name: str) -> None: ...

    def load_group(self, name: str) -> None: ...

    def subtree(self, seg: str) -> "DrawnResource": ...


def draw_tensor(
    declared: types.TensorType, generator: utils.torch.Generator, device: str
) -> utils.torch.Tensor: ...
```
<!-- /generated -->

- constraints:
  - `Preprocessed` is a frozen dataclass carrying one raw name and its one-tensor
    read transform.
  - `load(name)` returns the tensor for *name*. It raises `KeyError` if *name* is absent.
    It MUST raise `TypeError` (naming `load_group`) if *name* resolves to a
    tuple-valued (one-to-many) alias.
  - `load_group(name)` returns the tuple of raw tensors for a one-to-many
    alias entry (e.g. per-expert weight shards, in declared order).
    It returns `None` when *name* has no tuple-valued alias. That is the ordinary, one-to-one
    case.
  - `subtree(seg)` returns a view scoped under one more path *segment*.
    The resource alias-resolves `seg` itself. A child `runtime.Module` therefore addresses
    its own weights by their bare (unprefixed) name. `runtime.Module.__init__`
    never sees a dotted name.
  - the resource resolves names and reads tensors. It MUST NOT stack. It
    reshapes only where a `Preprocessed` alias entry states that the checkpoint
    stores that one tensor differently from how the Module declares it. Examples are a
    transpose, a slice of a fused tensor, or a dropped axis. Assembling a
    one-to-many group into one tensor is the job of `prepare` ([§1.3](#13-runtimedecoratorpy)), via
    `torch.stack`. The same holds for any value that is a function of more than one raw
    tensor. `Preprocessed` MUST resolve to one name. Construction rejects a tuple-valued name
    and names the weight converter as the way to express
    it. Precision is not preprocessing. Every read tensor keeps the element type
    the checkpoint stores. A declaration that requires another precision uses a
    weight converter. `load` validates the converted or raw result against
    the declaration ([§1.3](#13-runtimedecoratorpy)).

An `alias` entry renames one path *segment* or *leaf* **within the current
scope**. The resolved path is the caller's already-accumulated prefix, then the
resolved relative name. The lookup order is
a path-qualified key (`f"{prefix}{name}"`) first, then a bare `name` entry,
then identity (`f"{prefix}{name}"` unchanged). A bare entry therefore serves
every instance at that level uniformly (e.g. `{"gamma_kv": "kv_norm.weight"}`
fires under every layer). A per-instance name needs one literal entry per instance.
Examples are one real decoder layer and one per-expert shard group. A
`Preprocessed` value is a one-to-one leaf: `load` applies its `read` callable
to the raw tensor. A tuple value is the one-to-many group `load_group` reads.
A subtree segment MUST resolve to one relative path.
`subtree`'s own segment resolution rejects a tuple-valued or `Preprocessed` hit.

Aliasing therefore only ever reaches **downward**. A name resolved inside a
scope carries that scope's prefix. A node therefore cannot address a tensor its
parent owns. A checkpoint may store such a tensor there, such as a
layer-level norm weight that a child consumes. `Absolute(name)` is the escape. An
alias whose value is `Absolute` MUST resolve to `name` as the whole raw key.
No prefix joins onto it. It stays a leaf-only form. `load_group` reads
it as the one-to-one case and returns `None`. `subtree` MUST reject it in
the same shape as a tuple-valued hit. The reason is that a subtree segment must resolve
to one relative name.

- constraints:
  - `load` retains its result until `release` drops the resource's reference.
    Releasing a name with no retained tensor is a no-op. A caller holding the
    tensor may keep using it after release.
  - `DictResource` is an in-memory / test double over a flat, dot-prefixed
    `{"layer0.w": tensor, ...}` mapping. `subtree` only extends the prefix
    that each `load` / `load_group` name joins onto. It carries `alias` down to
    every child view. `release` leaves the supplied mapping intact.
  - `SafetensorsResource` reads a safetensors checkpoint directory. `load` /
    `load_group` open at most one handle per shard file and resolved device (mmap'd via
    `safetensors.safe_open`, shared across `subtree` views). They read only the
    requested tensor(s), placed on *device*. Two directory shapes MUST be
    accepted. The first has N shard files and a `model.safetensors.index.json`,
    whose `weight_map` names the shard that holds each key. The second has a single unsharded
    `model.safetensors` with no index, and its own key list is that map.
    A directory with
    neither MUST be reported as such rather than as a missing index.
    `load` retains the tensor after applying any alias preprocessing. The
    cache key is the complete requested name, including its subtree prefix,
    and the resolved device. Repeated loads return the retained tensor.
    After `release`, the next `load` reads and preprocesses it again.
    Scoped views share the index, shard handles, and retained tensors.
    `load_group` reads raw tensors without retaining them.
  - The resource resolves *device* on every read. The shard handles and the
    tensor cache are both keyed by that resolved device alongside the name. A device name
    without an index means the process's currently selected device. A
    single-process multi-device host can change that device between reads.
    `release` only removes the entry for the device resolved at that call.
  - `DrawnResource` draws a declared weight lazily with `draw_tensor`, keeps
    the result strongly, and shares its generator and drawing ledger across
    `subtree` views without reseeding. The strong ledger is a contract. Drawing
    the same name again would produce another random tensor. The two sides
    of a comparison would then receive different values. It has no alias
    groups, so `load_group` always returns `None`. `release` preserves the drawing ledger.

### 1.9 `runtime/measure.py`

<!-- generated: py-measure -->
```python
# src/tilefoundry/runtime/measure.py
@dataclass(frozen=True)
class Predicate:
    name: ClassVar[str] = ""
    bounds: ClassVar[tuple[str, ...]] = ()
    needs_reference: ClassVar[bool] = True
    discrete: ClassVar[bool] = True
    guidance: ClassVar[str] = ""

    def measure(
        self, candidate: utils.torch.Tensor, reference: utils.torch.Tensor | None
    ) -> "PredicateResult": ...

    def result(
        self, values: Mapping[str, float], passed: bool, note: str | None = None
    ) -> "PredicateResult": ...


@dataclass(frozen=True)
class PredicateResult:
    predicate: Predicate
    values: Mapping[str, float]
    passed: bool
    note: str | None = None


@dataclass(frozen=True)
class AllClose(Predicate):
    atol: float
    rtol: float

    def measure(self, candidate, reference): ...


@dataclass(frozen=True)
class RelL2(Predicate):
    max: float

    def measure(self, candidate, reference): ...


@dataclass(frozen=True)
class Cosine(Predicate):
    min: float

    def measure(self, candidate, reference): ...


@dataclass(frozen=True)
class Equal(Predicate):
    def measure(self, candidate, reference): ...


@dataclass(frozen=True)
class Ulp(Predicate):
    max: float

    def measure(self, candidate, reference): ...


@dataclass(frozen=True)
class MaxAbs(Predicate):
    max: float

    def measure(self, candidate, reference): ...


@dataclass(frozen=True)
class MaxRel(Predicate):
    max: float

    def measure(self, candidate, reference): ...


@dataclass(frozen=True)
class NanInf(Predicate):
    def measure(self, candidate, reference=None): ...


PREDICATES: Mapping[str, type[Predicate]] = MappingProxyType(
    {
        predicate.name: predicate
        for predicate in (AllClose, RelL2, Cosine, Equal, Ulp, MaxAbs, MaxRel, NanInf)
    }
)


@dataclass(frozen=True)
class OutputCheck:
    path: str
    shape: tuple[int, ...]
    dtype: str
    ref_norm: float | None
    results: tuple[PredicateResult, ...]

    @property
    def passed(self) -> bool: ...


@dataclass(frozen=True)
class Report:
    outputs: tuple[OutputCheck, ...]

    @property
    def passed(self) -> bool: ...


def flatten_outputs(x, path: str = "output") -> list[tuple[str, utils.torch.Tensor]]: ...


def check(
    candidate: Callable,
    reference: Callable | None,
    inputs: tuple,
    *,
    expect: Mapping[str, Sequence[Predicate]],
) -> Report: ...
```
<!-- /generated -->

- constraints:
  - `PREDICATES` MUST contain the built-in `allclose`, `rel_l2`, `cosine`,
    `equal`, `ulp`, `max_abs`, `max_rel`, and `nan_inf` predicates by name.
  - `check` runs `candidate(*inputs)`, and `reference(*inputs)` when there is a
    reference, and measures each output against the predicates *expect* states
    for it. Neither *reference* nor *expect* has a default.
  - `inputs` is passed positionally to both callables.
  - a result MUST be a bare tensor or an arbitrarily nested tuple of tensors
    (e.g. `forward`'s `(logits, past_key_values)`). Any other leaf raises
    `TypeError`. `check` flattens both results and MUST reject a candidate
    whose flattened structure, shape or dtype differs from the reference's.
    A returned `ShardTensor` is compared as the one unit's piece it holds;
    data of more than one unit raises `TypeError` ([§1.10](#110-shardtensor)).
  - every produced tensor MUST have exactly one non-empty list of predicates.
    A path that *expect* names and the check did not produce MUST be rejected. A result
    that flattens to nothing MUST be an error rather than a pass.
  - `reference=None` admits only predicates whose `needs_reference` is false; any
    other MUST be rejected. `ref_norm` is then absent, having nothing to measure.
  - a predicate whose `discrete` is false MUST be rejected on an integer or
    boolean output, naming exact comparison instead.
  - a measure can have no meaning at the values it was given. Examples are a relative
    distance against a zero reference and a direction between two zero vectors. Then the
    result MUST state what was measured instead through its `note`. It MUST NOT
    return a number whose scale is an artefact of a clamp.
  - `OutputCheck.passed` and `Report.passed` are read-only properties derived
    as `all` of their parts. Neither is accepted as a constructor field. A
    verdict therefore cannot disagree with the measurements printed beside it.
  - the check is not specific to `runtime.Module`. *candidate* / *reference* may be a
    `runtime.Module` bound method, a raw torch callable, or an evaluator
    closure. Anything callable on *inputs* is allowed.

### 1.10 `ShardTensor`

`Module.prepare` writes one canonical tensor per weight and the HIR keeps the
global `TensorType`, so a checkpoint read hands back every unit's data at
once. `ShardTensor` (in `tilefoundry.core`, exported as `tilefoundry.ShardTensor`)
pairs a global type with its data. The data has a global view, one global logical
tensor, or a local view, one piece per `Placement`. The evaluator holds its values in the same class
([evaluator §1](evaluator.md#1-value)).

<!-- generated: py-tensor -->
```python
# src/tilefoundry/core/tensor.py
TORCH_DTYPE = MappingProxyType(
    {
        expr.DType.f64: "float64",
        expr.DType.f32: "float32",
        expr.DType.f16: "float16",
        expr.DType.bf16: "bfloat16",
        expr.DType.fp8e4m3: "float8_e4m3fn",
        expr.DType.f8e8m0: "float8_e8m0fnu",
        expr.DType.i8: "int8",
        expr.DType.u8: "uint8",
        expr.DType.i16: "int16",
        expr.DType.u16: "uint16",
        expr.DType.i32: "int32",
        expr.DType.u32: "uint32",
        expr.DType.i64: "int64",
        expr.DType.bool: "bool",
    }
)


def from_torch_dtype(dtype: "utils.torch.dtype") -> expr.DType: ...


def local_type(type: types.TensorType) -> types.TensorType: ...


@dataclass(frozen=True)
class ShardTensor:
    type: types.TensorType
    tensor: "utils.torch.Tensor | tuple[tuple[types.Placement, utils.torch.Tensor], ...]"

    @classmethod
    def from_dtensor(cls, value, *, strides: tuple[int, ...]) -> "ShardTensor": ...

    @property
    def is_global(self) -> bool: ...

    @property
    def placements(self) -> tuple[types.Placement, ...]: ...

    def to_local(self, placement: "types.Placement | None") -> "utils.torch.Tensor": ...

    def to_global(self) -> "ShardTensor": ...

    def reshard(self, type: types.TensorType) -> "ShardTensor": ...

    def window(self, whole, shard: types.ShardLayout, placement: types.Placement): ...
```
<!-- /generated -->

- constraints:
  - a global view carries no `Placement`: the unit is an argument to
    `to_local`, so one owning tensor serves every unit a host dispatches.
  - a local view holds one piece per `Placement`, each of `local_type(type)`;
    `to_local` returns the piece its placement holds.
  - a `type` with no `ShardLayout` is every unit's whole tensor, and so is
    a mesh axis the mesh only broadcasts over. A global `Partial` value is its
    reduced value, so `to_local` MUST refuse it: no unit's own part is left.
  - `from_dtensor` takes the units and the split axes from the `DTensor`. `strides` has one element
    distance for each entry of `DTensor.placements`; zero for `Replicate`. It does not allocate or map
    memory. It raises `ValueError` for a `Partial`, an uneven split, a piece that is not contiguous, and
    a device mesh whose ranks are not `0` to `n - 1` at constant steps.
  - `to_local` on a global view is the host side of the CUDA runtime's
    `local_tensor`. It applies `mesh_coords` to the placement's unit ids. Then it applies
    `local_layout_and_offset` ([shard §7.6](shard.md#76-local_layout)) to the
    shard, with its layout replaced by the row-major layout of the same modes.
    Host data is logical, while the address stride of a private `Split` may be
    zero, so the address layout cannot select a piece of it.
  - `to_global` reads a local view by the meaning of its type. `Split` pieces
    sit side by side. Any `Broadcast` piece serves. `Partial` pieces combine
    by their reduction. A type with no `ShardLayout`, or `Partial` reductions
    that differ, MUST be refused.
  - a topology whose id is unfixed MUST be left undivided
    ([shard §5.1](shard.md#51-placement)).
  - a `runtime.Module`'s public boundary takes and returns `ShardTensor`, while
    a body -- a Python reference or a launched kernel alike -- only ever
    receives the local `torch.Tensor`. A returned tensor is already one
    unit's. It is returned as a local view, this unit's piece under the
    declared global type. The runtime never narrows it again.
  - `runtime.Module` releases the resource's reference immediately after reading a
    weight. A weight narrowed on first use is copied out of the canonical tensor.
    A weight the mesh does not divide is kept as the read itself.
  - what remembers a read weight is keyed by name, unit ids and the current
    device together. One weight read on two cards is two tensors.

---

## 2. C++ Runtime Surface

CPU headers live under `src/tilefoundry/runtime/include/tilefoundry/runtime/cpu/`.
They are package data, located through `importlib.resources`, and retain their
include-relative paths. The script `scripts/runtime_spec_surface.py` reads each declaration block out of its header.
It writes the block into its `<!-- generated -->`
region. A signature is therefore stated once, where it is compiled. What follows a
region is written by hand: the terms the declarations are spelled in, and the
decisions two reasonable implementations would differ on.

### 2.1 `cpu/`

#### 2.1.1 `cpu/runtime.h`

<!-- generated: cpu-runtime -->
```text
// src/tilefoundry/runtime/include/tilefoundry/runtime/cpu/runtime.h
// This header declares no surface of its own.
```
<!-- /generated -->

**Terms.** The CPU target's launch boundary is raw pointers and shape scalars, so this header declares no surface.

- constraints:
  - The CPU target crosses the launch boundary as raw pointers and shape scalars, so nothing here is a type a caller names.

#### 2.1.2 `cpu/integer.h`

<!-- generated: cpu-integer -->
```cpp
// src/tilefoundry/runtime/include/tilefoundry/runtime/cpu/integer.h
template <class A, class B>
TILEFOUNDRY_HOST_DEVICE constexpr auto floor_div(A a, B b) -> decltype(a / b);

template <class A, class B>
TILEFOUNDRY_HOST_DEVICE constexpr auto floor_mod(A a, B b) -> decltype(a % b);

template <class I, class S, class D>
TILEFOUNDRY_HOST_DEVICE constexpr auto next_index(I i, S stop, D step) -> I;
```
<!-- /generated -->

**Terms.** A dimension divides to the floor, and its remainder is zero or has the divisor's sign ([types §4](./types.md#4-dim--symbolic-shape-dimensions)). C++ `/` and `%` truncate toward zero instead. The two agree when the dividend is not negative and the divisor is positive. A loop runs while its index is below the stop; `next_index` is the index after `i`. `TILEFOUNDRY_HOST_DEVICE` is `__host__ __device__` when nvcc compiles the unit and nothing otherwise.

- constraints:
  - Codegen writes `floor_div` and `floor_mod` for a `DimFloorDiv` or `DimMod` whose operand bounds do not show that agreement, and `next_index` for a `For` with an `int64_t` index whose last increment may pass it or whose bounds are not known ([codegen §2.3](./codegen.md#23-cppemitter)). Every C++ unit that codegen writes reaches this header: a host unit through `cpu/runtime.h`, a CUDA device unit through `cuda/runtime.cuh`.
  - `floor_div` and `floor_mod` return the type `a / b` has. Two `int` operands stay 32-bit; codegen widens an operand itself when the result needs `int64_t`. That type MUST be signed: codegen casts an unsigned operand first, and the helpers reject an unsigned type when they compile.
  - `b` is not zero, and the floor of `a / b` fits the type. The helpers do not check either, as `/` does not. `floor_mod(a, -1)` is 0 without dividing, so the least value of a type has a remainder although its quotient by -1 does not fit.
  - `next_index(i, stop, step)` takes `i` below `stop` and a positive `step`. It is `i + step` when that is below `stop`, and `stop` otherwise. It compares in the unsigned type of `i`, so no value it forms passes the type of `i`.
