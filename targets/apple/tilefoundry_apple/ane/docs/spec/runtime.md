# ANE Runtime Spec

Scope: a linked ANE entry, instance-owned weight images and persistent model execution.

## 1. Load, forward, close

```python
class AneCompiledModule(runtime.CompiledModule):
    def __init__(self, type: codegen.CallableSignature, fn: Callable, library_path: Path) -> None: ...
    @classmethod
    def create(cls, tgt, mod: core.Module, options) -> AneCompiledModule: ...
    def load(self, resource: runtime.Resource, *, placement: types.Placement | None = None) -> None: ...
    def packed_image(self, resource: runtime.Resource) -> bytes: ...
    def load_image(self, image: bytes, *, provision: Callable[[bytes, Path], None] | None = None) -> None: ...
    def bind(self, name: str, surface_id: int) -> None: ...
    def run_bound(self, *, allow_io_alias: bool = False) -> None: ...
    def close(self) -> None: ...
```

- constraints:
  - `AneCompiledModule` is bound to `ane.Target` as its `runtime.CompiledModule`.
    `tf.build` and `tf.compile` of a lowered ANE entry MUST return it through `create`.
    `create` MUST emit the entry with the launcher, link it with clang++ and bind it.
  - Export and reload MUST use the core library pair
    ([runtime §1.1](../../../../../../docs/spec/runtime.md#11-runtimemodulepy)).
    `AneCompiledModule.from_library(path)` MUST read the ordered weight names from the library.
  - The signature MUST contain only activations and trailing outputs. Weights MUST come from the Resource.
    Entry calls MUST retain the inherited positional calling convention.
  - Each successful load MUST bind its token to the entry.
  - A non-None placement MUST report `is not decoded yet` before replacing the current instance.
  - Load MUST unbind the entry and destroy the previous token before creating a candidate.
    It MUST pass CPU fp16 weights and bias vectors to the native SDK before attempting device load.
    `packed_image` MUST run the same SDK without opening the device and return the complete image.
    `load_image` MUST validate a packed cache image through `set_image` before attempting device load.
  - `NOT_PROVISIONED` MUST raise `ProvisionRequiredError` with owned image bytes and the absolute cache path.
    Every failed candidate MUST be destroyed and leave the node unloaded.
    Other load failures MUST identify the operation and status.
  - The library MUST NOT provision cache files or invoke privileged commands.
    The caller MUST provision externally and retry `load`.
  - Calls before load and call or load after close MUST fail.
    Close MUST clear the token before destruction and be idempotent.
    The caller MUST close a successfully loaded node.

## 2. FFI interface and native implementation

`ane_register` registers each entry and its lifecycle under the entry's dotted name
with `Function::SetGlobal(..., override=true)`, as core registers CPU entries
([runtime §1.4](../../../../../../docs/spec/runtime.md#14-runtimeloaderpy)).

| Registration | Arguments | Result |
|---|---|---|
| `<entry>` | `int64 token`, flattened activation and output tensors | Evaluate the loaded instance |
| `<entry>.create` | None | Positive `int64` token owning a validated skeleton copy |
| `<entry>.weight_names` | None | Ordered names of the resource tensors |
| `<entry>.set_weight` | `int64 token`, integer weight index, CPU fp16 tensor | Copy a tensor into the unloaded candidate |
| `<entry>.pack_weights` | `int64 token` | Pack the candidate's coefficients and apply its image patches |
| `<entry>.set_image` | Creation function, `int64 token`, Bytes image | Admit a complete packed image for the same compiled entry |
| `<entry>.load` | `int64 token` | Numeric `AneStatus`, including `NOT_PROVISIONED` |
| `<entry>.cache_path` | `int64 token` | String containing the daemon cache path |
| `<entry>.image` | `int64 token` | Owned Bytes containing the complete image |
| `<entry>.bind_surface` | Creation function, `int64 token`, integer slot, `uint32` IOSurface ID | Retain an external surface |
| `<entry>.run_bound` | Creation function, `int64 token`, bool allow I/O alias | Evaluate the loaded instance over bound surfaces |
| `<entry>.destroy` | `int64 token` | Unload and release the instance; zero is a no-op |

- constraints:
  - A node MUST capture all of its functions right after its library loads.
    A later registration of the same name MUST NOT change an existing node.
  - Each entry's `create` MUST reference its own immutable `AneEntry`.
  - The token table MUST own each `AneProgram` and allocate monotonically increasing positive integers without reuse.
    Unknown, negative or expired tokens MUST be rejected. Only destroy MUST accept zero.
  - Each library owns its token table. A node MUST use its token only with the functions it captured.
  - Native lookup, use and destruction MUST be synchronized so destruction cannot free an instance in use.
    A pointer MUST NOT be reinterpreted as a token. No pointer handle or custom C++ object MUST cross FFI.
  - Invalid weights MUST identify the compiled name and expected CPU fp16 shape.
  - Invalid activations and outputs MUST identify the parameter, CPU fp16 shape, nonnegative strides and bounded offsets.
  - Other native failures MUST identify the operation and status. Undecoded behavior MUST report `is not decoded yet`.
  - Internal `ane_image` MAY borrow bytes. The FFI operation MUST return an owned copy.
  - Destruction MUST attempt unloading before releasing a loaded model, including exception exits.
    C++ exceptions MUST NOT cross the internal C ABI.

Declarations live in `codegen/include/tilefoundry/runtime/ane/launcher.h`.
The `ane_token_*` helpers validate tokens before calling the internal C ABI.
`ane_create` copies the compiled image prefix. A candidate with weights MUST have
a successfully packed or validated image before device load. Loaded instances
MUST reject weight mutation.

Each weighted entry carries a versioned coefficient plan declared in
`codegen/include/tilefoundry/runtime/ane/coefficients.h`. The compiled C++ SDK
MUST use the declared tensor windows, copy axes, lane headers and sparse passes.
For sparse blocks the SDK MUST use packed lane lengths to patch the recorded TD
fields, coefficient base relocation addends, lane symbols, and the kernel section
and segment sizes. It MUST preserve the container alignment and compiler size
metadata. A lane larger than the limit in the plan MUST be refused.

`set_image` MUST verify the owning entry and reject changes outside the exact
coefficient section for fixed layouts. For sparse layouts it MUST derive the lane
sizes from the packed passes and regenerate the weight-dependent fields using the
compiled plan. Header, TD, symbol and relocation bytes MUST match that regenerated
prefix. Bytes after the coefficient section MUST match the zero alignment padding.
The candidate MUST only adopt the image after validation succeeds.
`ane_cache_path` hashes the complete image and combines it with the signing identifier, OS build and fixed suffix.
Python `Status` retains the numeric `AneStatus` values from the launcher header.
`ane_load` returns `ANE_NOT_PROVISIONED` when the daemon has no matching cache entry.
A successful load retains its model and client until destruction.
`ane_launch` evaluates the retained model. The first launch of an instance creates its input
and output surfaces, clears the input surfaces and creates the request; every launch copies the
host tensors into the same surfaces and the results out of them, and the instance releases them
when it is destroyed. A dense host tensor moves a row per copy when the surface keeps the width
contiguous, and the whole map in one copy when the surface is dense too; any other host layout
moves element by element. The result is copied into the caller's tensor, so a later launch never
changes a tensor an earlier launch returned. Launches of all instances of a library are
serialized by the token table's lock, so the shared surfaces never see two launches at once.
When `TILEFOUNDRY_ANE_STAGE_LOG` names a file on the first successful launch, each successful
launch appends three durations in nanoseconds for the input copies, evaluation and output copies.

### External IOSurfaces

`bind` requires a loaded instance and the name of an activation or output. Slot order
follows the callable signature, with inputs before outputs. The launcher submits
each surface with its name-sorted HWX binding index within its role. The IOSurface ID must resolve
to a page-aligned flat byte surface (one row, no planes, one byte per element and pixel
format zero). Both the row and allocation must cover the compiled storage reservation.
The caller supplies the element layout and padding described by `TensorDesc` and
synchronizes other accesses to the surface with each evaluation.

The launcher retains its own references and wraps the surface without clearing it. A
failed bind preserves the previous slot and request. A successful bind invalidates the
bound request. Reload and close release the instance's references. Both launch modes use
the same request assembly and evaluation. Each mode keeps its own request and surfaces,
so rebinding leaves the private copy request ready to reuse.

`run_bound` requires every slot to be bound and returns after synchronous evaluation.
It performs no host tensor allocation or transfer. Its stage log line has zero nanoseconds
in both copy fields. Duplicate IDs are rejected by default. Opt-in permits a shared ID
across one input and one output with equal dtype, physical shape, strides and storage
reservation. The caller must first establish that the program reads the input before
overwriting it. The registered bound operations verify the creation function before
looking up the token to keep the operations local to the owning library.

## 3. Validation boundary

Device tests MUST compare the assembled native image to the complete validated
`hwx.Image.to_bytes()` result before provisioning.
Device tests MUST compare auto-allocated, strided and caller-provided outputs from three
successive calls to the same instance against the evaluator element by element; the strided
call passes every activation and output through a view with no dense axis, so it takes the
element-by-element copy, and the first result MUST be unchanged after the third call.
For dense maps, padded rows, one element per row and matrix host tensors, the row or single
copy MUST give the surface bytes and host values of the element-by-element copy.
The supported transfer and convolution geometries remain those in
[isa §9](./isa.md#9-verified-transfer-validation).
