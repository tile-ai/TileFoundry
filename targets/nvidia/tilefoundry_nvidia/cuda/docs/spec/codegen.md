# TileFoundry CUDA Spec — Codegen

The [core codegen contract](../../../../../../docs/spec/codegen.md) owns grouping,
products, signatures and linking. This spec owns the CUDA implementations.

## 1. Emission and launch boundary

`cuda.Target` binds `EmitContext` to `codegen.Context` and `LinkableModule`
to `CudaLinkableModule`. Both full and skeleton emission are supported;
skeleton emission rejects targets with `device_count`, because its editable
body does not implement multi-device execution. Skeletons retain signatures,
parameter views, specialization dispatch and launchers, replacing statements
with `// TODO: <fn>`.

The device unit owns kernels and C-ABI launchers. A launcher MUST first raise the
kernel's `cudaFuncAttributeMaxDynamicSharedMemorySize` to the requested size.
This applies when it asks for more than 48 KiB of dynamic shared memory. A launcher reads
launch status immediately and returns the CUDA error text or null, including
when the device refuses the raised limit. Host entries raise on an error; no
exception crosses the C ABI and a refused launch never returns as though the
kernel ran. The caller MUST meet the source alignment required by
`copy_async` ([runtime §2.6](./runtime.md#26-cudaops)). A misaligned source
address has undefined behavior and the launcher performs no alignment check.
A host unit MUST NOT reference CUDA or CuTe
types.

CUDA registers the host writer for shared `Launch` at
`(cuda.Target, Role.LAUNCH, Launch)`; the CPU host entry reaches it through
the callee's Target. It selects CUDA's CALLEE and CALLER writers
through the registry using the host's local names. `MeshScope` statement
emission and `MeshCoord` scalar emission use the same per-target registry.

## 2. Context and value emission

```python
class Context(EmitContext):
    """A compile writing CUDA: the shared context plus what only CUDA states."""

    launches: Mapping[int, Geometry]
    dynamic_extents: dict[str, str]

    def bind_extents(self, params) -> None: ...
    def reset_barrier_ids(self) -> None: ...
    def alloc_barrier_id(self) -> int: ...
    def declare_smem_base(self, write: Callable[[Context], None]) -> None: ...
    def smem_base(self) -> str: ...
    def dtype_to_cpp(self, dtype_name: str) -> str: ...
```

- constraints:
  - `dynamic_extents` is derived from parameter types by `bind_extents`.
    `launches` records settled launch geometry keyed by `id(fn)`.
  - Each kernel declares one byte-addressed dynamic shared-memory base, ahead
    of its first statement, when its body names the base through `smem_base`.
    `declare_smem_base` writes the body first so every scope in the kernel
    reaches that one declaration. Numeric `TensorView` addresses add byte
    offsets before conversion to CuTe shared-memory pointers.
  - Handlers obtain target type spellings and hardware counters through the
    context. `Copy` derives its alignment arguments and `TensorView` derives
    its register windows from the recorded variable bindings when they are used.
  - A kernel parameter is wrapped as one flat mode over its envelope, numbered
    in memory order. A parameter with a static shape and a plain `Layout`
    reaches `Copy`, the unindexed `CopyAsync` and `CopyAsyncBulk` through that
    layout. `Copy` and the unindexed `CopyAsync` pair two operands of one shape
    by coordinate. `CopyAsyncBulk` does too. Its bulk instruction copies bytes in
    memory order, so the runtime refuses two operands that put a coordinate at
    different offsets ([runtime §2.6.8](./runtime.md#268-opscopy_async_bulkcuh)).
    `Dot` pairs its operands by register index, which for a parameter is memory
    order, and takes the flat wrap.
  - Codegen writes every tensor value, parameters included, in the physical
    projection of its layout
    ([shard §6.1](../../../../../../docs/spec/shard.md#61-shard-attr-semantics)),
    and every emitter that asks how a value was written reads that projection.
    A tile that varies only per CTA is plain to the threads of that CTA.
  - Sharded views, allocations and parameter wrappers construct their shard
    layout with `make_shard_layout` and reuse an enclosing mesh value when it
    matches. Otherwise they construct a mesh from its layout.
  - A `PtrOf` of a `Slice` points at the first element of the window. Over a
    plain layout it adds the offset that layout gives the starts. Over a register
    `ShardLayout` it adds the register the base holds the starts in
    ([runtime §2.6.2](runtime.md#262-opscopycuh)), so the starts MUST be static.
    A view over that pointer reads its own shape from there, as over memory: the
    window's sizes are not read. Over registers the window MUST step 1 on each
    axis, and the view MUST be a register `ShardLayout` at the base's rank that
    lies within the base from the starts and numbers each element it reads as
    the register the base holds it in. Codegen refuses any other view. It
    compares registers only: which lane holds each element is the view's
    own layout to state, as for any view. A `Slice` value over registers is
    written as that view, typed as the `Slice`. A `Slice` value over any other
    storage is refused. Each `Slice` and `TensorView` inline in the pointer is
    held to the same rules as if it were bound: a `Slice` as the view its own
    type states, a `TensorView` as itself. A view over another view starts
    where that view does, so it is held to the same rules over the pointer that
    view was written over, whether that view is inline, bound, behind a bound
    pointer or a tuple element. Over an element picked at run time it is held
    to them over each element it may pick.
  - A `Copy` of two plain operands with a dynamic shape reads each through its
    own layout, swizzle and offset included, at the run-time extents. An
    operand with no stated layout is read as one contiguous run. Each entry of
    the affine layout is an int, a bound dimension variable, or dimension
    arithmetic over them. A layout with any other entry is refused.

Every `LetStmt` binding a `Tuple` declares one C++ variable:
`cute::array<decltype(e0), N>` when the elements share one type, otherwise
`cute::make_tuple(e0, ...)`. A constant `TupleGetItem` reads `cute::get<i>(t)`;
a dynamic one reads `t[i]` and requires the homogeneous tuple. The variable
holds element values at binding time: views still alias their original storage,
while owning register tensors are copied.

CUDA emits `CopyAsyncBulk` and `LdMatrix` as the uniform runtime calls
`tilefoundry::ops::copy_async_bulk(...)` and
`tilefoundry::ops::ldmatrix(...)`. `CopyAsyncTensor` is a public TIR declaration. CUDA emission MUST fail explicitly until the host can
construct and pass encoded tensor maps. It MUST NOT substitute a bulk copy or a
copy that each thread executes for itself. `CopyReduceAsyncTensor` has the same boundary and MUST NOT
substitute a copy that drops the reduction. `StMatrix` MUST fail explicitly
until stmatrix runtime support exists.

## 3. Runtime-owned op dispatch

Codegen emits one uniform runtime call, passing operand `ShardLayout`s and
static unit geometry as template parameters. The runtime selects a
layout-compatible implementation at compile time. Codegen MUST NOT select a
tier or attach tier selection to an op. See
[runtime §2.6](./runtime.md#26-cudaops).

## 4. Linking

`CudaLinkableModule.link` adds `device_<index>.cu`, enables the CUDA language,
and owns compiler flags and packaged runtime includes.
Runtime headers are resolved with `importlib.resources` and included directly;
there is no umbrella header or target-selection macro.

- constraints:
  - Each CUDA source MUST compile with `--gpu-architecture` and `--gpu-code`.
    It MUST set them to the `gpu_architecture` and `gpu_code` of its target
    architecture ([target §4.1](./target.md#41-cudaarchitecture)). It MUST use
    per-source options with `CUDA_ARCHITECTURES OFF`. Then no unit's options
    reach another unit in the same project.
  - Device headers require C++20. Set per-source `-std=c++20` instead of
    `CUDA_STANDARD 20`: older CMake versions reject that dialect and nvcc uses
    the last `-std` option.
  - CUTLASS lookup MUST first use `TILEFOUNDRY_CUTLASS_INCLUDE`. An invalid
    explicit directory MUST fail naming the variable and value. Without the
    variable, search source ancestors for `third_party/cutlass/include`, then
    fail naming the variable and searched paths.
  - CUDA derives `_launch` and `_kernel` from the core's mangled symbol root;
    it MUST NOT rebuild function paths independently.

## 5. HIR skeletons

Skeleton emission MUST reject an HIR device call into a direct child's function
with implicit ConstTensor arguments. The error MUST name the caller, the callee
and the omitted weights. It MUST request explicit weight parameters or
orchestration calls.

`tilefoundry_nvidia/cuda/codegen/hir/function.py` owns HIR skeleton emission. An HIR function
enters codegen only as the callee a `Launch` names; Python wraps any other
function and calls the exported entries. Each launched function gets one
editable `__device__` body taking cute parameter views, one `__global__` entry
and one launcher.
Device bodies (including variants) precede all global entries, ordered stably
by increasing reachable-function count so callees precede callers. Prototypes
have empty bodies and variants receive their display-name path segment or
`v<index>` fallback. Global entries wrap parameters and dispatch by the same
range rules as TIR, trapping outside the specialization ranges.

HIR functions with equal effective topology hierarchies share a device unit,
including children that explicitly redeclare the same hierarchy; TIR grouping
is unchanged. HIR same-kernel context rules are owned by
[hir §1.1](../../../../../../docs/spec/hir.md#11-function). An HIR function's parameters are the
arguments its `Launch` binds
([passes §7.3](./passes.md#73-insert_default_host_entry)), and its variants
take the same ones; generated names follow [codegen §4.4](../../../../../../docs/spec/codegen.md#44-signatures).
A synthesized host entry launching HIR uses that HIR function's symbol and
registration name; its own IR name does not add another path segment.
