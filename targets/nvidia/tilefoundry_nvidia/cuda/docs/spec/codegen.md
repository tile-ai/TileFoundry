# TileFoundry CUDA Spec — Codegen

The [core codegen contract](../../../../../../docs/spec/codegen.md) owns grouping,
products, signatures and linking. This spec owns the CUDA implementations.

## 1. Emission and launch boundary

`cuda.Target` binds `CudaLinkableFunction`, one kernel and its launcher, and
`CudaLinkableModule`, the source file of a Module. A target with `device_count` runs the same path.

The device unit owns kernels and C-ABI launchers. A launcher MUST first raise the
kernel's `cudaFuncAttributeMaxDynamicSharedMemorySize` to the requested size.
This applies when it asks for more than 48 KiB of dynamic shared memory. A launcher reads
launch status immediately and returns the CUDA error text or null, including
when the device refuses the raised limit. Host entries raise on an error; no
exception crosses the C ABI and a refused launch never returns as though the
kernel ran. The caller MUST meet the source alignment required by
`copy_async` ([runtime §2.6](./runtime.md#26-cudaops)). A misaligned source
address has undefined behavior and the launcher performs no alignment check.
A host unit uses CUDA types only through plugin-registered host value
emitters and their requested headers; it does not use CuTe.

For `Object["cuda.tensor_map"]`, the kernel parameter is
`const __grid_constant__ CUtensorMap`; the C ABI launcher parameter is
`const void*`, dereferenced and passed by value to the kernel. Host launch
passes the address of an `alignas(64) CUtensorMap`. The CUDA plugin registers
`T.cuda.tensor_map` emission on `cpu.Target`, requests
`tilefoundry/runtime/cuda/host/tensor_map.h`, and calls the fixed
`tilefoundry::cuda::encode_tensor_map`. Symbolic dimensions use host scalar
expression emission. The generic CPU context collects include paths and
object declaration spellings supplied by plugins; core contains no CUDA
names. Functions without TMA keep their host and launcher source unchanged.

`CudaEmitter` visits a function to write its kernel, and `CudaLauncherEmitter`
visits the same function to write its launcher, with the C ABI
parameter list that `LauncherEmitter` uses to write the declaration.
`CudaEmitter` visits structural nodes such as `MeshScope`.
`MeshCoord` uses the CUDA Op registry.

## 2. Context and value emission

```python
class Context(EmitContext):
    dynamic_extents: dict[str, str]
    mesh_scopes: list[core.MeshScope]
    barriers: int
    grid_barrier: bool

    def bind_extents(self, params) -> None: ...
    def name_parameter(self, param: Var) -> None: ...
    def alloc_barrier_id(self) -> int: ...
```

- constraints:
  - `bind_extents` records the generated names of the dynamic extents in
    parameter types. The kernel and all its variant branches use one context,
    including a single named barrier counter and grid barrier flag.
  - `name_parameter` records the name `<param>_tensor` for use in the body.
    The kernel signature uses `<param>` for the raw pointer.
  - A `MeshScope` that emits a C++ mesh object pushes itself onto `mesh_scopes`
    while writing its body and pops itself when the body ends. A dynamic mesh
    emits no object and stays off the stack. A reference to a mesh uses the
    innermost enclosing object with the same generated C++ mesh type.
  - Each CUDA source file includes one declaration of the byte-addressed
    dynamic shared-memory base `tilefoundry_smem_base`, aligned to 1024 bytes,
    in its preamble. Static shared arrays use the swizzle period for a nonzero
    swizzle, otherwise 128 bytes. Register arrays use the greater of 16 bytes
    and the element width. Numeric
    `TensorView` addresses add byte offsets to this base before conversion to
    CuTe shared-memory pointers.
  - Handlers obtain type spellings from `abi.py` and hardware counters
    from the context.
  - Parameters, views, and allocations use the physical projection of their
    typed layout ([shard §6.1](../../../../../../docs/spec/shard.md#61-shard-attr-semantics)).
    A tile that varies only per CTA is plain to the threads of that CTA. An
    integer shape or stride entry becomes `cute::Int<n>{}`. A dynamic variable
    uses its bound extent, and dimension arithmetic uses those extents.
    `Allocate` provides a shared-memory or register array sized to the upper
    bound of the layout it holds.
  - `Copy`, unindexed `CopyAsync`, and `CopyAsyncBulk` pair two operands of one
    shape by coordinate. The bulk instruction copies bytes in memory order,
    so the runtime refuses two operands that put a coordinate at different
    offsets ([runtime §2.6.8](./runtime.md#268-opscopy_async_bulkcuh)). `Dot`
    pairs operands by position in ascending stride order.
  - Sharded views, allocations and parameter wrappers construct their shard
    layout with `make_shard_layout` and reuse an enclosing mesh value when it
    matches. Otherwise they construct a mesh from its layout.
  - A `PtrOf` of a `Slice` over a swizzled `ComposedLayout` preserves the base
    pointer: the window's layout holds its full offset in element units, even
    for runtime starts. Over a plain layout it adds the offset that layout
    gives the starts. Over a register
    `ShardLayout` it adds the register the base holds the starts in
    ([runtime §2.6.2](runtime.md#262-opscopycuh)), so the starts MUST be static.
    A view over that pointer reads its own layout from that address, in
    registers as in memory. The author supplies a layout that reaches valid
    elements from the pointer. A `Slice` value is written as a view with the
    `Slice` type for any storage. Handwritten TIR addresses are emitted without
    alignment checks.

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


The CUDA `memory.Copy` emitter emits `cudaMemcpyAsync` for whole compact GMEM
tensors in a CPU host Context, and retains the mesh-scoped CuTe copy in device
Contexts. Host copies and kernels use the same default stream, so copies
precede all CTA writes. CUDA errors become host RuntimeErrors. A device Copy
without an execution mesh MUST fail during codegen. Seeding an independent
read/write result adds one device copy per call; zero-copy aliases are deferred
to [#441](https://github.com/tile-ai/TileFoundry/issues/441).
