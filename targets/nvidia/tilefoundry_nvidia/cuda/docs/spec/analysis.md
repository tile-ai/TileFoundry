# TileFoundry CUDA Spec — Analysis

## 1. `sync`

`cuda.Target.get_analyzer("sync")` adds this family to the core families. See
[analysis §1.2](../../../../../../docs/spec/analysis.md#12-analysis-families).
A Target that does not add it refuses the selector. See
[analysis §2.2](../../../../../../docs/spec/analysis.md#22-target-selected-analyzers).

| Selector | Requires | Owns | Attaches to | Rests on | Text summary adds | Annotates equations |
|---|---|---|---|---|---|---|
| `sync` | `memory` | `SyncPlanMetadata`, `SyncMetadata`, `PipelineMetadata` | `SyncPlanMetadata` on the Function; `SyncMetadata` on each Call, `MeshRegion` or `LoopRegion` whose statements need steps; `PipelineMetadata` on each `LoopRegion` whose staged copies run ahead | the memory family's records and the completion registry ([§2](#2-completion-registry)) | - | - |

The `sync` family decides where lowering emits commits, waits, proxy fences,
barriers and fences. These steps make each access to shared memory or to a
register follow the earlier accesses it depends on. If the family cannot do
this, it refuses the Function. `SyncPlanMetadata` marks each analysed Function
as planned. CUDA lowering emits the steps of a node where it lowers that node.
Lowering analyses nothing itself. See
[passes §7.1](./passes.md#71-converthirtotir).

```python
class StepKind(Enum):          # under one tag, steps run in the members' order
    COMMIT = auto()
    WAIT = auto()
    PROXY_FENCE = auto()
    BARRIER = auto()
    FENCE = auto()

class SyncStep:
    kind: StepKind
    mesh: Mesh | None = None   # the thread mesh a barrier runs over
    group: Group | None = None # the completion group a commit, a wait or a fence is for
    storage: StorageKind | None = None   # the memory a proxy fence publishes: GMEM, or None for smem
    n: int = 0                 # the groups committed last that a wait leaves in flight

class SyncMetadata(IRMetadata):
    steps: tuple[tuple[object, tuple[SyncStep, ...]], ...] = ()   # (tag, steps)
    def at(self, tag=None) -> tuple[SyncStep, ...]: ...

class SyncPlanMetadata(IRMetadata):
    shared: bool = False       # whether any of its actions touches shared memory
    barriers: tuple[int, int] | None = None   # (offset, count) of the per-warp mbarrier words
    global_async: bool = False # whether any of its actions reaches gmem through the async proxy
    errors: tuple[str, ...] = ()   # non-fatal: the mbarrier words ending above capacity

class PipelineMetadata(IRMetadata):
    regions: tuple[MeshRegion, ...] = ()   # the body's regions that hold the copies
    copies: tuple[Call, ...] = ()          # the copies, one per region, in order
    anchor: Expr | None = None             # the read after whose statements the copies run ahead
    lead: int = 0                          # how many iterations ahead
```

- constraints:
  - **Steps.** Each analysis replaces the `SyncMetadata` of every node of the
    Function. Under one tag, steps run in the order of `StepKind`, then of
    `Group`, then of `storage`. A tag holds each step once. Steps for different
    groups or storages stay apart.
    The tag tells where its steps run:

    | Tag | Node | Steps run |
    |---|---|---|
    | None | `Call`, `MeshRegion`, `LoopRegion` | before the node's own statements: the instruction, fill or retained call of a Call, or the entry into a region |
    | `"issue"` | `Call` | before each issue of its instruction, in the region that issues it |
    | `"after"` | `Call` | right after the issues of its instruction, in the region that issues them |
    | `"base"`, `"update"` | `InsertSlice` | before the base or the update copy that lowering adds |
    | `("entry", slot)`, `("backedge", slot)` | `LoopRegion` | before the entry or the backedge copy that lowering adds for the carried `slot` |
    | `("prologue", batch)`, `"ahead"` | a copy a `PipelineMetadata` names | before its issue in prologue `batch`, or before the check around its issue ahead |
  - **Actions.** The actions of a node are what lowering emits for it. The
    `visit_*` methods of the family MUST correspond one to one with the visits
    that `CudaLowering` has or inherits. A change to one MUST change the other.
    The family dispatches a Call as `CudaLowering` does, by the first row that
    matches:

    | Call | Family visit | Actions |
    |---|---|---|
    | one that `lowers_to_dim` accepts | - | none |
    | a retained call | - | the retained call, which reads its arguments and writes its results |
    | `TupleGetItem`, `Slice`, `Reshape`, `Bitcast`, `Empty`, `IndexSelect`, or a `Reshard` whose result has an accepted VIEW alias | `visit_<HIR op>` | none |
    | any other `Reshard` | `visit_Reshard` | the actions of `visit_T` |
    | `Zeros`, `FullLike` | `visit_<HIR op>` | one `Fill` |
    | `InsertSlice` | `visit_InsertSlice` | the copies that `copies_insert_slice_base` and `copies_insert_slice_update` name |
    | any other Call | `visit_T` | the instruction that `selected_op` names |
  - **Sources.** The family reads each fact from the source below. Lowering
    calls the same functions on the same analysed program.

    | Fact | Source |
    |---|---|
    | the instruction a Call issues, its operand types, the mesh that owns it | `passes/transforms/convert_hir_to_tir.py` |
    | the copies lowering adds, the parameters a Call's arguments supply, the mesh an instruction is issued on, whether it is a tensor-map load | `cuda/analysis/emission.py` |
    | the completion of each effect | the completion registry, see [§2](#2-completion-registry) |
  - **Register storage.** Every register read and write of an action touches
    the storage that lowering gives its value. `register_storage` follows the
    result of a Call whose visit issues its selected instruction in place to
    its argument. It follows any other value along its first accepted alias.
  - **Scopes.** The family uses the scopes of the Function's `IterationScope`.
    See
    [analysis §2.1](../../../../../../docs/spec/analysis.md#21-shared-iterationscope-and-access).
    It builds no scope tree of its own. The scope of an expression is its
    recorded location. The family orders the children of a scope by their
    events on the liveness timeline. No position leaves the family.
  - **Shared memory bytes.** An access owns the bytes of its value's allocation
    leaf, as the memory family places it. They span the offset and size of each
    stage, for all stages. For a Tuple result, they span the leaf's own offset
    and size. A leaf owns unknown bytes when it has no placed offset or when
    the Function returns its allocation. Unknown bytes overlap all bytes. The
    plan orders whole allocations, not stages or windows, except the slots of
    a pipeline's ring (**Pipelines** below).
  - **Global memory roots.** An access to global memory touches the
    allocation root of its value. A Function other than the entry touches an
    unknown root for a value it returns. Any Function touches an unknown root
    for a global value that the memory family did not record. Unknown roots match all roots.
  - **Order.** A later access conflicts with an earlier one and follows it
    after steps, as this table states:

    | | Shared memory | Global memory | Register storage |
    |---|---|---|---|
    | Conflict | one of the two writes and their bytes overlap | one of the two writes, one of the two goes through the async proxy, and their roots match | the earlier access is in flight |
    | Conflict in one group | as above | as above | only when one of the two writes and they share no non-None `chain` |
    | No conflict | the earlier access is complete, and both are operands of instructions without an execution mesh, with one `ShardLayout` that splits along each mesh axis whose threads share shared memory | - | - |
    | Steps | a commit and a wait for an earlier group effect. A proxy fence for an async access after a generic one. Then a barrier over a scope whose mesh chain is a prefix of the later access's | as for shared memory, with a proxy fence over global memory | a commit and a wait for the group of the earlier access, and no barrier |

    A proxy fence runs on every thread of its scope before the barrier.
    The threads that made the generic accesses publish them before the async
    access issues. An async access needs no fence before a later generic one.
    An implicit generic-async proxy fence follows the completion of a
    tensor-map copy (PTX `cp.async.bulk`).
  - **Group fence.** A `fence` effect needs the fence of its group before the
    action in two cases. First, its registers have no access yet. Second, an
    access to its registers since the last fence is not an effect of that group
    and `chain`. A `fence` effect without a `chain` needs the fence before
    every issue, under the tag `"issue"`. The family keeps the fence state per
    register storage. This state is exact only while every access to one
    register storage runs on the threads that hold its value. See
    [hir Reshard](../../../../../../docs/spec/hir.md#reshard).
  - **Units.** The threads that execute an action with a `unit` effect MUST be
    whole units aligned on multiples of its size, on every path of calls. A step
    of its group runs on the threads that reach where it lands. They MUST be
    whole aligned units that hold the executing threads. Every loop around a
    step MUST have bounds that the threads of each of those units see alike.
    Such a bound is one that a barrier accepts, or a thread coordinate that
    reads one value across each unit. A group fence before the call that fails
    this runs before each issue instead. A commit and a wait where both accesses
    meet that fail it make the action complete in place. It also completes in
    place when such an effect can be in flight at the return. Then its group's
    commit and wait run under the tag `"after"`, on the executing threads. The
    family plans the Function again. The accesses of the action stay recorded
    as complete.
  - **Execution mesh.** An action runs on the mesh that lowering issues it on, or on
    its lexical scope's mesh when that is None. That mesh MUST lie within its
    lexical scope's mesh, as `within_mesh_scope` decides. The family places steps in
    the innermost scope that holds both accesses, before the child that holds
    the later one. When one thread reaches that scope on every path of calls,
    no barrier runs: the thread's own program order orders its plain accesses.
    Only the barrier is left out. The commit and wait of a group in flight and
    a proxy fence still run. An asynchronous write reaches even its executing
    thread only through them. Otherwise the mesh of that scope MUST be a thread
    mesh that `classify` supports. Of the threads that reach it, a barrier
    orders these groups. `__syncthreads` orders all of them when they are
    every thread of the CTA. `bar.sync` orders the threads of its mesh when all
    of them reach it. `__syncwarp` is one barrier per warp that reaches it, and
    the reaching lanes of every such warp MUST be exactly its mask's. It then
    orders the reaching threads of each warp. A barrier orders two accesses
    when, on every path of calls, one group holds the threads that execute
    both. The barrier runs over the mesh of that scope when it orders the two
    accesses it is placed for. Otherwise it runs over the first mesh of a
    region further out that does. When none does, the family refuses the
    Function. Every loop around the position MUST have bounds that every thread
    sees alike. A barrier accepts constants, kernel parameters and their
    captures, and induction variables of such loops. It also accepts
    coordinates of topologies that its mesh does not span.
  - **Groups in flight.** A committed group access counts the commits of its
    group that followed its own, up to `AGE_LIMIT` (7). A wait with `n`
    completes the accesses whose count is at least `n` (PTX
    `cp.async.wait_group`, `wgmma.wait_group`). The family plans a wait with
    `n = 0`, except for an access to a pipeline's ring: there `n` is the least
    count that access has on any path to the wait.
  - **Pipelines.** A loop runs its staged copies `lead = S - 1` iterations
    ahead, `S` the fewest slots of their rings, when every condition holds:
    its bounds are constants; each `cp.async` action in
    it is the only action of a `MeshRegion` child of its body and writes one
    `buffers=S` allocation that this loop and no outer one turns, and that no
    earlier action of the body accesses; each reads
    only global roots that no action writes, and its region uses no value the
    loop computes but its ring and the induction variable; every other access to those rings
    is an action of the body itself and, when the CTA is more than one warp, completes on
    return through the generic proxy. The family then removes the copies from
    their places. It issues them `lead` times before the loop and after its
    entry copies, as lowering does, batch `b` at slot `b`, and once per
    iteration after the anchor, the first such access after
    the last region, at slot `lead`. It commits one group after each batch. An
    access to a ring carries its slot relative to the current iteration, which
    each backedge lowers by one modulo `S`. Two accesses to one ring at
    different slots do not conflict, and the steps between two ring accesses go
    before the later one in its own scope.
  - **Loops.** The family analyses loops to a fixed point. The head state joins
    every body end until it repeats. So one access can reach a later one in
    several states, and the later one gets the steps its least complete state needs.
  - **Callees.** The family plans callees before their callers. Each Function
    orders its own accesses. The register effects of a retained call complete
    on return. A retained call also reads and writes unknown shared memory
    bytes, unless the callee has a plan in which no action touches shared
    memory. These effects complete as a `cp.async` group. An access that
    conflicts with them waits for every `cp.async` group in flight. The call
    also reads and writes unknown global memory through the async proxy, the
    callee's own temporaries included. This does not hold when the callee has
    a plan whose `global_async` is False.
  - **Barrier words.** A Function gets `barriers = (offset, count)` when it has a
    `CopyAsyncTensor` load from global to shared memory. It gets them too when
    it has a retained call whose callee plan has `barriers`. The words are one
    8-byte mbarrier word per warp of the CTA. `count = ceil(threads / W)`,
    with `W` the `architecture.max_threads_per_warp` of the target. The words
    are at `offset`, the entry's shared-memory peak rounded up to 8. Only the entry places shared memory, so every Function it
    reaches shares the offset. Words that end above the target's capacity
    refuse nothing, as a peak above it refuses nothing. `errors` says
    so when the placed peak fits the capacity and the words do not. A peak
    already above capacity is the memory family's error. An unknown capacity
    adds none. `SyncPlanMetadata` is a structured record of the `sync` report
    family, so a JSON report that requests `sync` carries it.
  - **CTAs.** No step orders two CTAs of one launch. In an entry launched on
    more than one CTA, `ctas.py` pairs the global memory reads and writes of
    its actions. Two accesses form a pair when one of the two writes, through
    either proxy, unless both roots are known and differ. Each access pairs
    with itself too. Two
    CTAs that write one element form a pair even when both write the same value,
    since the CUDA memory model makes two unordered writes a data race. Each
    side is
    the device access relation of its action, constrained by the loops around
    it. The second side renames every coordinate except the entry's own
    parameters and module dimensions, so two iterations of one action pair as
    well. Each execution runs in one physical CTA of the launch. Every CTA
    coordinate its relation names is the coordinate that CTA reads, as the
    runtime's `mesh_coords` reads it. The two CTAs differ. A coordinate that
    cannot be bound this way leaves the pair unproven. Only the sliced CTA
    meshes around an access keep a CTA from running it, as the runtime's
    `contains` guard does. A mesh smaller than its topology repeats over the
    launch. A slice whose units are not static keeps no CTA out. For two
    different CTAs, the first row that holds decides a pair:

    | Pair | Outcome |
    |---|---|
    | both are the same `CopyReduceAsyncTensor` kind | accepted |
    | a relation is unknown or only an upper bound of what it may access, the two relations are over different targets, or a CTA coordinate cannot be bound | refused: they may reach one element; an upper bound cannot confirm a conflict |
    | the two relations reach no common element | accepted |
    | they reach a common element and every name keeps its source | refused: they reach one element |
    | they reach a common element and a renamed name loses its source | refused: they may reach one element |

    A retained call's relations are unknown.
  - **Threads.** No step orders the threads of one issue. An instruction that
    states no execution mesh of its own is executed by every thread of its mesh.
    Each thread uses the operands as it sees them. Some actions state for
    themselves which threads execute. These are a retained call, an instruction
    with a required execution mesh, and one that takes its execution mesh as an
    attribute, as `CopyAsyncTensor` does. For every other
    action, `threads.py` pairs each shared memory write with itself. It does so
    the way **CTAs** pairs global accesses, with thread coordinates in place of
    CTA coordinates. The second side renames every thread coordinate. Only the
    sliced thread meshes around the action keep a thread from executing it. A copy or fill that
    lowering adds runs in the regions `transfer_meshes` gives it. Take the case
    where no operand's mesh splits the threads and the destination is in
    shared memory. Then the innermost of them is a slice holding the first
    thread of the enclosing mesh. It counts as a slice around the action. A write needs
    no relation when a layout splits it over a mesh whose units are
    exactly the threads that execute it. These are the threads that every
    thread slice around it holds, or every thread of the CTA without one. That
    layout is the destination's own. For a `Copy`, it is the layout of the
    operand that splits every mesh axis of the thread topology. `Copy` projects
    a plain operand through it. Two different threads that reach one element are otherwise
    decided by the rows of the **CTAs** table. The family checks **Threads**
    after **CTAs**.
  - **Reach.** The units of a topology that reach a scope are those that every
    sliced mesh of a region around it holds. In a callee, the regions around
    each call site count too, one path of calls at a time, however deep. Paths
    that reach a function with the same units decide the same, so the family
    follows the first of them only. The units that
    execute an action are those that reach where lowering emits it and that
    every slice lowering opens for it holds. These are the slices among the
    regions `transfer_meshes` gives a copy or fill it adds, the region an
    instruction issues on, and the regions of the loop body a copy issued ahead
    takes along. For the CTA and thread topologies, on each path of calls, the
    executing units MUST read every coordinate the action uses
    ([hir §1.2.1](../../../../../../docs/spec/hir.md#121-meshregion)). A unit reads
    `((id - first) / stride) % extent` on each mesh axis of a mesh that is not a
    slice, and only its own coordinates on a slice. The family refuses an action
    that leaves a share to no unit. It also refuses one whose units it cannot
    state statically. A run of consecutive units is stated by its ends, however
    many units it holds. A need of one share is done when some executing unit
    reads the mesh. On a mesh whose axes, taken by stride, number consecutive
    units, each unit of a slice reads its own coordinates, and a run of units
    reads as many coordinates of a mesh that is not a slice as it holds units,
    up to the mesh's size; a need on every axis that has more than one unit
    counts them without listing. The family lists the units otherwise, and
    refuses as unproven what would list more than 2^20 of them: a slice whose
    axes do not number consecutive units and that spans more than 2^20 units,
    or more than 2^20 units reading any other need, such as one of several
    shares on only some axes of a mesh. The family checks **Reach** after
    **Threads**.
  - **Word users.** The word of warp `k` has one user, thread `W * k`. Whole
    aligned warps execute a `CopyAsyncTensor`, as its execution mesh pattern
    states ([tir](./tir.md#copyasynctensor)). So its first executing
    thread starts a warp. The plan orders no word.
  - **Refusals.** The family raises `analysis.Error` when an action or a barrier
    breaks a MUST of **Units** or **Execution mesh**. It also raises it for a loop
    whose state does not settle within its limit, for a pair that
    **CTAs** or **Threads** refuses, and for an action that **Reach** refuses.

## 2. Completion registry

One registry over classes states when each memory effect of an issued
instruction is complete for later accesses. The `sync` family asks it for
every action lowering emits.

```python
class Issued:
    op: Op
    params: tuple[ParamDef, ...]    # in issue order
    types: tuple                    # one per parameter, None where none is known

class Mechanism(Enum):
    ON_RETURN = auto()
    GROUP = auto()

class Proxy(Enum):
    GENERIC = auto()
    ASYNC = auto()

class Group(Enum):
    CP_ASYNC = auto()
    WGMMA = auto()

class Effect:
    param: str
    write: bool
    mechanism: Mechanism
    group: Group | None = None
    proxy: Proxy = Proxy.GENERIC
    unit: Mesh | None = None
    fence: bool = False
    chain: tuple[int, DType] | None = None   # a WGMMA's (n, dtype)

completion_registry: Registry     # keyed by class
def effects(issued: Issued, **fields) -> tuple[Effect, ...]: ...
def completion_of(issued: Issued, *, key: type | None = None) -> tuple[Effect, ...]: ...
```

- constraints:
  - A handler answers one `Effect` for each read and each write of the issued
    parameters. `effects` builds them in parameter order, with the reads of a
    parameter first. A handler sees the parameter types.
  - `Mechanism.ON_RETURN` means the effect is complete for the threads of the
    execution mesh once the statement returns. `Mechanism.GROUP` means it
    completes when those threads wait on the `group` that holds it.
  - `proxy` is the path the effect takes to shared memory. A `unit` is the
    mesh of one set of threads that execute the instruction together. These
    threads also run the steps of its group together. A `fence` effect on
    registers needs the fence of its group after any other access to those
    registers. An earlier effect with the same non-None `chain` is the
    exception.
  - Lookup uses the exact class of `issued.op`, or `key` when it is given. A
    class with no registration answers `Mechanism.ON_RETURN` for every effect.
    A class does not inherit the answer of its base class. The emitter of such
    a class MUST complete its work before the statement returns.
  - The registry belongs to CUDA. Only the `sync` family reads it.
    `cuda/analysis/completion.py` registers every handler when it is imported.
    `cuda/analysis/sync.py` imports it. No Op file registers a completion. The
    handlers are:

    | Class | Its effects complete |
    |---|---|
    | `CopyAsync` | in `Group.CP_ASYNC` |
    | the WGMMA atom | as [tir MMA atoms](./tir.md#declarative-mma-atoms-and-ttiled_mma) states |
    | `TiledMma` | as the handler of its atom states, looked up with `key` |
    | `CopyAsyncTensor`, `CopyReduceAsyncTensor` | on return; the shared operand through `Proxy.ASYNC` ([passes §7.1](./passes.md#71-converthirtotir)) |
