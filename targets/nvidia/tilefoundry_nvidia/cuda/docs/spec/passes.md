# TileFoundry CUDA Spec — Passes

### 7.1 `ConvertHIRToTIR`

```python
class CudaConvertHIRToTIR(ConvertHIRToTIR):
    """Lower scheduled HIR with the visitor that emits the sync steps."""

    visitor = CudaLowering
    analyses = ("memory", "sync")


class CudaLowering(Lowering):
    """The core lowering, emitting the steps the ``sync`` analysis attached to each node."""

    def run(self) -> PrimFunction: ...
    def visit_Call(self, call: Call, ctx) -> Expr: ...
    def visit_MeshRegion(self, region: MeshRegion, ctx): ...
    def visit_callee(self, call: Call, operands, ctx) -> Expr | View: ...
    def visit_T(self, call: Call, operands, ctx) -> Expr | View: ...
    def visit_LoopRegion(self, loop: LoopRegion, ctx) -> Expr: ...
    def visit_InsertSlice(self, call: Call, operands, ctx) -> Expr: ...
    def visit_Zeros(self, call: Call, operands, ctx) -> Expr | View: ...
    def visit_FullLike(self, call: Call, operands, ctx) -> Expr | View: ...
    def visit_T_CopyAsyncTensor(self, call: Call, op, operands, ctx) -> Expr: ...
    def default_visit_T(self, call: Call, op, operands, ctx, emit=None) -> Expr: ...
```

- constraints:
  - CUDA binds the pass with `@bind(cuda.Target, ConvertHIRToTIR)`; finalization
    and compile obtain it through `Target.resolve`.
  - Every function the pass lowers MUST carry `SyncPlanMetadata`
    ([analysis §1](./analysis.md#1-sync));
    otherwise lowering raises `LoweringError` and does not analyse again. The
    pass names both families in `analyses`: a caller prepares the Module with
    `analyze(module, entry, analysis=("memory", "sync"))` and passes the result
    to `finalize`; `tilefoundry schedule finalize` reads `analyses`.
  - `cuda/analysis/emission.py` decides which copies the loop and `InsertSlice`
    visits add. It also decides which parameters a Call's arguments supply and
    which mesh an instruction is issued on. The `sync` family also reads it.
    An instruction with an execution mesh is issued on the lanes of the first
    group of its owner's units when the owner holds one group. When it holds
    several, every group issues: the instruction is issued on all the units of
    that topology in the owner. An operand the lanes hold then names that mesh.
    It is Varying along the group axes when it is Split or Partial over the
    lanes, each group holding its own, and Broadcast along them otherwise,
    when every lane holds it whole.
  - The visitor emits the steps a node's `SyncMetadata` holds for a tag, in
    order, where that tag's statements are lowered:

    | Visit | Tag | Emitted |
    |---|---|---|
    | `visit_MeshRegion`, `visit_callee`, `visit_T` | None | first, then the core visit; the operands are already lowered |
    | `visit_Zeros`, `visit_FullLike` | None | after the result storage is declared, before the `Fill` |
    | `visit_LoopRegion` | `("entry", slot)` | before the slot's entry copy or fill |
    | `visit_LoopRegion` | None | after the entry copies and any prologue, before the loop |
    | `visit_LoopRegion` | `("prologue", batch)` | before a copy's issue in prologue `batch` |
    | `visit_Call` | `"ahead"` | after the anchor's statements, before the check around the copies' issue ahead |
    | `visit_LoopRegion` | `("backedge", slot)` | inside the loop, before the slot's backedge copy or fill |
    | `visit_InsertSlice` | `"base"`, `"update"` | before the base copy, before the update copy |
    | `default_visit_T`, `visit_T_CopyAsyncTensor` | `"issue"` | before each issue |
    | `default_visit_T`, `visit_T_CopyAsyncTensor` | `"after"` | after the issues, inside the region that issues them |

    `visit_T` also covers a `Reshard` that is not a view. The loop,
    `InsertSlice`, fill and instruction visits exist only here: the core
    visitor refuses those nodes ([passes §7.1](../../../../../../docs/spec/passes.md#71-converthirtotir)).
  - A loop with `PipelineMetadata` ([analysis §1](./analysis.md#1-sync)) has
    its copies issued ahead. `visit_MeshRegion` lowers each of its `regions` as
    usual and keeps the statements as that copy's template, in place of
    emitting them. Before the loop, batch `b` of `lead` issues each template
    with the induction variable at `start + b * step`, when that is below the
    stop, and then `cp_async_commit`. After the anchor's statements, an `If` on
    `k + lead * step` below the stop issues each template with the induction
    variable at that value, and `cp_async_commit` follows the `If`. Each issue
    renames the variables its template binds.
  - A carried slot whose value is a rank-0 `UMAT` `i64` scalar lives in a
    register. `visit_LoopRegion` declares a rank-0 `RMEM` tensor before the
    loop and fills it with the initial value. A constant is written as an
    integer, so every digit of the `i64` is kept. Inside the loop it fills the
    register with the yielded value, after the backedge copies of the other
    slots. With more than one such slot, each yielded value first fills a
    register of its own, so each reads the values the iteration left. A
    carried rank-0 `UMAT` scalar of another dtype raises `LoweringError`.
  - For `Group.CP_ASYNC` a commit is `cp_async_commit` and a wait
    `cp_async_wait(n)`; for `Group.WGMMA` a commit is `wgmma_commit_group`,
    a wait `wgmma_wait_group(n)` and a fence `wgmma_fence`. `n` is the step's. A
    `StepKind.PROXY_FENCE` is `fence_proxy_async` over the step's `storage` and
    a `StepKind.BARRIER` `T.sync` over the step's mesh.
  - `CopyAsyncTensor` and `CopyReduceAsyncTensor` register no asynchronous
    completion group: their effects complete on return, the shared operand
    through the async proxy ([analysis §2](./analysis.md#2-completion-registry)).
    Their emitters MUST finish each copy before the operation ends. A load
    needs an mbarrier wait. A store or reduction needs a full bulk wait (not
    `.read`). The threads of the execution mesh meet after each wait.
  - TMA lowering replaces the global operand with an explicit map object and
    a linear element offset. A load emits `T.cuda.copy_async_tensor_tx` using
    `SyncPlanMetadata.barriers`; a store emits `T.cuda.copy_async_tensor_store`,
    and reduce-add emits `T.cuda.copy_reduce_async_tensor_store`.
  - Lowering MUST refuse TMA in a callee, a global provenance root that is not
    a kernel parameter, a parameter with no upper bound or a physical element
    span exceeding `INT_MAX`, or a start outside signed 32 bits. Global scratch
    passed as a kernel parameter can have a map. The selected instruction checks
    the TMA layout contract.
  - Shared `box_runs`, ordered by physical stride, define `box`. The global
    layout supplies each run's stride. Lowering MUST refuse `stride[0] != 1`,
    negative global strides (on nontrivial root parameter modes or box modes),
    or a provably non-positive leading map dimension. The map dimensions are
    `(parameter_span - sum((box[d]-1)*stride[d], d>=1), *box[1:])`, where
    `parameter_span` is the root parameter's physical backing element span
    (`layout_offset + cosize`, or `0` when empty). Swizzle stays in element units.
    Identical `(parameter, layout, box, swizzle)` bindings share one extra
    `Object["cuda.tensor_map"]` kernel parameter.
  - After function lowering, `CudaConvertHIRToTIR.run` rewrites host launches
    at module scope: build each `T.cuda.tensor_map` from the corresponding
    launch argument immediately before the launch, then append the map values
    to its arguments. The host function's public parameters remain unchanged.
    TMA legality is not rechecked after lowering. The new device Ops retain
    their execution-mesh pattern, real shared/state access relations and
    admitting verifier to satisfy the ordinary core TIR rules.
  - Lowering MUST prove that a TMA shared window's complete element displacement
    from its aligned storage root, multiplied by the element byte width, is a
    multiple of 128. This includes plain pointer slices and composed-layout
    offsets; an unprovable dynamic displacement raises `LoweringError`.
    WGMMA shared operands require the same proof with a 16-byte multiple,
    including offsets hidden by broadcast instruction matching.

### 7.3 `insert_default_host_entry`

```python
class CudaInsertHostEntryPass(InsertHostEntryPass):
    """Give launchable HIR Module entries a host-callable entry.

    Attributes:
        name: attribute; Stable dump and log name.
        requires: attribute; Ordered dependency assertion.
    """

    def run(self, module: Module) -> Module: ...


def insert_default_host_entry(module: Module) -> Module:
    """Preserve TIR and append host wrappers for launchable HIR entries.

    Args:
        module: Module to normalize.

    Returns:
        The unchanged or host-entry-normalized Module.
    """
    ...
```

- constraints:
  - The pass is the scheduled form of the transform and states no rule of its
    own. CUDA binds it to the core `InsertHostEntryPass` with
    `@bind(cuda.Target, InsertHostEntryPass)`; finalization, compile and scaffold
    obtain it through `Target.resolve`.
  - A CPU entry MUST pass through unchanged.
  - When the root Module entry receives a host entry, the pass sets `Module.entry`
    to that host entry.
  - With no CPU entry, an all-HIR tree MUST gain one CPU entry per eligible
    Module. A Module is eligible when its `entry` is set, all its result leaves
    are GMEM or UMAT, and its call path crosses no indexed slot. This holds for
    the root and the children alike. Python begins a kernel invocation only by
    entering a CPU entry ([hir §1.1](../../../../../../docs/spec/hir.md#11-function),
    [core-ir §1](../../../../../../docs/spec/core-ir.md#1-module)). Any other
    function gets no entry. The tree's resolved Target MUST be CUDA.
    Each entry launches the Module entry by its root-relative call path
    ([core-ir §1](../../../../../../docs/spec/core-ir.md#1-module)) at the owner's
    effective topology. It forwards its own parameters: the declared inputs,
    then one destination per tensor result leaf in tuple leaf order.
    A destination keeps the shape and dtype of the leaf, with GMEM storage and
    no layout. A destination is named `out`, else its first free `_1`, `_2`, ...
    suffix. The declared names are reserved. A void result adds no destination.
    The pass MUST reject any other result type. The pass checks these when it
    builds the `Launch`. Later stages read them and do not derive them again.
    The entry's IR name is `<fn.name>_host`, with the same suffix rule on
    collisions. Its `display_name` is the path of the function it launches,
    and its registration name follows that path ([codegen §4.4](../../../../../../docs/spec/codegen.md#44-signatures)).
  - An entry whose call path crosses an indexed slot MUST receive no host
    entry; indexed entry references await #235.
  - An HIR entry with an rmem or smem result leaf MUST receive no host entry.
    A host cannot pass that storage.
  - Each synthesized `Launch` MUST state `dynamic_smem` as the analyzed
    shared-memory peak of the entry function. It MUST state 0 when that
    function has no memory analysis. When the entry's `SyncPlanMetadata.barriers` is `(offset, count)`,
    it states `offset + 8 * count` instead.
  - Mixed HIR/TIR device trees MUST be rejected.
  - A TIR Module MUST pass through unchanged; it supplies its own CPU entry.
  - It MUST NOT rewrite the Target any function records. Which target a
    function runs on is what its author wrote.
  - The launch geometry MUST be settled here and written into the `Launch`, so
    nothing downstream derives it again.
  - It MUST reject a launch-provided dynamic CTA extent.
