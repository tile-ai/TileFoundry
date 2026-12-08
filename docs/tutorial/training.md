# Differentiating a training step

This page requires the NVIDIA target. Install it with `pip install "tilefoundry[nvidia]"`.

A training step holds what its backward reads. `differentiate` builds the backward of an authored
Module and names every value the forward keeps for it. So what a step holds, what it computes
again, and what it sends between GPUs can be read and changed before any kernel exists.

This page grows one attention sublayer through six features, one per section. Each section adds a
few lines to the program of the section before.

| section | feature |
| --- | --- |
| 1 | `differentiate`: a forward Module and a backward Module |
| 2 | `--saved`: what the forward keeps for the backward |
| 3 | `--recompute`: compute a value again instead of keeping it |
| 4 | a split tensor: the collectives of the backward |
| 5 | a loop of layers: stacks |
| 6 | a kernel with a backward of its own: an autodiff rule on a Module |

Every number below is static analysis of the authored program. No kernel exists for it.

To run this installed page, extract its programs into files:

```bash
set -euo pipefail
for name in step.py kernel.py; do
  awk -v tag="<!-- tilefoundry-source: $name -->" '
    $0 == tag { block=1; next }
    block && /^```python$/ { in_python=1; next }
    in_python && /^```$/ { in_python=0; block=0; next }
    in_python { print }
  ' training.md > "$name"
done
```

## 1. A forward Module and a backward Module

`Attn` is attention on one GPU, written with three Ops. `differentiate` reads it and returns two
Modules. It builds no step and no loss: `Step` below is the author's, and it calls the two.

`wrt` names the parameters whose gradients the backward returns.

<!-- tilefoundry-source: step.py -->

```python
#!/usr/bin/env python3
"""One attention sublayer and its backward, grown one feature at a time."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TOKENS, WIDTH = 4096, 128  # this page's sizes, not a model's
SCALE = WIDTH**-0.5
ONE = cuda.Target("nvidia.h200_sxm")
CTA = (Topology("cta", 1),)
X = Tensor[(TOKENS, WIDTH), "f32", "gmem"]


@module(entry="forward", target=ONE, topologies=CTA)
class Attn:
    @func
    def forward(q: X, k: X, v: X):
        scores = tf.matmul(q, k, b_layout="NK") * SCALE
        probs = tf.softmax(scores, axis=-1)
        return tf.matmul(probs, v)


WRT = ("q", "k", "v")
SavedForward, SavedBackward = differentiate(Attn, wrt=WRT)


@module(entry="step", target=ONE, topologies=CTA)
class Step:
    forward, backward = SavedForward, SavedBackward

    @func
    def step(q: X, k: X, v: X, dy: X):
        out, saved = forward(q, k, v)
        return out, backward(dy, saved)
```

`tilefoundry autodiff` is the same call from the command line. It prints the two Modules; the
`grep` keeps their names and what each returns.

```bash
set -euo pipefail
tilefoundry autodiff --wrt q,k,v step.py:Attn | grep -E '^class |return'
```

```text
class AttnForward:
        return (v4, (probs, v, k, q))
class AttnBackward:
        return (v13, v16, v17)
```

- `AttnForward` returns the result of `Attn` (`v4`) and then a tuple, `saved`.
- `AttnBackward` takes the gradient of the result and `saved`. It returns the gradients of `q`,
  `k` and `v`, in `wrt` order.

`analyze` reads `Step` as it reads any Module. The three lines are the FLOPs of the step, of the
forward, and of the backward:

```bash
set -euo pipefail
tilefoundry analyze step.py:Step Step.txt --compute-cost
grep '^# compute-cost ' Step.txt | grep -oE 'flops=f32:[0-9]+'
```

```text
flops=f32:25887244288
flops=f32:8623489024
flops=f32:17263755264
```

The step is the sum of the two: `8623489024 + 17263755264 = 25887244288`.

## 2. What the forward keeps

`--saved` prints `saved` as a table, one row for each value the backward reads.

```bash
set -euo pipefail
tilefoundry autodiff --wrt q,k,v --saved step.py:Attn
```

```text
saved  shape         bytes     layout  buffer  from
probs  (4096, 4096)  67108864  -       probs   softmax  step.py:21
v      (4096, 128)   2097152   -       v       parameter
k      (4096, 128)   2097152   -       k       parameter
q      (4096, 128)   2097152   -       q       parameter
held                 67108864
parameters           6291456
```

- `probs` is a value the forward computed; `from` gives the Op and the line. The forward keeps
  it until the backward has read it: `4096 x 4096 x 4 B = 67108864 B`.
- `v`, `k` and `q` are parameters. The forward does not copy them; the caller holds them already.
- `held` is the sum of the first kind, `parameters` the sum of the second.
- `scores` has no row: the backward of `softmax` reads the result of `softmax`, not its operand.

`held` is the number a training step pays for. Here one row is all of it.

## 3. Compute again instead of keeping

`--recompute` takes a selector. The backward computes the value it names again, from the values
that value reads, and those are saved in its place.

| selector | names |
| --- | --- |
| `Attn:probs` | the variable `probs` of the Module `Attn` |
| `Attn` | every value of `Attn` |

```bash
set -euo pipefail
tilefoundry autodiff --wrt q,k,v --recompute Attn:probs --saved step.py:Attn | grep -E 'scores|held'
tilefoundry autodiff --wrt q,k,v --recompute Attn --saved step.py:Attn | grep held
```

```text
scores  (4096, 4096)  67108864  -       scores  mul  step.py:20
held                  67108864
held                0
```

- `Attn:probs` gains nothing. `probs` is computed from `scores`, so `scores` is saved in its
  place, and it has the same size.
- `Attn` brings `held` to 0. Each value is computed again from the parameters.

What that costs is in the backward. `differentiate` takes the same selectors:

<!-- tilefoundry-source: step.py -->

```python
RecomputedForward, RecomputedBackward = differentiate(Attn, wrt=WRT, recompute=("Attn",))
```

```bash
set -euo pipefail
for name in SavedBackward RecomputedBackward; do
  tilefoundry analyze "step.py:$name" "$name.txt" --compute-cost --memory
  grep -m 2 -oE 'flops=f32:[0-9]+|traffic=gmem:[^@]+' "$name.txt"
done
```

```text
flops=f32:17263755264
traffic=gmem:r650.02MiB/w326.02MiB
flops=f32:21592276992
traffic=gmem:r782.02MiB/w518.02MiB
```

- FLOPs rise by `4328521728`. That is the forward (`8623489024`) without its last product
  (`2 x 4096 x 4096 x 128 = 4294967296`): the backward computes the forward again up to `probs`.
- Writes to global memory rise by 192 MiB. That is three `4096 x 4096` tensors of 64 MiB: the
  product, `scores` and `probs`.

So `recompute` moves a cost from `held` to the work of the backward. It pays where the values
that must be saved in place of the named one are small.

## 4. A split tensor, and the collectives of the backward

Now the tokens are split over two GPUs: `TOKENS @ mesh.cp` places axis 0 on the mesh axis `cp`, 2048
rows on each GPU. Each query row needs every key, so the forward gathers `k` and `v` with
`tf.reshard`: after it, each GPU holds all 4096 rows.

<!-- tilefoundry-source: step.py -->

```python
GPUS = 2
PAIR = cuda.Target("nvidia.h200_sxm", device_count=GPUS)
TOPOLOGIES = (Topology("gpu", GPUS), Topology("cta", 1))
MESH = Mesh((TOPOLOGIES[0],), (GPUS,), names=("cp",))


@module(entry="forward", target=PAIR, topologies=TOPOLOGIES)
class SplitAttn:
    mesh = MESH

    @func
    def forward(
        q: Tensor[(TOKENS @ mesh.cp, WIDTH), "f32", "gmem"],
        k: Tensor[(TOKENS @ mesh.cp, WIDTH), "f32", "gmem"],
        v: Tensor[(TOKENS @ mesh.cp, WIDTH), "f32", "gmem"],
    ):
        with mesh:
            k_all = tf.reshard(k, layout=(TOKENS, WIDTH), storage="gmem")
            v_all = tf.reshard(v, layout=(TOKENS, WIDTH), storage="gmem")
            scores = tf.matmul(q, k_all, b_layout="NK") * SCALE
            probs = tf.softmax(scores, axis=-1)
            return tf.matmul(probs, v_all)
```

```bash
set -euo pipefail
tilefoundry autodiff --wrt q,k,v step.py:SplitAttn | grep -E '^class |reshard'
```

```text
class SplitAttnForward:
            k_all = tf.reshard(k, layout=(4096, 128), storage="gmem")
            v_all = tf.reshard(v, layout=(4096, 128), storage="gmem")
class SplitAttnBackward:
            v17 = tf.reshard(v16, layout=(2 @ gpu_2.cp, 2048, 128), storage="gmem")
            v19 = tf.reshard(v18, layout=(2 @ gpu_2.cp, 2048, 128), storage="gmem")
```

The author wrote two gathers and no collective for the backward. The backward has two of its
own. Each GPU computes its part of the gradient of `k_all`, and the parts must be summed. The
backward of a gather sums them and splits the sum back to the layout of `k`: a reduce-scatter.

The `bytes` of a split value are the bytes of one GPU:

```bash
set -euo pipefail
tilefoundry autodiff --wrt q,k,v --saved step.py:SplitAttn
```

```text
saved  shape         bytes     layout    buffer  from
probs  (4096, 4096)  33554432  Split(0)  probs   softmax  step.py:58
v_all  (4096, 128)   2097152   -         v_all   reshard  step.py:56
q      (4096, 128)   1048576   Split(0)  q       parameter
k_all  (4096, 128)   2097152   -         k_all   reshard  step.py:55
held                 37748736
parameters           1048576
```

- `probs` is `Split(0)`: each GPU keeps its 2048 rows, `33554432 B`.
- `k_all` and `v_all` have no split: each GPU keeps all of each, `2097152 B`.

The gathered copies can be computed again as any value can. Then the forward keeps the shards
of `k` and `v`, which are parameters, and the backward starts with two gathers of its own:

```bash
set -euo pipefail
regather="--recompute SplitAttn:k_all --recompute SplitAttn:v_all"
tilefoundry autodiff --wrt q,k,v $regather --saved step.py:SplitAttn | grep held
tilefoundry autodiff --wrt q,k,v $regather step.py:SplitAttn |
  sed -n '/^class SplitAttnBackward/,$p' | grep reshard
```

```text
held                 33554432
            v_all = tf.reshard(v_2, layout=(4096, 128), storage="gmem")
            k_all = tf.reshard(k_2, layout=(4096, 128), storage="gmem")
            v19 = tf.reshard(v18, layout=(2 @ gpu_2.cp, 2048, 128), storage="gmem")
            v21 = tf.reshard(v20, layout=(2 @ gpu_2.cp, 2048, 128), storage="gmem")
```

`held` falls by `4194304 B` on each GPU, the two gathered copies. The price is one more
all-gather of `k` and one of `v` in the backward.

## 5. A loop of layers

`ModuleList` holds two instances of `SplitAttn`, and a loop calls them in turn.

<!-- tilefoundry-source: step.py -->

```python
LAYERS = 2


@module(entry="forward", target=PAIR, topologies=TOPOLOGIES)
class Stack:
    mesh = MESH
    layers = ModuleList(SplitAttn, LAYERS)

    @func
    def forward(
        q: Tensor[(TOKENS @ mesh.cp, WIDTH), "f32", "gmem"],
        k: Tensor[(TOKENS @ mesh.cp, WIDTH), "f32", "gmem"],
        v: Tensor[(TOKENS @ mesh.cp, WIDTH), "f32", "gmem"],
    ):
        with mesh:
            h = q
            for i in range(LAYERS):
                h = layers[i](h, k, v)
            return h
```

```bash
set -euo pipefail
tilefoundry autodiff --wrt q,k,v --saved step.py:Stack
tilefoundry autodiff --wrt q,k,v --recompute Stack.layers.1 --saved step.py:Stack | grep held
```

```text
saved              shape            bytes     layout    buffer             from
layers.*.saved[0]  (2, 4096, 4096)  67108864  Split(1)  layers.*.saved[0]  stack of 2: call layers.*  step.py:77
layers.*.saved[1]  (2, 4096, 128)   4194304   -         layers.*.saved[1]  stack of 2: call layers.*  step.py:77
h                  (2, 4096, 128)   2097152   Split(1)  h                  stack of 2: carry
layers.*.saved[3]  (2, 4096, 128)   4194304   -         layers.*.saved[3]  stack of 2: call layers.*  step.py:77
held                                77594624
parameters                          0
held                                  38797312
```

- A value that each iteration computes is kept as a stack: one row for each iteration on a new
  leading axis, so `(4096, 4096)` becomes `(2, 4096, 4096)` and `Split(0)` becomes `Split(1)`.
- `layers.*.saved[0]` is item 0 of what a layer saves, for every layer. It is the `probs` of
  section 4.
- `held` is twice the `37748736 B` of one layer, plus the stack of `h`.
- `Stack.layers.1` names one element of the list. The second layer is computed again, the
  first is kept, and `held` is about half.

## 6. A kernel with a backward of its own

A fused attention kernel does the arithmetic of `SplitAttn` and keeps the `4096 x 4096` values in
registers. Its forward returns the result and `lse`, one value for each query row. Its backward
is a second kernel: it reads `q`, `k`, `v` and `lse`, and computes `probs` again in registers.

The backward that `differentiate` derives from `SplitAttn` cannot be that kernel. It keeps
`probs` (section 4) or computes it again through global memory (section 3). So the kernel
states its own backward. This takes three parts:

1. Two Ops, one for each kernel. The analyses do not see inside an Op, so each Op registers what
   they ask: its result types (`typeinfer`), the elements it touches (`access`) and what it
   costs (`cost`).
2. A Module, `Flash`, whose body is the forward Op, and an autodiff rule on it.
   `differentiate` applies the rule at each call of `Flash` and does not enter `Flash`.
3. The gathers stay outside `Flash`, in `FlashAttn`, where `differentiate` reads them as in
   section 4.

The FLOPs in the two `cost` rules are this page's assumption, not a measurement: the kernel is
charged the products of the HIR it replaces. Use the numbers of your kernel.

<!-- tilefoundry-source: kernel.py -->

```python
#!/usr/bin/env python3
"""The sublayer of step.py with attention as one kernel that states its own backward."""

from __future__ import annotations

import isl
from step import MESH, PAIR, TOKENS, TOPOLOGIES, WIDTH, WRT, SplitAttn

from tilefoundry.dsl import *
from tilefoundry.interfaces import access, autodiff, cost, typeinfer
from tilefoundry.ir import expr, pattern, types, utils


def tensor() -> expr.ParamDef:
    """One tensor operand."""
    return expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="tutorial", name="flash_attention")
class FlashAttention(expr.Op):
    """The forward kernel: ``(q, k, v) -> (o, lse)``."""

    q = tensor()
    k = tensor()
    v = tensor()


@expr.register_op(dialect="tf", category="tutorial", name="flash_attention_backward")
class FlashAttentionBackward(expr.Op):
    """The backward kernel: ``(do, q, k, v, lse) -> (dq, dk, dv)``."""

    do = tensor()
    q = tensor()
    k = tensor()
    v = tensor()
    lse = tensor()


def placed(shape: tuple[int, ...], state) -> types.TensorType:
    """An f32 tensor of *shape* in global memory, in *state* over ``cp``."""
    layout = ShardLayout.from_logical(
        shape, MESH, (state,), storage="gmem", owners=PAIR.storage_owners
    )
    return TensorType(shape, DType.f32, layout, "gmem")


@typeinfer.register(FlashAttention)
def infer_forward(call: expr.Call, ctx) -> types.TupleType:
    """``o`` is placed as ``q``; ``lse`` is one value for each query row."""
    return types.TupleType((ctx.type_of(call.args[0]), placed((TOKENS,), Split(0))))


@typeinfer.register(FlashAttentionBackward)
def infer_backward(call: expr.Call, ctx) -> types.TupleType:
    """``dq`` is placed as ``q``; each GPU holds its part of ``dk`` and ``dv``, not summed."""
    part = placed((TOKENS, WIDTH), Partial("sum"))
    return types.TupleType((ctx.type_of(call.args[1]), part, part))


def touched(backward: bool) -> tuple[access.Relation, ...]:
    """The elements that one (query row, key row, column) step touches, operands then results."""
    q = access.Relation(isl.map("{ [iq, ik, d] -> [iq, d] }"))
    kv = access.Relation(isl.map("{ [iq, ik, d] -> [ik, d] }"))
    lse = access.Relation(isl.map("{ [iq, ik, d] -> [iq] }"))
    return access.iterating(
        (TOKENS, TOKENS, WIDTH),
        (q, q, kv, kv, lse, q, kv, kv) if backward else (q, kv, kv, q, lse),
    )


@access.register_relation(FlashAttention)
def access_forward(call: expr.Call, ctx) -> tuple[access.Relation, ...]:
    """Operands ``q, k, v``, then results ``o, lse``."""
    return touched(backward=False)


@access.register_relation(FlashAttentionBackward)
def access_backward(call: expr.Call, ctx) -> tuple[access.Relation, ...]:
    """Operands ``do, q, k, v, lse``, then results ``dq, dk, dv``."""
    return touched(backward=True)


def charged(call: expr.Call, ctx: cost.Context, q: int, products: int) -> cost.Cost:
    """*products* matmuls of this GPU's rows of operand *q* with all the keys.

    The traffic is that of the operands and the results: nothing ``TOKENS x TOKENS`` reaches memory.
    """
    inputs = cost.input_types(call, ctx)
    flops = products * 2 * utils.numel(inputs[q]) * TOKENS
    return cost.operation(DType.f32, flops, cost.traffic(inputs, cost.output_type(call, ctx)))


@cost.register(FlashAttention)
def cost_forward(call: expr.Call, ctx: cost.Context) -> cost.Cost:
    """Assumed: the two products of the forward of ``SplitAttn``."""
    return charged(call, ctx, 0, 2)


@cost.register(FlashAttentionBackward)
def cost_backward(call: expr.Call, ctx: cost.Context) -> cost.Cost:
    """Assumed: the five products of the backward of ``SplitAttn`` that computes ``probs`` again."""
    return charged(call, ctx, 1, 5)


@module(entry="forward", target=PAIR, topologies=TOPOLOGIES)
class Flash:
    mesh = MESH

    @func
    def forward(
        q: Tensor[(TOKENS @ mesh.cp, WIDTH), "f32", "gmem"],
        k: Tensor[(TOKENS, WIDTH), "f32", (TOKENS, WIDTH), "gmem"],
        v: Tensor[(TOKENS, WIDTH), "f32", (TOKENS, WIDTH), "gmem"],
    ):
        with mesh:
            return tf.flash_attention(q, k, v)


@autodiff.register(Flash)
def flash_rule(call: expr.Call, cotangent: tuple, ctx: autodiff.Context) -> tuple:
    """The gradients of ``q, k, v`` from the gradient of ``o``; of the results it reads ``lse``."""
    q, k, v = call.args
    lse = ctx.call("tuple_get_item", call, ctx.constant(1))
    grads = ctx.call("flash_attention_backward", cotangent[0], q, k, v, lse)
    return tuple(ctx.call("tuple_get_item", grads, ctx.constant(i)) for i in range(3))


@module(entry="forward", target=PAIR, topologies=TOPOLOGIES)
class FlashAttn:
    mesh = MESH
    attn = Flash

    @func
    def forward(
        q: Tensor[(TOKENS @ mesh.cp, WIDTH), "f32", "gmem"],
        k: Tensor[(TOKENS @ mesh.cp, WIDTH), "f32", "gmem"],
        v: Tensor[(TOKENS @ mesh.cp, WIDTH), "f32", "gmem"],
    ):
        with mesh:
            k_all = tf.reshard(k, layout=(TOKENS, WIDTH), storage="gmem")
            v_all = tf.reshard(v, layout=(TOKENS, WIDTH), storage="gmem")
            o, _ = attn(q, k_all, v_all)
            return o


SplitForward, SplitBackward = differentiate(SplitAttn, wrt=WRT)
AgainForward, AgainBackward = differentiate(SplitAttn, wrt=WRT, recompute=("SplitAttn",))
FlashForward, FlashBackward = differentiate(FlashAttn, wrt=WRT)
```

The rule has the signature of the rule of an Op: the call, the gradient of each result, and a
context that builds the Ops of the backward. `call` stands for the result of the forward, so
field 1 of it is `lse`.

```bash
set -euo pipefail
tilefoundry autodiff --wrt q,k,v --saved kernel.py:FlashAttn
```

```text
saved    shape        bytes    layout    buffer   from
q        (4096, 128)  1048576  Split(0)  q        parameter
k_all    (4096, 128)  2097152  -         k_all    reshard  kernel.py:140
v_all    (4096, 128)  2097152  -         v_all    reshard  kernel.py:141
attn[1]  (4096,)      8192     Split(0)  attn[1]  call attn  kernel.py:142
held                  4202496
parameters            1048576
```

- `attn[1]` is field 1 of the result of the call of `attn`: `lse`, `2048 x 4 B = 8192 B` on each
  GPU. It takes the place of the `33554432 B` of `probs`.
- Field 0, `o`, has no row. The rule does not read it, and the forward saves only the fields
  that are read.
- `k_all` and `v_all` are saved as in section 4, because the gathers are outside `Flash`. The
  two selectors of section 4 remove them too:

```bash
set -euo pipefail
tilefoundry autodiff --wrt q,k,v --recompute FlashAttn:k_all --recompute FlashAttn:v_all \
  --saved kernel.py:FlashAttn | grep held
```

```text
held                  8192
```

A selector that names `Flash` is refused, because `differentiate` does not enter it:

```bash
set -euo pipefail
tilefoundry autodiff --wrt q,k,v --recompute Flash --saved kernel.py:FlashAttn 2>&1 || true
```

```text
tilefoundry: error: recompute 'Flash': 'Flash' has an autodiff rule; differentiate does not enter it
```

An Op can register a rule in the same way, with `@autodiff.register(FlashAttention)`. The rule is
on the Module here so that a selector that names a Module around `Flash` does not make the
backward run the forward kernel again to get `lse`.

The three backwards of the split sublayer, side by side:

```bash
set -euo pipefail
for name in SplitBackward AgainBackward FlashBackward; do
  tilefoundry analyze "kernel.py:$name" "$name.txt" --compute-cost --memory
  grep -m 2 -oE 'flops=f32:[0-9]+|traffic=gmem:[^@]+' "$name.txt"
done
```

```text
flops=f32:17263755264
traffic=gmem:r654.02MiB/w330.02MiB
flops=f32:21592276992
traffic=gmem:r790.02MiB/w526.02MiB
flops=f32:21474836480
traffic=gmem:r12.02MiB/w10.00MiB
```

| backward | `held` on each GPU | what the numbers show |
| --- | ---: | --- |
| `SplitBackward` | `37748736 B` | keeps `probs`; the least FLOPs |
| `AgainBackward` | `0 B` | computes `probs` again through global memory |
| `FlashBackward` | `4202496 B` | computes `probs` again in registers |

- The FLOPs of `FlashBackward` are what its `cost` rule states: five products,
  `5 x 2 x 4096 x 4096 x 128 = 21474836480`.
- Its traffic is the logical figure. It reads 12.02 MiB: its five operands, and the two parts
  that the reduce-scatters read. It writes 10 MiB: `dq`, `dk`, `dv`, and the two results of the
  reduce-scatters. No `4096 x 4096` value is in either number.

Nothing on this page checks that `flash_attention_backward` computes the gradient of
`flash_attention`: `differentiate` takes the rule as given. For that check, the two Ops
need evaluator rules, as they have in `examples/qwen3_training/model.py`, and a kernel is then
held to them with `tilefoundry check`, as `tilefoundry tutorial optimize` shows.

`examples/qwen3_training` uses this section's pattern, a rule on the attention kernel and the
collectives outside it, in an 8-GPU training step. `tilefoundry autodiff --help` states the
selectors, `tilefoundry analyze --help` lists the analyses, `tilefoundry check --help` states
every predicate and how to derive a tolerance for a dtype, and `tilefoundry spec` is the
normative reference behind all three.
