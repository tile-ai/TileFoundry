# Training optimization with autodiff and opaque kernel contracts

This page requires the NVIDIA target. Install it with `pip install "tilefoundry[nvidia]"`.

Optimizing a training step couples three decisions that cannot move on their own: where kernel
boundaries sit in the forward pass, which activations remain live in global memory until backward
consumes them, and which distributed collectives run around or again during backward. `autodiff`
derives the backward Module and its `Saved` tuple from the authored forward, and `analyze` prices
both passes before any kernel is written, turning the HIR model into an optimization scaffold
rather than a post-hoc description.

When a sublayer maps to a custom fused kernel such as FlashAttention, differentiating through
decomposed HIR primitives prices the wrong algorithm: it either saves `O(T^2)` attention matrices
or recomputes them in global memory. Registering an `@autodiff.register(Module)` rule seals that
Module as an **opaque kernel contract**. `differentiate` stops at the Module boundary, packs only
the tuple fields the backward rule actually reads (`lse`, dropping forward `o`), refuses interior
recompute selectors, and leaves surrounding `tf.reshard` collectives transparent so communication
and regather trade-offs stay schedulable outside the kernel.

To run this installed page, extract its programs into files:

```bash
set -euo pipefail
for name in attn_step.py twin.py; do
  awk -v tag="<!-- tilefoundry-source: $name -->" '
    $0 == tag { block=1; next }
    block && /^```python$/ { in_python=1; next }
    in_python && /^```$/ { in_python=0; block=0; next }
    in_python { print }
  ' training.md > "$name"
done
```

## 1. Why naive save and naive recompute both lose

The step below is one causal grouped-query attention (`H = 8` query heads, `KV = 2` key-value
heads, `D = 64`, `T = 1024`) sublayer sharded across two H200 GPUs on a context-parallel mesh
(`cp = 2`). `q`, `k`, and `v` arrive split along sequence (`Split(1)`, 512 tokens per GPU);
`DecomposedCP` gathers `k` and `v` across `cp` (`Broadcast()`) and calls `DecomposedAttn`, which
writes attention out of HIR `matmul` and `softmax` primitives.

`DecomposedSave` differentiates the step with default saving; `DecomposedRecomp` passes
`recompute=("DecomposedAttn",)` so backward recomputes the attention body instead of saving its
intermediates.

<!-- tilefoundry-source: attn_step.py -->

```python
#!/usr/bin/env python3
"""A context-parallel GQA training sublayer: decomposed, recomputed, and opaque."""

from __future__ import annotations

import isl
import torch

from tilefoundry import core as rt_core
from tilefoundry.dsl import *
from tilefoundry.interfaces import access, autodiff, cost, evaluator, typeinfer
from tilefoundry.ir import expr, pattern, types
from tilefoundry.ir import utils as ir_utils
from tilefoundry_nvidia import cuda

CP = 2
B, T, H, KV, D = 1, 1024, 8, 2, 64
GROUP = H // KV
SCALE = D**-0.5

TARGET = cuda.Target("nvidia.h200_sxm", device_count=CP)
TOPOLOGIES = (Topology("gpu", CP), Topology("cta", 1))
MESH = Mesh((TOPOLOGIES[0],), Layout((CP,)), ("cp",))


def sharded(shape: tuple[int, ...], attr, dtype: expr.DType = DType.bf16) -> types.TensorType:
    """Place *shape* across ``cp`` with *attr* in global memory."""
    layout = ShardLayout.from_logical(
        shape, MESH, (attr,), storage="gmem", owners=TARGET.storage_owners
    )
    return TensorType(shape, dtype, layout, "gmem")


Q = sharded((B, T, H, D), Split(1))
KVT = sharded((B, T, KV, D), Split(1))
KVALL = sharded((B, T, KV, D), Broadcast())
OUT = sharded((B, T, H * D), Split(1))
MASK = sharded((1, 1, 1, T, T), Split(3), dtype=DType.f32)


@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class DecomposedAttn:
    """Explicit GQA attention over gathered K and V."""

    mesh = MESH

    @func
    def forward(q: Q, k: KVALL, v: KVALL, mask: MASK):
        with mesh:
            qg = tf.transpose(
                tf.reshape(q, new_shape=(B, T, KV, GROUP, D)), perm=(0, 2, 3, 1, 4)
            )
            kg = tf.transpose(
                tf.reshape(k, new_shape=(B, T, KV, 1, D)), perm=(0, 2, 3, 1, 4)
            )
            vg = tf.transpose(
                tf.reshape(v, new_shape=(B, T, KV, 1, D)), perm=(0, 2, 3, 1, 4)
            )
            scores = (
                tf.matmul(tf.cast(qg, "f32"), tf.cast(kg, "f32"), b_layout="NK") * SCALE + mask
            )
            probs = tf.cast(tf.softmax(scores, axis=-1), "bf16")
            attended = tf.transpose(tf.matmul(probs, vg), perm=(0, 3, 1, 2, 4))
            return tf.reshard(tf.reshape(attended, new_shape=(B, T, H * D)), layout=OUT.layout, storage="gmem")


@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class DecomposedCP:
    """Gather K and V across ``cp``, then run explicit attention."""

    mesh = MESH
    attn = DecomposedAttn

    @func
    def forward(q: Q, k: KVT, v: KVT, mask: MASK):
        with mesh:
            k_all = tf.reshard(k, layout=KVALL.layout, storage="gmem")
            v_all = tf.reshard(v, layout=KVALL.layout, storage="gmem")
            return attn(q, k_all, v_all, mask)


def make_decomposed_step(*recompute: str):
    """Differentiate ``DecomposedCP`` and wrap forward and backward into one step."""
    fwd, bwd = differentiate(DecomposedCP, wrt=("q", "k", "v"), recompute=recompute)

    @module(entry="step", target=TARGET, topologies=TOPOLOGIES)
    class Step:
        mesh = MESH
        forward, backward = fwd, bwd

        @func
        def step(q: Q, k: KVT, v: KVT, mask: MASK, do: OUT):
            with mesh:
                out, saved = forward(q, k, v, mask)
                dq, dk, dv = backward(do, saved)
                return out, dq, dk, dv

    return Step, fwd


DecomposedSave, DecomposedSaveFwd = make_decomposed_step()
DecomposedRecomp, DecomposedRecompFwd = make_decomposed_step("DecomposedAttn")
```

```bash
set -euo pipefail
tilefoundry autodiff --wrt q,k,v --saved attn_step.py:DecomposedCP
echo "---"
tilefoundry autodiff --wrt q,k,v --recompute DecomposedAttn --saved attn_step.py:DecomposedCP
```

```text
saved          shape                  bytes     layout    buffer         from
attn.saved[0]  (1, 2, 4, 1024, 1024)  16777216  Split(3)  attn.saved[0]  call attn  attn_step.py:79
attn.saved[1]  (1, 2, 1, 1024, 64)    262144    -         attn.saved[1]  call attn  attn_step.py:79
attn.saved[2]  (1, 2, 4, 1024, 64)    1048576   Split(3)  attn.saved[2]  call attn  attn_step.py:79
attn.saved[3]  (1, 2, 1, 1024, 64)    524288    -         attn.saved[3]  call attn  attn_step.py:79
attn.saved[4]  (1, 2, 4, 1024, 1024)  8388608   Split(3)  attn.saved[4]  call attn  attn_step.py:79
held                                  27000832
parameters                            0
---
saved  shape                  bytes    layout    buffer  from
q      (1, 1024, 8, 64)       524288   Split(1)  q       parameter
k_all  (1, 1024, 2, 64)       262144   -         k_all   reshard  attn_step.py:77
mask   (1, 1, 1, 1024, 1024)  2097152  Split(3)  mask    parameter
v_all  (1, 1024, 2, 64)       262144   -         v_all   reshard  attn_step.py:78
held                          524288
parameters                    2621440
```

```bash
set -euo pipefail
for variant in DecomposedSave DecomposedRecomp; do
  echo "=== $variant ==="
  tilefoundry analyze "attn_step.py:$variant" "$variant.txt" \
    --compute-cost --memory --roofline --performance
  grep -E '^# (compute-cost|memory|roofline|performance) ' "$variant.txt"
done
```

```text
=== DecomposedSave ===
# compute-cost flops=bf16:3230793728@logical,3231449088@total,1615724544@gpu,1615724544@cta;f32:3306291200@logical,3306946560@total,1653473280@gpu,1653473280@cta precision=exact
# memory traffic=gmem:r520.28MiB/w340.53MiB@logical,r526.53MiB/w346.03MiB@total,r263.27MiB/w173.02MiB@gpu,r263.27MiB/w173.02MiB@cta;rmem:r8B/w0@logical,r16B/w0@total,r8B/w0@gpu,r8B/w0@cta footprint=k:128.00KiB;forward::k_all:512.00KiB;v:128.00KiB;forward::v_all:512.00KiB;q:512.00KiB;forward::qg:1.00MiB;forward::v2:2.00MiB;forward::kg:512.00KiB;forward::v5:1.00MiB;forward::v6:32.00MiB;forward::v8:32.00MiB;mask:2.00MiB;forward::scores:32.00MiB;forward::v10:32.00MiB;forward::probs:16.00MiB;forward::vg:512.00KiB;forward::v14:1.00MiB;forward::attended:512.00KiB;backward::v26:512.00KiB;backward::v8:32.00MiB;backward::v32:512.00KiB;backward::v11:32.00MiB;do:512.00KiB;backward::v4:1.00MiB;backward::v7:16.00MiB;backward::v9:32.00MiB;backward::v10:32.00KiB;backward::v12:32.00MiB;backward::v14:32.00MiB;backward::v17:2.00MiB;backward::v18:1.00MiB;backward::v19:512.00KiB;backward::v23:4.00MiB;backward::v24:1.00MiB;backward::v25:512.00KiB;backward::v30:2.00MiB;backward::v31:512.00KiB;backward::v34:2.00MiB footprint-precision=exact peak=gmem:61.77MiB;rmem:0 persistent=gmem:3.25MiB
# roofline ideal-ns=40664 bound-by=memory
# performance root=Step::step predicted-ns=65862 wave=2/2
# compute-cost flops=bf16:1082130432@logical,1082130432@total,541065216@gpu,541065216@cta;f32:1099563008@logical,1099694080@total,549847040@gpu,549847040@cta precision=exact
# memory traffic=gmem:r155.00MiB/w150.50MiB@logical,r156.50MiB/w151.50MiB@total,r78.25MiB/w75.75MiB@gpu,r78.25MiB/w75.75MiB@cta;rmem:r4B/w0@logical,r8B/w0@total,r4B/w0@gpu,r4B/w0@cta footprint=k:128.00KiB;k_all:512.00KiB;v:128.00KiB;v_all:512.00KiB;q:512.00KiB;forward::qg:1.00MiB;forward::v2:2.00MiB;forward::kg:512.00KiB;forward::v5:1.00MiB;forward::v6:32.00MiB;forward::v8:32.00MiB;mask:2.00MiB;forward::scores:32.00MiB;forward::v10:32.00MiB;forward::probs:16.00MiB;forward::vg:512.00KiB;forward::v14:1.00MiB;forward::attended:512.00KiB footprint-precision=exact
# roofline ideal-ns=16849 bound-by=memory
# performance root=DecomposedCPForward::forward predicted-ns=22955 wave=2/2
# compute-cost flops=bf16:1082130432@logical,1082130432@total,541065216@gpu,541065216@cta;f32:1099563008@logical,1099694080@total,549847040@gpu,549847040@cta precision=exact
# memory traffic=gmem:r154.50MiB/w150.00MiB@logical,r156.00MiB/w151.00MiB@total,r78.00MiB/w75.50MiB@gpu,r78.00MiB/w75.50MiB@cta;rmem:r4B/w0@logical,r8B/w0@total,r4B/w0@gpu,r4B/w0@cta footprint=q:512.00KiB;qg:1.00MiB;v2:2.00MiB;k:256.00KiB;kg:512.00KiB;v5:1.00MiB;v6:32.00MiB;v8:32.00MiB;mask:2.00MiB;scores:32.00MiB;v10:32.00MiB;probs:16.00MiB;v:256.00KiB;vg:512.00KiB;v14:1.00MiB;attended:512.00KiB footprint-precision=exact
# roofline ideal-ns=16767 bound-by=memory
# performance root=DecomposedAttnForward::forward predicted-ns=22873 wave=2/2
# compute-cost flops=bf16:2148663296@logical,2149318656@total,1074659328@gpu,1074659328@cta;f32:2206728192@logical,2207252480@total,1103626240@gpu,1103626240@cta precision=exact
# memory traffic=gmem:r365.28MiB/w190.03MiB@logical,r370.03MiB/w194.53MiB@total,r185.02MiB/w97.27MiB@gpu,r185.02MiB/w97.27MiB@cta;rmem:r4B/w0@logical,r8B/w0@total,r4B/w0@gpu,r4B/w0@cta footprint=backward::v26:512.00KiB;v8:128.00KiB;backward::v32:512.00KiB;v11:128.00KiB;dy:512.00KiB;backward::v4:1.00MiB;saved[1]:256.00KiB;backward::v7:16.00MiB;backward::v8:32.00MiB;saved[0]:16.00MiB;backward::v9:32.00MiB;backward::v10:32.00KiB;backward::v11:32.00MiB;backward::v12:32.00MiB;backward::v14:32.00MiB;saved[3]:512.00KiB;backward::v17:2.00MiB;backward::v18:1.00MiB;backward::v19:512.00KiB;saved[2]:1.00MiB;backward::v23:4.00MiB;backward::v24:1.00MiB;backward::v25:512.00KiB;saved[4]:8.00MiB;backward::v30:2.00MiB;backward::v31:512.00KiB;backward::v34:2.00MiB footprint-precision=exact
# roofline ideal-ns=23815 bound-by=memory
# performance root=DecomposedCPBackward::backward predicted-ns=42907 wave=2/2
# compute-cost flops=bf16:2148663296@logical,2149318656@total,1074659328@gpu,1074659328@cta;f32:2206728192@logical,2207252480@total,1103626240@gpu,1103626240@cta precision=exact
# memory traffic=gmem:r364.78MiB/w189.53MiB@logical,r369.53MiB/w194.03MiB@total,r184.77MiB/w97.02MiB@gpu,r184.77MiB/w97.02MiB@cta;rmem:r4B/w0@logical,r8B/w0@total,r4B/w0@gpu,r4B/w0@cta footprint=dy:512.00KiB;v4:1.00MiB;saved[1]:256.00KiB;v7:16.00MiB;v8:32.00MiB;saved[0]:16.00MiB;v9:32.00MiB;v10:32.00KiB;v11:32.00MiB;v12:32.00MiB;v14:32.00MiB;saved[3]:512.00KiB;v17:2.00MiB;v18:1.00MiB;v19:512.00KiB;saved[2]:1.00MiB;v23:4.00MiB;v24:1.00MiB;v25:512.00KiB;v26:256.00KiB;saved[4]:8.00MiB;v30:2.00MiB;v31:512.00KiB;v32:256.00KiB;v34:2.00MiB footprint-precision=exact
# roofline ideal-ns=23733 bound-by=memory
# performance root=DecomposedAttnBackward::backward predicted-ns=42825 wave=2/2
=== DecomposedRecomp ===
# compute-cost flops=bf16:3239182336@logical,3239837696@total,1619918848@gpu,1619918848@cta;f32:4405854208@logical,4406640640@total,2203320320@gpu,2203320320@cta precision=exact
# memory traffic=gmem:r657.53MiB/w488.53MiB@logical,r665.03MiB/w495.03MiB@total,r332.52MiB/w247.52MiB@gpu,r332.52MiB/w247.52MiB@cta;rmem:r12B/w0@logical,r24B/w0@total,r12B/w0@gpu,r12B/w0@cta footprint=k:128.00KiB;forward::k_all:512.00KiB;v:128.00KiB;forward::v_all:512.00KiB;q:512.00KiB;forward::qg:1.00MiB;forward::v2:2.00MiB;forward::kg:512.00KiB;forward::v5:1.00MiB;forward::v6:32.00MiB;forward::v8:32.00MiB;mask:2.00MiB;forward::scores:32.00MiB;forward::v10:32.00MiB;forward::probs:16.00MiB;forward::vg:512.00KiB;forward::v14:1.00MiB;forward::attended:512.00KiB;backward::v38:512.00KiB;backward::v15:128.00KiB;backward::v43:512.00KiB;backward::v18:128.00KiB;backward::qg:1.00MiB;backward::v4:2.00MiB;backward::kg:512.00KiB;backward::v9:1.00MiB;backward::v10:32.00MiB;backward::v12:32.00MiB;backward::scores:32.00MiB;backward::v16:32.00MiB;do:512.00KiB;backward::v19:1.00MiB;backward::vg:512.00KiB;backward::v24:16.00MiB;backward::v25:32.00MiB;backward::v26:32.00MiB;backward::v27:32.00KiB;backward::v28:32.00MiB;backward::v29:32.00MiB;backward::v30:32.00MiB;backward::v31:2.00MiB;backward::v32:1.00MiB;backward::v33:512.00KiB;backward::v35:4.00MiB;backward::v36:1.00MiB;backward::v37:512.00KiB;backward::probs:16.00MiB;backward::v41:2.00MiB;backward::v42:512.00KiB;backward::v45:2.00MiB footprint-precision=exact peak=gmem:55.75MiB;rmem:0 persistent=gmem:3.25MiB
# roofline ideal-ns=54453 bound-by=memory
# performance root=Step::step predicted-ns=87669 wave=2/2
# compute-cost flops=bf16:1082130432@logical,1082130432@total,541065216@gpu,541065216@cta;f32:1099563008@logical,1099694080@total,549847040@gpu,549847040@cta precision=exact
# memory traffic=gmem:r155.00MiB/w150.50MiB@logical,r156.50MiB/w151.50MiB@total,r78.25MiB/w75.75MiB@gpu,r78.25MiB/w75.75MiB@cta;rmem:r4B/w0@logical,r8B/w0@total,r4B/w0@gpu,r4B/w0@cta footprint=k:128.00KiB;k_all:512.00KiB;v:128.00KiB;v_all:512.00KiB;q:512.00KiB;forward::qg:1.00MiB;forward::v2:2.00MiB;forward::kg:512.00KiB;forward::v5:1.00MiB;forward::v6:32.00MiB;forward::v8:32.00MiB;mask:2.00MiB;forward::scores:32.00MiB;forward::v10:32.00MiB;forward::probs:16.00MiB;forward::vg:512.00KiB;forward::v14:1.00MiB;forward::attended:512.00KiB footprint-precision=exact
# roofline ideal-ns=16849 bound-by=memory
# performance root=DecomposedCPForward::forward predicted-ns=22955 wave=2/2
# compute-cost flops=bf16:1082130432@logical,1082130432@total,541065216@gpu,541065216@cta;f32:1099563008@logical,1099694080@total,549847040@gpu,549847040@cta precision=exact
# memory traffic=gmem:r154.50MiB/w150.00MiB@logical,r156.00MiB/w151.00MiB@total,r78.00MiB/w75.50MiB@gpu,r78.00MiB/w75.50MiB@cta;rmem:r4B/w0@logical,r8B/w0@total,r4B/w0@gpu,r4B/w0@cta footprint=q:512.00KiB;qg:1.00MiB;v2:2.00MiB;k:256.00KiB;kg:512.00KiB;v5:1.00MiB;v6:32.00MiB;v8:32.00MiB;mask:2.00MiB;scores:32.00MiB;v10:32.00MiB;probs:16.00MiB;v:256.00KiB;vg:512.00KiB;v14:1.00MiB;attended:512.00KiB footprint-precision=exact
# roofline ideal-ns=16767 bound-by=memory
# performance root=DecomposedAttnForward::forward predicted-ns=22873 wave=2/2
# compute-cost flops=bf16:2157051904@logical,2157707264@total,1078853632@gpu,1078853632@cta;f32:3306291200@logical,3306946560@total,1653473280@gpu,1653473280@cta precision=exact
# memory traffic=gmem:r502.53MiB/w338.03MiB@logical,r508.53MiB/w343.53MiB@total,r254.27MiB/w171.77MiB@gpu,r254.27MiB/w171.77MiB@cta;rmem:r8B/w0@logical,r16B/w0@total,r8B/w0@gpu,r8B/w0@cta footprint=backward::v38:512.00KiB;v15:128.00KiB;backward::v43:512.00KiB;v18:128.00KiB;saved[0]:512.00KiB;backward::qg:1.00MiB;backward::v4:2.00MiB;saved[1]:256.00KiB;backward::kg:512.00KiB;backward::v9:1.00MiB;backward::v10:32.00MiB;backward::v12:32.00MiB;saved[2]:2.00MiB;backward::scores:32.00MiB;backward::v16:32.00MiB;dy:512.00KiB;backward::v19:1.00MiB;saved[3]:256.00KiB;backward::vg:512.00KiB;backward::v24:16.00MiB;backward::v25:32.00MiB;backward::v26:32.00MiB;backward::v27:32.00KiB;backward::v28:32.00MiB;backward::v29:32.00MiB;backward::v30:32.00MiB;backward::v31:2.00MiB;backward::v32:1.00MiB;backward::v33:512.00KiB;backward::v35:4.00MiB;backward::v36:1.00MiB;backward::v37:512.00KiB;backward::probs:16.00MiB;backward::v41:2.00MiB;backward::v42:512.00KiB;backward::v45:2.00MiB footprint-precision=exact
# roofline ideal-ns=37605 bound-by=memory
# performance root=DecomposedCPBackward::backward predicted-ns=64714 wave=2/2
# compute-cost flops=bf16:2157051904@logical,2157707264@total,1078853632@gpu,1078853632@cta;f32:3306291200@logical,3306946560@total,1653473280@gpu,1653473280@cta precision=exact
# memory traffic=gmem:r502.03MiB/w337.53MiB@logical,r508.03MiB/w343.03MiB@total,r254.02MiB/w171.52MiB@gpu,r254.02MiB/w171.52MiB@cta;rmem:r8B/w0@logical,r16B/w0@total,r8B/w0@gpu,r8B/w0@cta footprint=saved[0]:512.00KiB;qg:1.00MiB;v4:2.00MiB;saved[1]:256.00KiB;kg:512.00KiB;v9:1.00MiB;v10:32.00MiB;v12:32.00MiB;saved[2]:2.00MiB;scores:32.00MiB;v16:32.00MiB;dy:512.00KiB;v19:1.00MiB;saved[3]:256.00KiB;vg:512.00KiB;v24:16.00MiB;v25:32.00MiB;v26:32.00MiB;v27:32.00KiB;v28:32.00MiB;v29:32.00MiB;v30:32.00MiB;v31:2.00MiB;v32:1.00MiB;v33:512.00KiB;v35:4.00MiB;v36:1.00MiB;v37:512.00KiB;v38:256.00KiB;probs:16.00MiB;v41:2.00MiB;v42:512.00KiB;v43:256.00KiB;v45:2.00MiB footprint-precision=exact
# roofline ideal-ns=37523 bound-by=memory
# performance root=DecomposedAttnBackward::backward predicted-ns=64632 wave=2/2
```

Both choices lose, for opposite reasons that `autodiff --saved` and `analyze` expose immediately:

- **`DecomposedSave` blows HBM traffic on `O(T^2)` saved state.** `held` is `27000832` B per GPU,
  dominated by the `f32` score and `bf16` probability matrices (`16777216` B and `8388608` B per
  GPU). Writing them in forward and reading them back in backward drives global-memory traffic to
  `r263.27MiB/w173.02MiB@gpu`, overflows the 47.68 MiB L2 working set, and leaves the step
  `bound-by=memory` at `ideal-ns=40664` (`predicted-ns=65862`).
- **`DecomposedRecomp` cuts `held` to `524288` B, and runs even slower.** Dropping the interior of
  `DecomposedAttn` keeps only the gathered `k_all` and `v_all` buffers (`262144` B each), but
  recomputing decomposed primitives re-materializes the same `T x T` tensors in global memory
  during backward. Per-GPU `f32` work climbs by a third (`1653473280` to `2203320320` FLOPs) and
  global-memory traffic rises to `r332.52MiB/w247.52MiB@gpu` (`ideal-ns=54453`,
  `predicted-ns=87669`).

## 2. Sealing an opaque kernel contract with per-field saved state

A fused FlashAttention kernel never materializes `T x T` scores or probabilities in global memory:
forward returns `(o, lse)` where `lse` is one `f32` log-sum-exp scalar per query row and head, and
backward reconstructs probabilities in registers from `lse` alone.

To price and optimize a distributed step around that kernel, the opaque boundary belongs on local
`FlashAttention`, *inside* `OpaqueCP`:

- `FlashAttention` wraps `tf.flash_attention(q, k, v)` and registers `@autodiff.register(FlashAttention)`.
  Its rule extracts only tuple field `1` (`lse = ctx.call("tuple_get_item", call, ctx.constant(1))`)
  and emits `tf.flash_attention_bwd(do, q, k, v, lse)`, whose key and value gradients carry
  `Partial("sum")` across `cp`.
- `OpaqueCP` keeps the forward K/V `tf.reshard` (`Split(1)` to `Broadcast()`) *outside*
  `FlashAttention`. Because those gathers stay transparent, `differentiate` automatically emits the
  matching backward `Partial("sum")` to `Split(1)` `reduce_scatter`s on `dk` and `dv`, and callers
  can still pass `recompute=("OpaqueCP:k_all", "OpaqueCP:v_all")` to trade gathered K/V memory for
  one backward regather.

<!-- tilefoundry-source: attn_step.py -->

```python
@expr.register_op(dialect="tf", category="tutorial", name="flash_attention")
class FlashAttentionOp(expr.Op):
    """Causal GQA FlashAttention returning ``(o, lse)``."""

    q = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    k = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    v = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


@expr.register_op(dialect="tf", category="tutorial", name="flash_attention_bwd")
class FlashAttentionBwdOp(expr.Op):
    """Causal GQA FlashAttention backward reading only ``lse``."""

    do = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    q = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    k = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    v = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    lse = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())


def fa_outputs(q_ty: types.TensorType) -> tuple[types.TensorType, types.TensorType]:
    """Derive ``(o, lse)`` sharded types from *q_ty*."""
    b, t_q, h, d = (int(x) for x in q_ty.shape)
    q_shard = types.shard_layout_of(q_ty.layout)
    t_attr = q_shard.attrs[0] if q_shard is not None else Broadcast()
    owners = TARGET.storage_owners
    o_layout = ShardLayout.from_logical((b, t_q, h * d), MESH, (t_attr,), storage="gmem", owners=owners)
    lse_attr = Split(2) if isinstance(t_attr, Split) else Broadcast()
    lse_layout = ShardLayout.from_logical((b, h, t_q), MESH, (lse_attr,), storage="gmem", owners=owners)
    return (
        TensorType((b, t_q, h * d), q_ty.dtype, o_layout, "gmem"),
        TensorType((b, h, t_q), DType.f32, lse_layout, "gmem"),
    )


def fa_kv_grad(q_ty: types.TensorType, kv_ty: types.TensorType) -> types.TensorType:
    """Derive ``dk`` or ``dv`` layout, marking ``Partial('sum')`` over ``cp``."""
    q_shard = types.shard_layout_of(q_ty.layout)
    kv_shard = types.shard_layout_of(kv_ty.layout)
    if q_shard is not None and isinstance(q_shard.attrs[0], Split) and kv_shard is None:
        layout = ShardLayout.from_logical(
            kv_ty.shape, q_shard.mesh, (Partial("sum"),), storage="gmem", owners=TARGET.storage_owners
        )
        return TensorType(kv_ty.shape, kv_ty.dtype, layout, "gmem")
    return TensorType(kv_ty.shape, kv_ty.dtype, autodiff.gradient_layout(kv_ty.layout), "gmem")


@typeinfer.register(FlashAttentionOp)
def infer_fa_fwd(call: expr.Call, ctx) -> types.TupleType:
    """Infer output types for ``FlashAttentionOp``."""
    for label, arg in zip(("q", "k", "v"), call.args, strict=True):
        ir_utils.reject_partials(label, ctx.type_of(arg).layout)
    return types.TupleType(fa_outputs(ctx.type_of(call.args[0])))


@typeinfer.register(FlashAttentionBwdOp)
def infer_fa_bwd(call: expr.Call, ctx) -> types.TupleType:
    """Infer gradient types for ``FlashAttentionBwdOp``."""
    do_ty, q_ty, k_ty, v_ty, lse_ty = (ctx.type_of(arg) for arg in call.args)
    for label, ty in (("do", do_ty), ("q", q_ty), ("k", k_ty), ("v", v_ty), ("lse", lse_ty)):
        ir_utils.reject_partials(label, ty.layout)
    dq_ty = TensorType(q_ty.shape, q_ty.dtype, autodiff.gradient_layout(q_ty.layout), "gmem")
    return types.TupleType((dq_ty, fa_kv_grad(q_ty, k_ty), fa_kv_grad(q_ty, v_ty)))


def fa_relations(q_ty: types.TensorType, k_ty: types.TensorType, *, backward: bool):
    """Build polyhedral access relations for causal GQA attention."""
    b, t_q, h, d = (int(x) for x in q_ty.shape)
    t_k, kv = int(k_ty.shape[1]), int(k_ty.shape[2])
    g = h // kv
    dom = "ib, iq, ik, ikv, ig, id0"
    h_idx = f"{g} * ikv + ig"
    m_q = access.Relation(isl.map(f"{{ [{dom}] -> [ib, iq, {h_idx}, id0] }}"))
    m_kv = access.Relation(isl.map(f"{{ [{dom}] -> [ib, ik, ikv, id0] }}"))
    m_o = access.Relation(isl.map(f"{{ [{dom}] -> [ib, iq, {d} * ({h_idx}) + id0] }}"))
    m_lse = access.Relation(isl.map(f"{{ [{dom}] -> [ib, {h_idx}, iq] }}"))
    boundaries = (m_o, m_q, m_kv, m_kv, m_lse, m_q, m_kv, m_kv) if backward else (m_q, m_kv, m_kv, m_o, m_lse)
    return access.iterating((b, t_q, t_k, kv, g, d), boundaries)


@access.register_relation(FlashAttentionOp)
def access_fa_fwd(call: expr.Call, ctx):
    """Return operand and result access relations for ``FlashAttentionOp``."""
    return fa_relations(ctx.type_of(call.args[0]), ctx.type_of(call.args[1]), backward=False)


@access.register_relation(FlashAttentionBwdOp)
def access_fa_bwd(call: expr.Call, ctx):
    """Return operand and result access relations for ``FlashAttentionBwdOp``."""
    return fa_relations(ctx.type_of(call.args[1]), ctx.type_of(call.args[2]), backward=True)


@cost.register(FlashAttentionOp)
def cost_fa_fwd(call: expr.Call, ctx: cost.Context) -> cost.Cost:
    """Charge causal GQA forward attention FLOPs and HBM traffic."""
    inputs = cost.input_types(call, ctx)
    flops = 2 * int(ir_utils.numel(inputs[0])) * int(ctx.type_of(call.args[1]).shape[1])
    return cost.operation(inputs[0].dtype, flops, cost.traffic(inputs, cost.output_type(call, ctx)))


@cost.register(FlashAttentionBwdOp)
def cost_fa_bwd(call: expr.Call, ctx: cost.Context) -> cost.Cost:
    """Charge FlashAttention backward FLOPs (5x forward matmul equivalent) and HBM traffic."""
    inputs = cost.input_types(call, ctx)
    flops = 5 * int(ir_utils.numel(inputs[1])) * int(ctx.type_of(call.args[2]).shape[1])
    return cost.operation(inputs[1].dtype, flops, cost.traffic(inputs, cost.output_type(call, ctx)))


def eval_local_fa_fwd(q, k, v, q_pos):
    """Evaluate causal GQA attention on one shard, returning ``(o, lse)``."""
    b, t_q, h, d = q.shape
    t_k, kv = k.shape[1], k.shape[2]
    g = h // kv
    qf = q.float().view(b, t_q, kv, g, d).permute(0, 2, 3, 1, 4)
    kf = k.float().view(b, t_k, kv, 1, d).permute(0, 2, 3, 1, 4)
    vf = v.float().view(b, t_k, kv, 1, d).permute(0, 2, 3, 1, 4)
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * SCALE
    masked = scores.masked_fill(torch.arange(t_k, device=q.device) > q_pos.unsqueeze(1), float("-inf"))
    lse = torch.logsumexp(masked, dim=-1)
    probs = torch.exp(masked - lse.unsqueeze(-1)).to(q.dtype)
    out = torch.matmul(probs, vf.to(q.dtype)).permute(0, 3, 1, 2, 4).reshape(b, t_q, h * d)
    return out, lse.reshape(b, h, t_q)


def eval_local_fa_bwd(do, q, k, v, lse, q_pos):
    """Reconstruct causal GQA probabilities from saved ``lse`` and compute local gradients."""
    b, t_q, h, d = q.shape
    t_k, kv = k.shape[1], k.shape[2]
    g = h // kv
    qf = q.float().view(b, t_q, kv, g, d).permute(0, 2, 3, 1, 4)
    kf = k.float().view(b, t_k, kv, 1, d).permute(0, 2, 3, 1, 4)
    vf = v.float().view(b, t_k, kv, 1, d).permute(0, 2, 3, 1, 4)
    dof = do.float().view(b, t_q, kv, g, d).permute(0, 2, 3, 1, 4)
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * SCALE
    masked = scores.masked_fill(torch.arange(t_k, device=q.device) > q_pos.unsqueeze(1), float("-inf"))
    probs = torch.exp(masked - lse.view(b, kv, g, t_q, 1))
    dv = torch.matmul(probs.transpose(-1, -2), dof).sum(dim=2).permute(0, 2, 1, 3)
    dp = torch.matmul(dof, vf.transpose(-1, -2))
    delta = (dof * torch.matmul(probs, vf)).sum(dim=-1, keepdim=True)
    ds = probs * (dp - delta) * SCALE
    dq = torch.matmul(ds, kf).permute(0, 3, 1, 2, 4).reshape(b, t_q, h, d)
    dk = torch.matmul(ds.transpose(-1, -2), qf).sum(dim=2).permute(0, 2, 1, 3)
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


PLACEMENTS = tuple(types.Placement({"gpu": rank}) for rank in range(CP))


def eval_sharded_fa(ctx, q_idx: int, fn):
    """Dispatch *fn* across every placement of the ``cp`` mesh."""
    fields = ctx.result_type.fields
    holders = tuple(arg.tensor for arg in ctx.args)
    q_h = holders[q_idx]
    q_shard = types.shard_layout_of(q_h.type.layout)
    placements = evaluator.common_placements(*holders) or (PLACEMENTS if q_shard is not None else ())
    if not placements:
        tensors = tuple(h.tensor for h in holders)
        held = fn(*tensors, torch.arange(tensors[q_idx].shape[1], device=tensors[q_idx].device))
    else:
        full_pos = (
            torch.arange(int(q_h.type.shape[1]))
            .view(1, -1, 1, 1)
            .expand(tuple(int(x) for x in q_h.type.shape))
            .contiguous()
        )
        each = []
        for p in placements:
            tensors = tuple(h.to_local(p) for h in holders)
            q_pos = q_h.window(full_pos.to(tensors[q_idx].device), q_shard, p)[0, :, 0, 0]
            each.append((p, fn(*tensors, q_pos)))
        held = tuple(tuple((p, out[i]) for p, out in each) for i in range(len(fields)))
    return evaluator.TupleValue(
        tuple(
            evaluator.TensorValue(rt_core.ShardTensor(field, data))
            for field, data in zip(fields, held, strict=True)
        )
    )


@evaluator.register(FlashAttentionOp)
def eval_fa_fwd_op(ctx):
    """Evaluate ``FlashAttentionOp`` across placements."""
    return eval_sharded_fa(ctx, 0, eval_local_fa_fwd)


@evaluator.register(FlashAttentionBwdOp)
def eval_fa_bwd_op(ctx):
    """Evaluate ``FlashAttentionBwdOp`` across placements."""
    return eval_sharded_fa(ctx, 1, eval_local_fa_bwd)


@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class FlashAttention:
    """Opaque local FlashAttention boundary returning ``(o, lse)``."""

    mesh = MESH

    @func
    def forward(q: Q, k: KVALL, v: KVALL):
        with mesh:
            return tf.flash_attention(q, k, v)


@autodiff.register(FlashAttention)
def flash_attention_rule(call: expr.Call, cotangent, ctx: autodiff.Context) -> tuple:
    """Differentiate ``FlashAttention`` using only ``lse`` (tuple field 1)."""
    q, k, v = call.args
    if cotangent[0] is None:
        return (None, None, None)
    lse = ctx.call("tuple_get_item", call, ctx.constant(1))
    grads = ctx.call("flash_attention_bwd", cotangent[0], q, k, v, lse)
    return tuple(ctx.call("tuple_get_item", grads, ctx.constant(i)) for i in range(3))


@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class OpaqueCP:
    """Transparent context-parallel gathers outside the opaque FlashAttention Module."""

    mesh = MESH
    attn = FlashAttention

    @func
    def forward(q: Q, k: KVT, v: KVT):
        with mesh:
            k_all = tf.reshard(k, layout=KVALL.layout, storage="gmem")
            v_all = tf.reshard(v, layout=KVALL.layout, storage="gmem")
            o, _ = attn(q, k_all, v_all)
            return o


def make_opaque_step(*recompute: str):
    """Differentiate ``OpaqueCP`` and wrap forward and backward into one step."""
    fwd, bwd = differentiate(OpaqueCP, wrt=("q", "k", "v"), recompute=recompute)

    @module(entry="step", target=TARGET, topologies=TOPOLOGIES)
    class Step:
        mesh = MESH
        forward, backward = fwd, bwd

        @func
        def step(q: Q, k: KVT, v: KVT, do: OUT):
            with mesh:
                out, saved = forward(q, k, v)
                dq, dk, dv = backward(do, saved)
                return out, dq, dk, dv

    return Step, fwd, bwd


OpaqueSave, OpaqueSaveFwd, OpaqueSaveBwd = make_opaque_step()
OpaqueRegather, OpaqueRegatherFwd, OpaqueRegatherBwd = make_opaque_step(
    "OpaqueCP:k_all", "OpaqueCP:v_all"
)


@module(entry="check_step", target=TARGET, topologies=TOPOLOGIES)
class CheckOpaque:
    """Gather the sharded step outputs so ``tilefoundry check`` compares whole tensors."""

    mesh = MESH
    forward, backward = OpaqueSaveFwd, OpaqueSaveBwd

    @func
    def check_step(q: Q, k: KVT, v: KVT, do: OUT):
        with mesh:
            out, saved = forward(q, k, v)
            dq, dk, dv = backward(do, saved)
            return (
                tf.reshard(out, layout=Layout((B, T, H * D)), storage="gmem"),
                tf.reshard(dq, layout=Layout((B, T, H, D)), storage="gmem"),
                tf.reshard(dk, layout=Layout((B, T, KV, D)), storage="gmem"),
                tf.reshard(dv, layout=Layout((B, T, KV, D)), storage="gmem"),
            )
```

```bash
set -euo pipefail
tilefoundry autodiff --wrt q,k,v --saved attn_step.py:OpaqueCP
echo "---"
tilefoundry autodiff --wrt q,k,v \
  --recompute OpaqueCP:k_all --recompute OpaqueCP:v_all \
  --saved attn_step.py:OpaqueCP
```

```text
saved    shape             bytes   layout    buffer   from
q        (1, 1024, 8, 64)  524288  Split(1)  q        parameter
k_all    (1, 1024, 2, 64)  262144  -         k_all    reshard  attn_step.py:327
v_all    (1, 1024, 2, 64)  262144  -         v_all    reshard  attn_step.py:328
attn[1]  (1, 8, 1024)      16384   Split(2)  attn[1]  call attn  attn_step.py:329
held                       540672
parameters                 524288
---
saved    shape             bytes   layout    buffer   from
q        (1, 1024, 8, 64)  524288  Split(1)  q        parameter
k        (1, 1024, 2, 64)  131072  Split(1)  k        parameter
v        (1, 1024, 2, 64)  131072  Split(1)  v        parameter
attn[1]  (1, 8, 1024)      16384   Split(2)  attn[1]  call attn  attn_step.py:329
held                       16384
parameters                 786432
```

Per-field saved-value packing keeps only what the rule touches: `FlashAttention` returned
`(o, lse)`, yet `attn[0]` (`o`, `524288` B per GPU) is absent from `saved` and only `attn[1]`
(`lse`, `16384` B per GPU, `Split(2)`) is retained. Adding `--recompute OpaqueCP:k_all` and
`--recompute OpaqueCP:v_all` drops the two `262144` B gathered buffers as well, leaving `16384` B
as the *entire* non-parameter `held` state per GPU while `k` and `v` stay saved in their half-size
`Split(1)` parameter shards (`131072` B each).

Now price both opaque variants with `analyze`:

```bash
set -euo pipefail
for variant in OpaqueSave OpaqueRegather; do
  echo "=== $variant ==="
  tilefoundry analyze "attn_step.py:$variant" "$variant.txt" \
    --compute-cost --memory --roofline --performance
  grep -E '^# (compute-cost|memory|roofline|performance) ' "$variant.txt"
done
```

```text
=== OpaqueSave ===
# compute-cost flops=bf16:3758096384@logical,3758096384@total,1879048192@gpu,1879048192@cta precision=exact
# memory traffic=gmem:r5.03MiB/w3.53MiB@logical,r6.03MiB/w4.03MiB@total,r3.02MiB/w2.02MiB@gpu,r3.02MiB/w2.02MiB@cta footprint=k:128.00KiB;forward::k_all:512.00KiB;v:128.00KiB;forward::v_all:512.00KiB;q:512.00KiB;forward::v0[0]:1.00MiB;forward::v0[1]:48.00KiB;do:512.00KiB;backward::v8[0]:1.00MiB;backward::v8[1]:512.00KiB;backward::v8[2]:512.00KiB;backward::v13:128.00KiB;backward::v16:128.00KiB footprint-precision=exact peak=gmem:3.27MiB persistent=gmem:1.25MiB
# roofline ideal-ns=1899 bound-by=compute
# performance root=Step::step predicted-ns=2064 wave=2/2
# compute-cost flops=bf16:1073741824@logical,1073741824@total,536870912@gpu,536870912@cta precision=exact
# memory traffic=gmem:r2.00MiB/w1.53MiB@logical,r2.50MiB/w1.53MiB@total,r1.25MiB/w784.00KiB@gpu,r1.25MiB/w784.00KiB@cta footprint=k:128.00KiB;k_all:512.00KiB;v:128.00KiB;v_all:512.00KiB;q:512.00KiB;forward::v0[0]:1.00MiB;forward::v0[1]:32.00KiB footprint-precision=exact
# roofline ideal-ns=543 bound-by=compute
# performance root=OpaqueCPForward::forward predicted-ns=625 wave=2/2
# compute-cost flops=bf16:1073741824@logical,1073741824@total,536870912@gpu,536870912@cta precision=exact
# memory traffic=gmem:r1.50MiB/w1.03MiB@logical,r2.00MiB/w1.03MiB@total,r1.00MiB/w528.00KiB@gpu,r1.00MiB/w528.00KiB@cta footprint=q:512.00KiB;k:256.00KiB;v:256.00KiB;v0[0]:1.00MiB;v0[1]:32.00KiB footprint-precision=exact
# roofline ideal-ns=543 bound-by=compute
# performance root=FlashAttention::forward predicted-ns=543 wave=2/2
# compute-cost flops=bf16:2684354560@logical,2684354560@total,1342177280@gpu,1342177280@cta precision=exact
# memory traffic=gmem:r3.03MiB/w2.00MiB@logical,r3.53MiB/w2.50MiB@total,r1.77MiB/w1.25MiB@gpu,r1.77MiB/w1.25MiB@cta footprint=dy:512.00KiB;saved[0]:512.00KiB;saved[1]:256.00KiB;saved[2]:256.00KiB;saved[3]:16.00KiB;v8[0]:1.00MiB;v8[1]:512.00KiB;v8[2]:512.00KiB;v13:128.00KiB;v16:128.00KiB footprint-precision=exact
# roofline ideal-ns=1357 bound-by=compute
# performance root=OpaqueCPBackward::backward predicted-ns=1439 wave=2/2
=== OpaqueRegather ===
# compute-cost flops=bf16:3758096384@logical,3758096384@total,1879048192@gpu,1879048192@cta precision=exact
# memory traffic=gmem:r5.53MiB/w4.03MiB@logical,r6.53MiB/w4.53MiB@total,r3.27MiB/w2.27MiB@gpu,r3.27MiB/w2.27MiB@cta footprint=k:128.00KiB;forward::k_all:512.00KiB;v:128.00KiB;forward::v_all:512.00KiB;q:512.00KiB;forward::v0[0]:1.00MiB;forward::v0[1]:48.00KiB;backward::k_all:512.00KiB;backward::v_all:512.00KiB;do:512.00KiB;backward::v10[0]:1.00MiB;backward::v10[1]:512.00KiB;backward::v10[2]:512.00KiB;backward::v15:128.00KiB;backward::v18:128.00KiB footprint-precision=exact peak=gmem:3.27MiB persistent=gmem:1.25MiB
# roofline ideal-ns=1899 bound-by=compute
# performance root=Step::step predicted-ns=2146 wave=2/2
# compute-cost flops=bf16:1073741824@logical,1073741824@total,536870912@gpu,536870912@cta precision=exact
# memory traffic=gmem:r2.00MiB/w1.53MiB@logical,r2.50MiB/w1.53MiB@total,r1.25MiB/w784.00KiB@gpu,r1.25MiB/w784.00KiB@cta footprint=k:128.00KiB;k_all:512.00KiB;v:128.00KiB;v_all:512.00KiB;q:512.00KiB;forward::v0[0]:1.00MiB;forward::v0[1]:32.00KiB footprint-precision=exact
# roofline ideal-ns=543 bound-by=compute
# performance root=OpaqueCPForward::forward predicted-ns=625 wave=2/2
# compute-cost flops=bf16:1073741824@logical,1073741824@total,536870912@gpu,536870912@cta precision=exact
# memory traffic=gmem:r1.50MiB/w1.03MiB@logical,r2.00MiB/w1.03MiB@total,r1.00MiB/w528.00KiB@gpu,r1.00MiB/w528.00KiB@cta footprint=q:512.00KiB;k:256.00KiB;v:256.00KiB;v0[0]:1.00MiB;v0[1]:32.00KiB footprint-precision=exact
# roofline ideal-ns=543 bound-by=compute
# performance root=FlashAttention::forward predicted-ns=543 wave=2/2
# compute-cost flops=bf16:2684354560@logical,2684354560@total,1342177280@gpu,1342177280@cta precision=exact
# memory traffic=gmem:r3.53MiB/w2.50MiB@logical,r4.03MiB/w3.00MiB@total,r2.02MiB/w1.50MiB@gpu,r2.02MiB/w1.50MiB@cta footprint=saved[1]:128.00KiB;k_all:512.00KiB;saved[2]:128.00KiB;v_all:512.00KiB;dy:512.00KiB;saved[0]:512.00KiB;saved[3]:16.00KiB;v10[0]:1.00MiB;v10[1]:512.00KiB;v10[2]:512.00KiB;v15:128.00KiB;v18:128.00KiB footprint-precision=exact
# roofline ideal-ns=1357 bound-by=compute
# performance root=OpaqueCPBackward::backward predicted-ns=1521 wave=2/2
```

Global-memory reads fall 87x (`r263.27MiB` to `r3.02MiB` per GPU), peak global memory drops from
`61.77MiB` to `3.27MiB`, and the step flips from `bound-by=memory` to `bound-by=compute`
(`ideal-ns=1899`, `predicted-ns=2064`, a 31.9x lower floor than `DecomposedSave`). Comparing
`OpaqueSave` against `OpaqueRegather` prices the communication-memory trade-off directly:
regathering `k_all` and `v_all` in backward frees `524288` B of held activation buffers without
recomputing a single attention FLOP (`bf16:1879048192@gpu` in both), adding `256 KiB` of per-GPU
read/write traffic and `82` ns (`predicted-ns=2146`).

Because `FlashAttention` owns a registered autodiff contract, `differentiate` treats its body as
sealed and refuses any `--recompute` selector aimed at it:

```bash
set -euo pipefail
set +e
tilefoundry autodiff --wrt q,k,v --recompute FlashAttention --saved attn_step.py:OpaqueCP 2>&1
status=$?
set -e
[ "$status" -ne 0 ] || { echo "expected FlashAttention recompute to be refused" >&2; exit 1; }
```

```text
tilefoundry: error: recompute 'FlashAttention': 'FlashAttention' has an autodiff rule; differentiate does not enter it
```

## 3. A runtime twin, and holding forward and backward to the contract

`analyze` prices the contract; `check` verifies that a concrete runtime implementation agrees with
the differentiated sharded HIR on every forward output and input gradient. `FastStep` mirrors
`CheckOpaque`'s module hierarchy (`forward` -> `attn`, plus `backward`) and executes PyTorch's
fused causal GQA `scaled_dot_product_attention` and autograd.

On `bf16` (`2^-9 = 1.95e-3` per rounding), `out` and `dq` land once while `dk` and `dv` land once
on each `cp` shard before the `Partial("sum")` to `Split(1)` reduction sums the two halves, so
`rel_l2` with `--max 5e-3` bounds all four outputs tightly. Writing `--json check.json` checks
every bound on the device and records the structured verdict:

<!-- tilefoundry-source: twin.py -->

```python
#!/usr/bin/env python3
"""A fused FlashAttention runtime twin for the context-parallel training step."""

from __future__ import annotations

import torch
from attn_step import (
    SCALE,
    B,
    CheckOpaque,
    D,
    FlashAttention,
    H,
    OpaqueSaveBwd,
    OpaqueSaveFwd,
    T,
)
from torch.nn import functional

from tilefoundry import runtime


def fused_sdpa(q, k, v):
    """Run PyTorch fused causal GQA scaled dot-product attention."""
    attended = functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=True
    )
    return attended.transpose(1, 2).reshape(B, T, H * D)


@runtime.module(FlashAttention)
class FastAttn:
    """Runtime twin for the opaque ``FlashAttention`` Module."""

    @runtime.func
    def forward(self, q, k, v):
        """Return fused output ``o`` and causal ``lse``."""
        g = H // k.shape[2]
        qf = q.float().view(B, T, k.shape[2], g, D).permute(0, 2, 3, 1, 4)
        kf = k.float().view(B, T, k.shape[2], 1, D).permute(0, 2, 3, 1, 4)
        idx = torch.arange(T, device=q.device)
        scores = (torch.matmul(qf, kf.transpose(-1, -2)) * SCALE).masked_fill(
            idx > idx.unsqueeze(1), float("-inf")
        )
        lse = torch.logsumexp(scores, dim=-1).reshape(B, H, T)
        return fused_sdpa(q, k, v), lse


@runtime.module(OpaqueSaveFwd)
class FastForward:
    """Runtime twin for the differentiated forward Module."""

    attn = FastAttn

    @runtime.func
    def forward(self, q, k, v):
        """Return ``(out, (q, k, v, lse))``."""
        out, lse = self.attn.forward(q, k, v)
        return out, (q, k, v, lse)


@runtime.module(OpaqueSaveBwd)
class FastBackward:
    """Runtime twin for the differentiated backward Module."""

    @runtime.func
    def backward(self, dy, saved):
        """Return ``(dq, dk, dv)`` via fused SDPA autograd."""
        q, k, v, _ = saved
        with torch.enable_grad():
            qr, kr, vr = (t.detach().requires_grad_(True) for t in (q, k, v))
            dq, dk, dv = torch.autograd.grad(fused_sdpa(qr, kr, vr), (qr, kr, vr), dy)
        return dq.detach(), dk.detach(), dv.detach()


@runtime.module(CheckOpaque)
class FastStep:
    """Runtime twin for the full forward-and-backward training step."""

    forward = FastForward
    backward = FastBackward

    @runtime.func
    def check_step(self, q, k, v, do):
        """Run ``forward`` and ``backward`` and return ``(out, dq, dk, dv)``."""
        out, saved = self.forward.forward(q, k, v)
        dq, dk, dv = self.backward.backward(do, saved)
        return out, dq, dk, dv
```

```bash
set -euo pipefail
tilefoundry check twin.py:FastStep --inputs random --json check.json \
  --out 'output[0]' --fn rel_l2 --max 5e-3 \
  --out 'output[1]' --fn rel_l2 --max 5e-3 \
  --out 'output[2]' --fn rel_l2 --max 5e-3 \
  --out 'output[3]' --fn rel_l2 --max 5e-3
```

```python
import json
from pathlib import Path

report = json.loads(Path("check.json").read_text(encoding="utf-8"))
run = report["runs"][0]
print(f"{report['target']}  reference={run['reference']}  passed={report['passed']}")
for out in run["outputs"]:
    fn = out["fns"][0]
    shape = ",".join(str(x) for x in out["shape"])
    verdict = "PASS" if fn["passed"] else "FAIL"
    print(f"  {out['path']}  {out['dtype']}[{shape}]  {fn['fn']}(max={fn['max']:g})  {verdict}")
```

```text
twin.py:FastStep  reference=evaluator on CheckOpaque.check_step  passed=True
  output[0]  bf16[1,1024,512]  rel_l2(max=0.005)  PASS
  output[1]  bf16[1,1024,8,64]  rel_l2(max=0.005)  PASS
  output[2]  bf16[1,1024,2,64]  rel_l2(max=0.005)  PASS
  output[3]  bf16[1,1024,2,64]  rel_l2(max=0.005)  PASS
```

`examples/fsdp_training` extends sharded `autodiff` verification across multi-step FSDP and HSDP
parameter updates, and `examples/qwen3_training` scales this same `@autodiff.register` opaque
FlashAttention + transparent collective pattern to an 8-GPU `(pp, data, ep, cp)` Qwen3-MoE training
step across recompute and overlap schedules. `tilefoundry autodiff --help` documents recompute
selectors and `--saved`, `tilefoundry analyze --help` lists the cost and memory analyses,
`tilefoundry check --help` states every predicate and how to derive a tolerance for a dtype, and
`tilefoundry spec` is the normative reference behind all three.
