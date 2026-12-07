"""CPAttention training steps: the gathers written outside the kernel, and inside it.

Each pair is one recompute choice. ``Stage0`` is the example's own first stage.
"""

from __future__ import annotations

import dataclasses

from examples.qwen3_training import model
from examples.qwen3_training.configs import CONFIGS, FULL
from tilefoundry.dsl import *

SIZE = dataclasses.replace(
    FULL,
    layers=2,
    hidden=64,
    q_heads=4,
    kv_heads=2,
    head_dim=16,
    experts=8,
    top_k=2,
    expert_hidden=32,
    vocab=128,
    tokens=16,
)
CONFIG = CONFIGS["cp"]
TYPES = model.Shapes(CONFIG, SIZE, 0).types()
Q, KVt, KVall = TYPES["Q"], TYPES["KVt"], TYPES["KVall"]
KERNELS = model.build_kernels(CONFIG, SIZE, 0)
ATTENTION = KERNELS["CPAttention"].children["attention"]
COMPOSITE = KERNELS["CPAttention"]


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class Expanded:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)
    attention = ATTENTION

    @func
    def forward(q: Q, k: KVt, v: KVt):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                k_all = tf.reshard(k, layout=KVall.layout, storage="gmem")
                v_all = tf.reshard(v, layout=KVall.layout, storage="gmem")
                o, _ = attention(q, k_all, v_all)
                return o


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class Composite:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)
    cp_attention = COMPOSITE

    @func
    def forward(q: Q, k: KVt, v: KVt):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                return cp_attention(q, k, v)


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class ExpandedStage:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)
    inner = Expanded

    @func
    def forward(q: Q, k: KVt, v: KVt):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                return inner(q, k, v)


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class CompositeStage:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)
    inner = Composite

    @func
    def forward(q: Q, k: KVt, v: KVt):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                return inner(q, k, v)


@module(entry="forward", target=model.TARGET, topologies=model.TOPOLOGIES)
class StackedCompositeStage:
    mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)
    layers = ModuleList(Composite, 2)

    @func
    def forward(q: Q, k: KVt, v: KVt):
        with mesh:
            with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                cur = q
                for i in range(2):
                    o = layers[i](cur, k, v)
                    cur = cur + tf.reshape(o, new_shape=Q.shape)
                return cur


def training(source, *layer: str):
    """A complete forward/backward training step of *source*; *layer* also recomputes the stage."""
    generated_forward, generated_backward = differentiate(
        dataclasses.replace(source, name="Stage0"),
        wrt=("q", "k", "v"),
        recompute=layer,
    )

    @module(entry="step", target=model.TARGET, topologies=model.TOPOLOGIES)
    class Step:
        mesh = Mesh(("gpu",), (CONFIG.pp, CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.AXES)
        forward, backward = generated_forward, generated_backward

        @func
        def step(q: Q, k: KVt, v: KVt, dq: Q, dk: KVt, dv: KVt):
            with mesh:
                with Mesh(mesh[0], layout=(CONFIG.data, CONFIG.ep, CONFIG.cp), names=model.INNER):
                    out, saved = forward(q, k, v)
                    gq, gk, gv = backward(out, saved)
                    return out, gq + dq, gk + dk, gv + dv

    return Step


ExpandedNone = training(ExpandedStage)
CompositeNone = training(CompositeStage)
ExpandedLayer = training(ExpandedStage, "Stage0")
CompositeLayer = training(CompositeStage, "Stage0")
Stage0 = model.build_stage(CONFIG, SIZE, 0)
