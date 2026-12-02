"""Independent expanded and composite CPAttention training steps."""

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
                return attention(q, k_all, v_all)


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


def training(name: str, recompute: str):
    """A complete forward/backward training step for the selected authored boundary."""
    source = ExpandedStage if name == "expanded" else CompositeStage
    generated_forward, generated_backward = differentiate(
        dataclasses.replace(source, name="Stage0"),
        wrt=("q", "k", "v"),
        recompute=("FlashAttention0",) + (("Stage0",) if recompute == "layer" else ()),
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
