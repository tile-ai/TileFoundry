"""Recursive kernel boundary contracts: pass boundaries, flops, @reference, and vjp/save."""

from __future__ import annotations

from typing import Tuple

import pytest
import torch

from tests.core._corpus import reload
from tests.core.fixtures.autodiff import kcp_vjp as fixture
from tilefoundry import analysis, core, inspection, runtime
from tilefoundry.dsl import *
from tilefoundry.interfaces import evaluator
from tilefoundry.ir import core as ir_core
from tilefoundry.ir import expr, types, utils
from tilefoundry.passes.transforms import differentiate as diff_pass
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

CUDA_TARGET = cuda.Target("nvidia.h200_sxm")
CTA_TOPO = (Topology("cta", 1),)
GPU_TOPO = (Topology("gpu", 2),)


def loaded(mod: ir_core.Module):
    return mod.load(runtime.DictResource({}))


def global_tensor(value) -> torch.Tensor:
    if isinstance(value, core.ShardTensor):
        return value.to_global().tensor
    return value


def attention_forward_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    scores = q @ k.transpose(-1, -2)
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    return probs @ v, lse


def attention_backward_lse_ref(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lse: torch.Tensor,
):
    scores = q @ k.transpose(-1, -2)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = probs @ v
    dv = probs.transpose(-1, -2) @ dout
    dp = dout @ v.transpose(-1, -2)
    ds = probs * (dp - (dout * out).sum(dim=-1, keepdim=True))
    dq = ds @ k
    dk = ds.transpose(-1, -2) @ q
    return dq, dk, dv


def attention_backward_full_ref(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
):
    scores = q @ k.transpose(-1, -2)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    dv = probs.transpose(-1, -2) @ dout
    dp = dout @ v.transpose(-1, -2)
    ds = probs * (dp - (dout * out).sum(dim=-1, keepdim=True))
    dq = ds @ k
    dk = ds.transpose(-1, -2) @ q
    return dq, dk, dv


@module(entry="run", target=CUDA_TARGET, topologies=CTA_TOPO)
class FlashAttnFwdKernel:
    @func
    def run(
        q: Tensor[(8, 4), "f32", "gmem"],
        k: Tensor[(8, 4), "f32", "gmem"],
        v: Tensor[(8, 4), "f32", "gmem"],
    ) -> Tuple[Tensor[(8, 4), "f32", "gmem"], Tensor[(8,), "f32", "gmem"]]:
        pass

    def impl(q, k, v):
        return attention_forward_ref(q, k, v)


@module(entry="run", target=CUDA_TARGET, topologies=CTA_TOPO)
class FlashAttnBwdFullKernel:
    @func
    def run(
        dout: Tensor[(8, 4), "f32", "gmem"],
        q: Tensor[(8, 4), "f32", "gmem"],
        k: Tensor[(8, 4), "f32", "gmem"],
        v: Tensor[(8, 4), "f32", "gmem"],
        out: Tensor[(8, 4), "f32", "gmem"],
        lse: Tensor[(8,), "f32", "gmem"],
    ) -> Tuple[
        Tensor[(8, 4), "f32", "gmem"],
        Tensor[(8, 4), "f32", "gmem"],
        Tensor[(8, 4), "f32", "gmem"],
    ]:
        pass

    def impl(dout, q, k, v, out, lse):
        return attention_backward_full_ref(dout, q, k, v, out, lse)


@module(entry="run", target=CUDA_TARGET, topologies=CTA_TOPO)
class FlashAttnBwdLseKernel:
    @func
    def run(
        dout: Tensor[(8, 4), "f32", "gmem"],
        q: Tensor[(8, 4), "f32", "gmem"],
        k: Tensor[(8, 4), "f32", "gmem"],
        v: Tensor[(8, 4), "f32", "gmem"],
        lse: Tensor[(8,), "f32", "gmem"],
    ) -> Tuple[
        Tensor[(8, 4), "f32", "gmem"],
        Tensor[(8, 4), "f32", "gmem"],
        Tensor[(8, 4), "f32", "gmem"],
    ]:
        pass

    def impl(dout, q, k, v, lse):
        return attention_backward_lse_ref(dout, q, k, v, lse)


def test_boundary_module_save_and_tuple_projection_shrink_fwd_bwd_state() -> None:
    @module(entry="forward", target=CUDA_TARGET, topologies=CTA_TOPO)
    class SingleModuleCompactAttn:
        @func
        def forward(
            q: Tensor[(8, 4), "f32", "gmem"],
            k: Tensor[(8, 4), "f32", "gmem"],
            v: Tensor[(8, 4), "f32", "gmem"],
        ) -> Tuple[Tensor[(8, 4), "f32", "gmem"], Tensor[(8,), "f32", "gmem"]]:
            pass

        @func
        def save(
            q: Tensor[(8, 4), "f32", "gmem"],
            k: Tensor[(8, 4), "f32", "gmem"],
            v: Tensor[(8, 4), "f32", "gmem"],
            output: Tuple[Tensor[(8, 4), "f32", "gmem"], Tensor[(8,), "f32", "gmem"]],
        ):
            return q, k, v, output[1]

        @func
        def vjp(
            dout: Tensor[(8, 4), "f32", "gmem"],
            dlse: Tensor[(8,), "f32", "gmem"],
            q: Tensor[(8, 4), "f32", "gmem"],
            k: Tensor[(8, 4), "f32", "gmem"],
            v: Tensor[(8, 4), "f32", "gmem"],
            lse: Tensor[(8,), "f32", "gmem"],
        ) -> Tuple[
            Tensor[(8, 4), "f32", "gmem"],
            Tensor[(8, 4), "f32", "gmem"],
            Tensor[(8, 4), "f32", "gmem"],
        ]:
            pass

        def forward_impl(q, k, v):
            return attention_forward_ref(q, k, v)

        def vjp_impl(dout, dlse, q, k, v, lse):
            return attention_backward_lse_ref(dout, q, k, v, lse)

    @module(entry="forward", target=CUDA_TARGET, topologies=CTA_TOPO)
    class FullSaveAttn:
        fwd_kernel = FlashAttnFwdKernel
        bwd_kernel = FlashAttnBwdFullKernel

        @func
        def forward(
            q: Tensor[(8, 4), "f32", "gmem"],
            k: Tensor[(8, 4), "f32", "gmem"],
            v: Tensor[(8, 4), "f32", "gmem"],
        ):
            with Mesh(("cta",), (1,), ("b",)):
                raw = fwd_kernel(q, k, v)
                return raw[0]

        @func
        def save(
            q: Tensor[(8, 4), "f32", "gmem"],
            k: Tensor[(8, 4), "f32", "gmem"],
            v: Tensor[(8, 4), "f32", "gmem"],
            raw: Tuple[Tensor[(8, 4), "f32", "gmem"], Tensor[(8,), "f32", "gmem"]],
        ):
            with Mesh(("cta",), (1,), ("b",)):
                return q, k, v, raw[0], raw[1]

        @func
        def vjp(
            dout: Tensor[(8, 4), "f32", "gmem"],
            q: Tensor[(8, 4), "f32", "gmem"],
            k: Tensor[(8, 4), "f32", "gmem"],
            v: Tensor[(8, 4), "f32", "gmem"],
            out: Tensor[(8, 4), "f32", "gmem"],
            lse: Tensor[(8,), "f32", "gmem"],
        ):
            with Mesh(("cta",), (1,), ("b",)):
                return bwd_kernel(dout, q, k, v, out, lse)

    @module(entry="forward", target=CUDA_TARGET, topologies=CTA_TOPO)
    class LseOnlyAttn:
        fwd_kernel = FlashAttnFwdKernel
        bwd_kernel = FlashAttnBwdLseKernel

        @func
        def forward(
            q: Tensor[(8, 4), "f32", "gmem"],
            k: Tensor[(8, 4), "f32", "gmem"],
            v: Tensor[(8, 4), "f32", "gmem"],
        ):
            with Mesh(("cta",), (1,), ("b",)):
                raw = fwd_kernel(q, k, v)
                return raw[0]

        @func
        def save(
            q: Tensor[(8, 4), "f32", "gmem"],
            k: Tensor[(8, 4), "f32", "gmem"],
            v: Tensor[(8, 4), "f32", "gmem"],
            raw: Tuple[Tensor[(8, 4), "f32", "gmem"], Tensor[(8,), "f32", "gmem"]],
        ):
            with Mesh(("cta",), (1,), ("b",)):
                return q, k, v, raw[1]

        @func
        def vjp(
            dout: Tensor[(8, 4), "f32", "gmem"],
            q: Tensor[(8, 4), "f32", "gmem"],
            k: Tensor[(8, 4), "f32", "gmem"],
            v: Tensor[(8, 4), "f32", "gmem"],
            lse: Tensor[(8,), "f32", "gmem"],
        ):
            with Mesh(("cta",), (1,), ("b",)):
                return bwd_kernel(dout, q, k, v, lse)

    single_fwd, single_bwd = differentiate(SingleModuleCompactAttn, wrt=("q", "k", "v"))
    full_fwd, full_bwd = differentiate(FullSaveAttn, wrt=("q", "k", "v"))
    lse_fwd, lse_bwd = differentiate(LseOnlyAttn, wrt=("q", "k", "v"))

    assert [utils.tensor_bytes(row.type) for row in diff_pass.saved_values(single_fwd)] == [
        128,
        128,
        128,
        32,
    ]
    assert [utils.tensor_bytes(row.type) for row in diff_pass.saved_values(full_fwd)] == [
        128,
        128,
        128,
        128,
        32,
    ]
    assert [utils.tensor_bytes(row.type) for row in diff_pass.saved_values(lse_fwd)] == [
        128,
        128,
        128,
        32,
    ]

    assert single_fwd.children == {}
    assert single_bwd.children == {}
    script = inspection.as_script((single_fwd, single_bwd))
    assert "pass" in script
    restored_fwd = reload(script, single_fwd.name)
    restored_bwd = reload(script, single_bwd.name)
    assert inspection.as_script(restored_fwd) == inspection.as_script(single_fwd)
    assert inspection.as_script(restored_bwd) == inspection.as_script(single_bwd)

    gen = torch.Generator().manual_seed(11)
    q = torch.randn((8, 4), generator=gen, dtype=torch.float32)
    k = torch.randn((8, 4), generator=gen, dtype=torch.float32)
    v = torch.randn((8, 4), generator=gen, dtype=torch.float32)
    dout = torch.randn((8, 4), generator=gen, dtype=torch.float32)
    dlse = torch.zeros((8,), dtype=torch.float32)

    rq, rk, rv = (t.clone().requires_grad_(True) for t in (q, k, v))
    ref_out, _ = attention_forward_ref(rq, rk, rv)
    ref_grads = torch.autograd.grad(ref_out, (rq, rk, rv), dout)

    out_single, _, saved_single = evaluator.evaluate(loaded(single_fwd), q, k, v)
    grads_single = evaluator.evaluate(loaded(single_bwd), dout, dlse, saved_single)
    torch.testing.assert_close(out_single, ref_out.detach(), rtol=1e-5, atol=1e-5)
    for got, want in zip(grads_single, ref_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

    for fwd_mod, bwd_mod, expected_bwd_read in (
        (full_fwd, full_bwd, 128 * 5 + 32),
        (lse_fwd, lse_bwd, 128 * 4 + 32),
    ):
        out, saved = evaluator.evaluate(loaded(fwd_mod), q, k, v)
        grads = evaluator.evaluate(loaded(bwd_mod), dout, saved)
        torch.testing.assert_close(out, ref_out.detach(), rtol=1e-5, atol=1e-5)
        for got, want in zip(grads, ref_grads, strict=True):
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

        checked_bwd, bwd_fn = analysis.check_program(bwd_mod, bwd_mod.entry_function())
        mem_res = analysis.analyze(checked_bwd, bwd_fn, analysis=("compute-cost", "memory"))
        mem_meta = expr.get_metadata(mem_res.function, analysis.RegionMemoryMetadata)
        assert mem_meta.traffic.storage.of("gmem").total.read == expected_bwd_read


def test_non_differentiable_modules_skip_inactive_paths_and_refuse_active_wrt() -> None:
    @module(entry="prep", target=cpu.Target())
    class FeaturePrep:
        @func
        def prep(x: Tensor[(4, 4), "f32"]) -> Tensor[(4, 4), "f32"]:
            pass

        def impl(x):
            return torch.tanh(x * 2.0)

    @module(entry="prep", target=cpu.Target())
    class HirFeaturePrep:
        vjp = None

        @func
        def prep(x: Tensor[(4, 4), "f32"]):
            return x * 2.0

    prep_script = inspection.as_script(HirFeaturePrep)
    assert "vjp = None" in prep_script
    assert inspection.as_script(reload(prep_script, HirFeaturePrep.name)) == prep_script

    for prep_cls in (FeaturePrep, HirFeaturePrep):
        @module(entry="forward", target=cpu.Target())
        class LinearHead:
            prep = prep_cls

            @func
            def forward(x: Tensor[(4, 4), "f32"], w: Tensor[(4, 4), "f32"]):
                feats = prep(x)
                return feats * w

        with pytest.raises(ValueError, match=f"module '{prep_cls.name}' defines no 'vjp'"):
            differentiate(prep_cls, wrt=("x",))

        with pytest.raises(ValueError, match=f"module '{prep_cls.name}' defines no 'vjp'"):
            differentiate(LinearHead, wrt=("x", "w"))

        fwd, bwd = differentiate(LinearHead, wrt=("w",))
        rows = diff_pass.saved_values(fwd)
        assert [row.name for row in rows] == ["feats"]

        gen = torch.Generator().manual_seed(23)
        x = torch.randn((4, 4), generator=gen, dtype=torch.float32)
        w = torch.randn((4, 4), generator=gen, dtype=torch.float32)
        dy = torch.randn((4, 4), generator=gen, dtype=torch.float32)
        out, saved = evaluator.evaluate(loaded(fwd), x, w)
        dw = evaluator.evaluate(loaded(bwd), dy, saved)
        expected_feats = torch.tanh(x * 2.0) if prep_cls is FeaturePrep else (x * 2.0)
        torch.testing.assert_close(out, expected_feats * w, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(dw, dy * expected_feats, rtol=1e-6, atol=1e-6)


def test_loop_per_field_tuple_saving_stacks_only_read_projection() -> None:
    @module(entry="forward", target=cpu.Target())
    class LoopedRopeProjection:
        @func
        def forward(
            q: Tensor[(2, 2, 1, 4), "f32"],
            k: Tensor[(2, 2, 1, 4), "f32"],
            cos: Tensor[(2, 4), "f32"],
            sin: Tensor[(2, 4), "f32"],
            pos: Tensor[(2,), "i32"],
        ):
            cur = q
            for _ in range(3):
                cur, _ = tf.rope(cur, k, cos, sin, pos)
            return cur

    fwd, bwd = differentiate(LoopedRopeProjection, wrt=("q",))
    rows = diff_pass.saved_values(fwd)
    assert not any(isinstance(row.type, types.TupleType) for row in rows)
    assert not any(row.type.shape == (3, 2, 2, 1, 4) for row in rows)


@module(entry="run", target=cpu.Target(), topologies=GPU_TOPO)
class CompressH0:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def run(
        hm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
    ) -> Tensor[(1,), "f32", (1,) @ mesh, "gmem"]:
        pass

    def impl(hm_all):
        return hm_all[:1].clone()


@module(entry="run", target=cpu.Target(), topologies=GPU_TOPO)
class ExpandH0:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def run(
        h0: Tensor[(1,), "f32", (1,) @ mesh, "gmem"],
    ) -> Tensor[(2,), "f32", (2,) @ mesh, "gmem"]:
        pass

    def impl(h0):
        return torch.cat((h0, torch.zeros_like(h0)), dim=0)


@module(entry="forward", target=cpu.Target(), topologies=GPU_TOPO)
class KCPCompact:
    mesh = Mesh(("gpu",), (2,), names=("cp",))
    compress_h0 = CompressH0
    expand_h0 = ExpandH0

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            hm = tf.summary(x)
            hm_all = tf.reshard(hm, layout=(2,), storage="gmem")
            return tf.recur(x, hm_all, mesh.cp)

    @func
    def save(
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        hm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
    ):
        with mesh:
            return x, compress_h0(hm_all)

    @func
    def vjp(
        do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        h0: Tensor[(1,), "f32", (1,) @ mesh, "gmem"],
    ):
        with mesh:
            hm_rebuilt = expand_h0(h0)
            dhm = tf.bwd_summary(do, x)
            dhm_all = tf.reshard(dhm, layout=(2,), storage="gmem")
            return tf.bwd_recur(do, x, hm_rebuilt, dhm_all, mesh.cp)


@module(entry="forward", target=cpu.Target(), topologies=GPU_TOPO)
class CompactLayer:
    mesh = Mesh(("gpu",), (2,), names=("cp",))
    kcp = KCPCompact

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            prepared = x * 1.25
            return kcp(prepared)


@module(entry="forward", target=cpu.Target(), topologies=GPU_TOPO)
class CompactThreeCall:
    mesh = Mesh(("gpu",), (2,), names=("cp",))
    kcp = KCPCompact

    @func
    def forward(
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        scale: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
    ):
        with mesh:
            for _ in range(3):
                x = kcp(x * scale)
            return x


@pytest.mark.parametrize(
    ("recompute", "expected_names", "expected_local_bytes"),
    [
        ((), ["x", "h0"], [4, 4]),
        (("KCPCompact:hm_all",), ["x", "hm"], [4, 4]),
    ],
    ids=["compact_save", "recompute_save_input"],
)
def test_save_hook_shrinks_fwd_bwd_state_and_roundtrips(
    recompute: tuple[str, ...],
    expected_names: list[str],
    expected_local_bytes: list[int],
) -> None:
    x = torch.tensor([2.0, 3.0], dtype=torch.float32)
    bases = (
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([5.0, 7.0]),
    )
    fwd, bwd = differentiate(KCPCompact, wrt=("x",), recompute=recompute)
    rows = diff_pass.saved_values(fwd)
    assert [row.name for row in rows] == expected_names
    assert rows[0].parameter
    assert [utils.tensor_bytes(core.local_type(row.type)) for row in rows] == expected_local_bytes

    text = inspection.as_script((fwd, bwd))
    restored_fwd = reload(text, fwd.name)
    restored_bwd = reload(text, bwd.name)
    assert inspection.as_script(restored_fwd) == inspection.as_script(fwd)
    assert inspection.as_script(restored_bwd) == inspection.as_script(bwd)

    for cotangent in bases:
        out, saved = evaluator.evaluate(loaded(KCPCompact), fixture.split_input(x)), None
        out_pair, saved = evaluator.evaluate(loaded(fwd), fixture.split_input(x))
        dx = evaluator.evaluate(loaded(bwd), fixture.split_input(cotangent), saved)
        torch.testing.assert_close(global_tensor(out), torch.tensor([4.0, 21.0]), rtol=0, atol=0)
        torch.testing.assert_close(
            global_tensor(out_pair), torch.tensor([4.0, 21.0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            global_tensor(dx), fixture.autograd_kcp(x, cotangent), rtol=0, atol=0
        )


def test_save_hook_preserves_caller_lifting_and_compact_loop_stacks() -> None:
    x = torch.tensor([2.0, 3.0], dtype=torch.float32)
    do = torch.tensor([5.0, 7.0], dtype=torch.float32)

    layer_fwd, layer_bwd = differentiate(CompactLayer, wrt=("x",))
    layer_rows = diff_pass.saved_values(layer_fwd)
    assert [row.name for row in layer_rows] == ["prepared", "kcp.saved[1]"]
    assert [utils.tensor_bytes(core.local_type(row.type)) for row in layer_rows] == [4, 4]
    out, saved = evaluator.evaluate(loaded(layer_fwd), fixture.split_input(x))
    dx = evaluator.evaluate(loaded(layer_bwd), fixture.split_input(do), saved)
    torch.testing.assert_close(
        global_tensor(out), fixture.forward_math(x * 1.25)[0], rtol=0, atol=0
    )
    torch.testing.assert_close(
        global_tensor(dx), fixture.autograd_kcp(x * 1.25, do) * 1.25, rtol=0, atol=0
    )

    loop_fwd, loop_bwd = differentiate(CompactThreeCall, wrt=("x", "scale"))
    loop_rows = diff_pass.saved_values(loop_fwd)
    compact_stack = next(row for row in loop_rows if row.name.startswith("kcp.saved"))
    assert core.local_type(compact_stack.type).shape == (3, 1)
    assert utils.tensor_bytes(core.local_type(compact_stack.type)) == 12

    scale = torch.tensor([0.5, 0.75], dtype=torch.float32)
    out, saved = evaluator.evaluate(
        loaded(loop_fwd), fixture.split_input(x), fixture.split_input(scale)
    )
    gx, gs = evaluator.evaluate(loaded(loop_bwd), fixture.split_input(do), saved)
    tx, ts = x.clone().requires_grad_(True), scale.clone().requires_grad_(True)
    cur = tx
    for _ in range(3):
        cur = fixture.forward_math(cur * ts)[0]
    ref_gx, ref_gs = torch.autograd.grad(cur, (tx, ts), do)
    torch.testing.assert_close(global_tensor(gx), ref_gx, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(global_tensor(gs), ref_gs, rtol=1e-6, atol=1e-6)


@module(entry="forward", target=CUDA_TARGET, topologies=GPU_TOPO)
class HirSummaryChild:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            return x * x


@module(entry="forward", target=CUDA_TARGET, topologies=GPU_TOPO)
class ReferenceBoundarySummaryChild:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
    ) -> Tensor[(2 @ mesh.cp,), "f32", "gmem"]:
        pass

    @forward.reference
    def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
        with mesh:
            return tf.reshard(x * x, layout=(2 @ mesh.cp,), storage="gmem")


@module(entry="forward", target=CUDA_TARGET, topologies=GPU_TOPO)
class StubBoundarySummaryChild:
    mesh = Mesh(("gpu",), (2,), names=("cp",))

    @func
    def forward(
        x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
    ) -> Tensor[(2 @ mesh.cp,), "f32", "gmem"]:
        pass

    def impl(x):
        return x * x


def make_recursive_kcp(summary_impl: ir_core.Module) -> ir_core.Module:
    @module(entry="forward", target=CUDA_TARGET, topologies=GPU_TOPO)
    class RecursiveKCP:
        mesh = Mesh(("gpu",), (2,), names=("cp",))
        summary_step = summary_impl

        @func
        def forward(x: Tensor[(2 @ mesh.cp,), "f32", "gmem"]):
            with mesh:
                hm = summary_step(x)
                hm_all = tf.reshard(hm, layout=(2,), storage="gmem")
                return tf.recur(x, hm_all, mesh.cp)

        @func
        def vjp(
            do: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
            x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
            hm_all: Tensor[(2,), "f32", (2,) @ mesh, "gmem"],
        ):
            with mesh:
                dhm = tf.bwd_summary(do, x)
                dhm_all = tf.reshard(dhm, layout=(2,), storage="gmem")
                return tf.bwd_recur(do, x, hm_all, dhm_all, mesh.cp)

    @module(entry="forward", target=CUDA_TARGET, topologies=GPU_TOPO)
    class OuterModel:
        mesh = Mesh(("gpu",), (2,), names=("cp",))
        block = RecursiveKCP

        @func
        def forward(
            x: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
            w: Tensor[(2 @ mesh.cp,), "f32", "gmem"],
        ):
            with mesh:
                scaled = x * w
                return block(scaled)

    return OuterModel


@pytest.mark.parametrize(
    "impl",
    [HirSummaryChild, ReferenceBoundarySummaryChild, StubBoundarySummaryChild],
    ids=["hir_child", "reference_boundary_child", "pass_stub_boundary_child"],
)
def test_recursive_module_contract_is_indifferent_to_child_realization(
    impl: ir_core.Module,
) -> None:
    model = make_recursive_kcp(impl)
    fwd, bwd = differentiate(
        model,
        wrt=("x", "w"),
        recompute=("RecursiveKCP:hm_all", "RecursiveKCP:hm"),
    )
    rows = diff_pass.saved_values(fwd)
    assert [row.name for row in rows] == ["scaled", "x", "w"]

    text = inspection.as_script((fwd, bwd))
    restored_fwd = reload(text, fwd.name)
    restored_bwd = reload(text, bwd.name)
    assert inspection.as_script(restored_fwd) == inspection.as_script(fwd)
    assert inspection.as_script(restored_bwd) == inspection.as_script(bwd)

    param_type = fwd.entry_function().params[0].type

    def cuda_split(values: torch.Tensor) -> core.ShardTensor:
        return core.ShardTensor(
            param_type,
            (
                (Placement({"gpu": 0}), values[:1]),
                (Placement({"gpu": 1}), values[1:]),
            ),
        )

    x = torch.tensor([2.0, 3.0], dtype=torch.float32)
    w = torch.tensor([1.5, 0.5], dtype=torch.float32)
    do = torch.tensor([5.0, 7.0], dtype=torch.float32)
    out, saved = evaluator.evaluate(loaded(fwd), cuda_split(x), cuda_split(w))
    dx, dw = evaluator.evaluate(loaded(bwd), cuda_split(do), saved)

    tx, tw = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    ref_y = fixture.forward_math(tx * tw)[0]
    ref_dx, ref_dw = torch.autograd.grad(ref_y, (tx, tw), do)
    torch.testing.assert_close(global_tensor(out), ref_y.detach(), rtol=0, atol=0)
    torch.testing.assert_close(global_tensor(dx), ref_dx, rtol=0, atol=0)
    torch.testing.assert_close(global_tensor(dw), ref_dw, rtol=0, atol=0)

    checked_bwd, bwd_fn = analysis.check_program(bwd, bwd.entry_function())
    res = analysis.analyze(checked_bwd, bwd_fn, analysis=("compute-cost", "memory"))
    meta = expr.get_metadata(res.function, analysis.ComputeCostMetadata)
    assert meta.flops.of("f32").total > 0


def test_fusion_boundary_prices_gmem_vs_smem_identically_for_stub_reference_and_hir() -> None:
    def make_pair(mode: str, storage: str) -> ir_core.Module:
        if mode == "stub_boundary":

            @module(entry="run", target=CUDA_TARGET, topologies=CTA_TOPO)
            class StageOne:
                @func
                def run(
                    x: Tensor[(32, 32), "f32", "gmem"],
                ) -> Tensor[(32, 32), "f32", storage]:
                    pass

            @module(entry="run", target=CUDA_TARGET, topologies=CTA_TOPO)
            class StageTwo:
                @func
                def run(
                    h: Tensor[(32, 32), "f32", storage],
                ) -> Tensor[(32, 32), "f32", "gmem"]:
                    pass

        elif mode == "reference_boundary":

            @module(entry="run", target=CUDA_TARGET, topologies=CTA_TOPO)
            class StageOne:
                @func
                def run(
                    x: Tensor[(32, 32), "f32", "gmem"],
                ) -> Tensor[(32, 32), "f32", storage]:
                    pass

                @run.reference
                def run(x: Tensor[(32, 32), "f32", "gmem"]):
                    with Mesh(("cta",), (1,), ("b",)):
                        y = x * 2.0 + 1.0
                        return tf.reshard(y, (32, 32), storage)

            @module(entry="run", target=CUDA_TARGET, topologies=CTA_TOPO)
            class StageTwo:
                @func
                def run(
                    h: Tensor[(32, 32), "f32", storage],
                ) -> Tensor[(32, 32), "f32", "gmem"]:
                    pass

                @run.reference
                def run(h: Tensor[(32, 32), "f32", storage]):
                    with Mesh(("cta",), (1,), ("b",)):
                        z = h * 3.0 + 5.0
                        return tf.reshard(z, (32, 32), "gmem")

        else:

            @module(entry="run", target=CUDA_TARGET, topologies=CTA_TOPO)
            class StageOne:
                @func
                def run(x: Tensor[(32, 32), "f32", "gmem"]):
                    with Mesh(("cta",), (1,), ("b",)):
                        rx = tf.reshard(x, (32, 32), "rmem")
                        ry = rx * 2.0 + 1.0
                        return tf.reshard(ry, (32, 32), storage)

            @module(entry="run", target=CUDA_TARGET, topologies=CTA_TOPO)
            class StageTwo:
                @func
                def run(h: Tensor[(32, 32), "f32", storage]):
                    with Mesh(("cta",), (1,), ("b",)):
                        rh = tf.reshard(h, (32, 32), "rmem")
                        return tf.reshard(rh * 3.0, (32, 32), "gmem")

        @module(entry="run", target=CUDA_TARGET, topologies=CTA_TOPO)
        class Pipeline:
            s1 = StageOne
            s2 = StageTwo

            @func
            def run(x: Tensor[(32, 32), "f32", "gmem"]):
                with Mesh(("cta",), (1,), ("b",)):
                    return s2(s1(x))

        return Pipeline

    metrics: dict[
        tuple[str, str], tuple[int, int, dict[str, int], int, int, analysis.Precision]
    ] = {}
    for mode in ("stub_boundary", "reference_boundary", "hir_rmem"):
        for storage in ("gmem", "smem"):
            prog = make_pair(mode, storage)
            checked, fn = analysis.check_program(prog, prog.entry_function())
            res = analysis.analyze(
                checked, fn, analysis=("compute-cost", "memory", "roofline", "performance")
            )
            mem = expr.get_metadata(res.function, analysis.RegionMemoryMetadata)
            cost_meta = expr.get_metadata(res.function, analysis.ComputeCostMetadata)
            roof_meta = expr.get_metadata(res.function, analysis.RooflineMetadata)
            flops_spread = cost_meta.flops.of("f32")
            flops = 0 if flops_spread is None else flops_spread.total
            gmem_traffic = mem.traffic.storage.of("gmem").total
            peaks = {peak.memory_level: peak.peak_bytes for peak in mem.peaks}
            metrics[mode, storage] = (
                gmem_traffic.read,
                gmem_traffic.write,
                peaks,
                flops,
                roof_meta.memory_ns,
                cost_meta.precision,
            )

    assert (
        metrics["stub_boundary", "gmem"][:2]
        == metrics["reference_boundary", "gmem"][:2]
        == metrics["hir_rmem", "gmem"][:2]
        == (8192, 8192)
    )
    assert (
        metrics["stub_boundary", "smem"][:2]
        == metrics["reference_boundary", "smem"][:2]
        == metrics["hir_rmem", "smem"][:2]
        == (4096, 4096)
    )
    assert (
        metrics["stub_boundary", "smem"][2]["gmem"]
        == metrics["reference_boundary", "smem"][2]["gmem"]
        == metrics["hir_rmem", "smem"][2]["gmem"]
        == 8192
    )
    assert (
        metrics["stub_boundary", "smem"][2]["smem"]
        == metrics["reference_boundary", "smem"][2]["smem"]
        == metrics["hir_rmem", "smem"][2]["smem"]
        == 4096
    )
    assert metrics["stub_boundary", "gmem"][2] == metrics["reference_boundary", "gmem"][2]
    assert metrics["stub_boundary", "smem"][3] == 0
    assert metrics["reference_boundary", "smem"][3] == 4 * 32 * 32
    assert metrics["stub_boundary", "smem"][5] is analysis.Precision.LOWER_BOUND
    assert metrics["reference_boundary", "smem"][5] is analysis.Precision.EXACT
    assert metrics["reference_boundary", "gmem"][4] > metrics["reference_boundary", "smem"][4] > 0
    assert metrics["stub_boundary", "gmem"][4] > metrics["stub_boundary", "smem"][4] > 0


def test_invalid_save_hook_declarations_are_refused() -> None:
    @module(entry="forward", target=cpu.Target())
    class BadArity:
        @func
        def forward(x: Tensor[(2,), "f32"]):
            return x * 2.0

        @func
        def save(x: Tensor[(2,), "f32"]):
            return x, x

        @func
        def vjp(do: Tensor[(2,), "f32"], x: Tensor[(2,), "f32"]):
            return 2.0 * do * x

    with pytest.raises(ValueError, match="BadArity.save returns 2 values; expected 1"):
        differentiate(BadArity, wrt=("x",))

    @module(entry="forward", target=cpu.Target())
    class BadType:
        @func
        def forward(x: Tensor[(2,), "f32"]):
            return x * 2.0

        @func
        def save(x: Tensor[(2,), "f32"]):
            return tf.cast(x, "f16")

        @func
        def vjp(do: Tensor[(2,), "f32"], x: Tensor[(2,), "f32"]):
            return 2.0 * do * x

    with pytest.raises(ValueError, match="VJP parameter 'x' saved value"):
        differentiate(BadType, wrt=("x",))


def test_pass_boundary_enforces_distributed_ownership_and_refuses_hidden_collectives() -> None:
    mesh = Mesh((Topology("gpu", 2),), (2,), names=("cp",))
    partial_type = TensorType(
        (2,),
        DType.f32,
        ShardLayout.from_logical(
            (2,), mesh, (Partial("sum"),), storage="gmem", owners=CUDA_TARGET.storage_owners
        ),
        "gmem",
    )

    with pytest.raises(expr.VerifyError, match="Broadcast on distributed 'gpu' axis 0"):

        @module(entry="run", target=CUDA_TARGET, topologies=GPU_TOPO)
        class HiddenAllGather:
            m = Mesh(("gpu",), (2,), names=("cp",))

            @func
            def run(
                x: Tensor[(2 @ m.cp,), "f32", "gmem"],
            ) -> Tensor[(2,), "f32", (2,) @ m, "gmem"]:
                pass

    with pytest.raises(expr.VerifyError, match="Broadcast on distributed 'gpu' axis 0"):

        @module(entry="run", target=CUDA_TARGET, topologies=GPU_TOPO)
        class HiddenAllReduce:
            m = Mesh(("gpu",), (2,), names=("cp",))

            @func
            def run(x: partial_type) -> Tensor[(2,), "f32", (2,) @ m, "gmem"]:
                pass

    with pytest.raises(expr.VerifyError, match="reduce-scatters Partial input to Split"):

        @module(entry="run", target=CUDA_TARGET, topologies=GPU_TOPO)
        class HiddenReduceScatter:
            m = Mesh(("gpu",), (2,), names=("cp",))

            @func
            def run(x: partial_type) -> Tensor[(2 @ m.cp,), "f32", "gmem"]:
                pass

    pp_topos = (Topology("gpu", 4),)
    pp_target = cuda.Target("nvidia.h200_sxm", device_count=4)
    pp_mesh = Mesh(pp_topos, (2, 2), names=("pp", "cp"))
    stage0_type = TensorType(
        (2,),
        DType.f32,
        ShardLayout.from_logical(
            (2,),
            pp_mesh[0],
            (Broadcast(), Split(0)),
            storage="gmem",
            owners=pp_target.storage_owners,
        ),
        "gmem",
    )
    stage1_type = TensorType(
        (2,),
        DType.f32,
        ShardLayout.from_logical(
            (2,),
            pp_mesh[1],
            (Broadcast(), Split(0)),
            storage="gmem",
            owners=pp_target.storage_owners,
        ),
        "gmem",
    )
    with pytest.raises(expr.VerifyError, match="disjoint or mismatched 'gpu' unit sets"):

        @module(entry="run", target=pp_target, topologies=pp_topos)
        class HiddenSendRecv:
            @func
            def run(x: stage0_type) -> stage1_type:
                pass

    with pytest.raises(expr.VerifyError, match="contains a distributed 'gpu' Reshard"):

        @module(entry="run", target=CUDA_TARGET, topologies=GPU_TOPO)
        class HiddenReferenceCollective:
            m = Mesh(("gpu",), (2,), names=("cp",))

            @func
            def run(
                x: Tensor[(2 @ m.cp,), "f32", "gmem"],
            ) -> Tensor[(2 @ m.cp,), "f32", "gmem"]:
                pass

            @run.reference
            def run(x: Tensor[(2 @ m.cp,), "f32", "gmem"]):
                with m:
                    gathered = tf.reshard(x, layout=(2,), storage="gmem")
                    return tf.reshard(gathered, layout=(2 @ m.cp,), storage="gmem")


def test_distributed_comm_comp_codesign_overlaps_collectives_with_boundary_kernels() -> None:
    cp_target = cuda.Target("nvidia.h200_sxm", device_count=2)
    cp_mesh = Mesh(GPU_TOPO, (2,), names=("cp",))
    split_qkvo = TensorType(
        (8, 4),
        DType.f32,
        ShardLayout.from_logical(
            (8, 4), cp_mesh, (Split(0),), storage="gmem", owners=cp_target.storage_owners
        ),
        "gmem",
    )
    split_lse = TensorType(
        (8,),
        DType.f32,
        ShardLayout.from_logical(
            (8,), cp_mesh, (Split(0),), storage="gmem", owners=cp_target.storage_owners
        ),
        "gmem",
    )
    gathered_kv = TensorType(
        (8, 4),
        DType.f32,
        ShardLayout.from_logical(
            (8, 4), cp_mesh, (Broadcast(),), storage="gmem", owners=cp_target.storage_owners
        ),
        "gmem",
    )
    partial_kv = TensorType(
        (8, 4),
        DType.f32,
        ShardLayout.from_logical(
            (8, 4), cp_mesh, (Partial("sum"),), storage="gmem", owners=cp_target.storage_owners
        ),
        "gmem",
    )

    @module(entry="forward", target=cp_target, topologies=GPU_TOPO)
    class DistributedFlashAttn:
        @func
        def forward(
            q: split_qkvo, k_all: gathered_kv, v_all: gathered_kv
        ) -> Tuple[split_qkvo, split_lse]:
            pass

        @func
        def save(
            q: split_qkvo,
            k_all: gathered_kv,
            v_all: gathered_kv,
            output: Tuple[split_qkvo, split_lse],
        ):
            return q, k_all, v_all, output[1]

        @func
        def vjp(
            dout: split_qkvo,
            dlse: split_lse,
            q: split_qkvo,
            k_all: gathered_kv,
            v_all: gathered_kv,
            lse: split_lse,
        ) -> Tuple[split_qkvo, partial_kv, partial_kv]:
            pass

        def forward_impl(q, k_all, v_all):
            return attention_forward_ref(q, k_all, v_all)

        def vjp_impl(dout, dlse, q, k_all, v_all, lse):
            return attention_backward_lse_ref(dout, q, k_all, v_all, lse)

    @module(entry="forward", target=cp_target, topologies=GPU_TOPO)
    class LocalBranchProject:
        @func
        def forward(x: split_qkvo) -> split_qkvo:
            pass

        @func
        def vjp(dy: split_qkvo, x: split_qkvo) -> split_qkvo:
            pass

        def forward_impl(x):
            return x * x

        def vjp_impl(dy, x):
            return 2.0 * dy * x

    @module(entry="forward", target=cp_target, topologies=GPU_TOPO)
    class OverlappedCPBlock:
        mesh = Mesh(("gpu",), (2,), names=("cp",))
        attn = DistributedFlashAttn
        branch = LocalBranchProject

        @func
        def forward(q: split_qkvo, k: split_qkvo, v: split_qkvo):
            with mesh:
                k_all = tf.reshard(k, layout=gathered_kv.layout, storage="gmem")
                v_all = tf.reshard(v, layout=gathered_kv.layout, storage="gmem")
                side = branch(q)
                attn_out, _ = attn(q, k_all, v_all)
                return attn_out + side

    fwd, bwd = differentiate(OverlappedCPBlock, wrt=("q", "k", "v"))

    checked_fwd, fwd_fn = analysis.check_program(fwd, fwd.entry_function())
    fwd_res = analysis.analyze(checked_fwd, fwd_fn, analysis=("compute-cost", "memory"))
    fwd_mem = expr.get_metadata(fwd_res.function, analysis.RegionMemoryMetadata)
    assert fwd_mem.traffic.communication.of("gpu").total.write == 128

    checked_bwd, bwd_fn = analysis.check_program(bwd, bwd.entry_function())
    bwd_res = analysis.analyze(checked_bwd, bwd_fn, analysis=("compute-cost", "memory"))
    bwd_mem = expr.get_metadata(bwd_res.function, analysis.RegionMemoryMetadata)
    assert bwd_mem.traffic.communication.of("gpu").total.read > 0
    bwd_script = inspection.as_script(bwd)
    assert bwd_script.count("tf.reshard(") == 2

    def split_2gpu(t: torch.Tensor) -> core.ShardTensor:
        return core.ShardTensor(
            split_qkvo,
            (
                (Placement({"gpu": 0}), t[:4]),
                (Placement({"gpu": 1}), t[4:]),
            ),
        )

    gen = torch.Generator().manual_seed(37)
    q = torch.randn((8, 4), generator=gen, dtype=torch.float32)
    k = torch.randn((8, 4), generator=gen, dtype=torch.float32)
    v = torch.randn((8, 4), generator=gen, dtype=torch.float32)
    dout = torch.randn((8, 4), generator=gen, dtype=torch.float32)

    out, saved = evaluator.evaluate(
        loaded(fwd), split_2gpu(q), split_2gpu(k), split_2gpu(v)
    )
    dq, dk, dv = evaluator.evaluate(loaded(bwd), split_2gpu(dout), saved)

    rq, rk, rv = (t.clone().requires_grad_(True) for t in (q, k, v))
    ref_out = attention_forward_ref(rq, rk, rv)[0] + rq * rq
    ref_dq, ref_dk, ref_dv = torch.autograd.grad(ref_out, (rq, rk, rv), dout)
    torch.testing.assert_close(global_tensor(out), ref_out.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(global_tensor(dq), ref_dq, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(global_tensor(dk), ref_dk, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(global_tensor(dv), ref_dv, rtol=1e-5, atol=1e-5)


def test_multilevel_composite_boundary_provenance_and_roofline() -> None:
    cp_target = cuda.Target("nvidia.b200_sxm", device_count=2)
    cp_mesh = Mesh(GPU_TOPO, (2,), names=("cp",))
    split_x = TensorType(
        (8, 4),
        DType.f32,
        ShardLayout.from_logical(
            (8, 4), cp_mesh, (Split(0),), storage="gmem", owners=cp_target.storage_owners
        ),
        "gmem",
    )
    bcast_x = TensorType(
        (8, 4),
        DType.f32,
        ShardLayout.from_logical(
            (8, 4), cp_mesh, (Broadcast(),), storage="gmem", owners=cp_target.storage_owners
        ),
        "gmem",
    )

    @module(entry="run", target=cp_target, topologies=GPU_TOPO)
    class LeafKernelBwd:
        mesh = cp_mesh

        @func
        def run(dy: split_x, x: split_x) -> split_x:
            pass

        @run.reference
        def run(dy: split_x, x: split_x):
            with mesh:
                return tf.reshard(2.0 * dy * x, layout=split_x.layout, storage="gmem")

    @module(entry="forward", target=cp_target, topologies=GPU_TOPO)
    class LeafKernel:
        mesh = cp_mesh
        bwd = LeafKernelBwd

        @func
        def forward(x: split_x) -> split_x:
            pass

        @forward.reference
        def forward(x: split_x):
            with mesh:
                return tf.reshard(x * x, layout=split_x.layout, storage="gmem")

        @func
        def save(x: split_x):
            return x

        @func
        def vjp(dy: split_x, x: split_x):
            return bwd(dy, x)

    @module(entry="forward", target=cp_target, topologies=GPU_TOPO)
    class SubtreeStage:
        mesh = cp_mesh
        leaf = LeafKernel

        @func
        def forward(x: split_x):
            with mesh:
                y = leaf(x)
                return tf.reshard(y, layout=bcast_x.layout, storage="gmem")

    @module(entry="forward", target=cp_target, topologies=GPU_TOPO)
    class BranchStage:
        mesh = cp_mesh
        sub = SubtreeStage

        @func
        def forward(x: split_x):
            with mesh:
                gathered = sub(x)
                return tf.reshard(gathered, layout=split_x.layout, storage="gmem")

    @module(entry="forward", target=cp_target, topologies=GPU_TOPO)
    class RootLayer:
        mesh = cp_mesh
        branch = BranchStage

        @func
        def forward(x: split_x):
            with mesh:
                return branch(x)

    fwd, bwd = differentiate(RootLayer, wrt=("x",))
    cf, ff = analysis.check_program(fwd, fwd.entry_function())
    rf = analysis.analyze(cf, ff, analysis=("compute-cost", "memory", "roofline"))
    cb, fb = analysis.check_program(bwd, bwd.entry_function())
    rb = analysis.analyze(cb, fb, analysis=("compute-cost", "memory", "roofline"))
    assert expr.get_metadata(rf.function, analysis.RooflineMetadata).ideal_ns > 0
    assert expr.get_metadata(rb.function, analysis.RooflineMetadata).ideal_ns > 0


def test_tier1_flops_formula_and_tier2_reference_autodiff_with_recompute() -> None:
    M = DimVar("M", 4, 64)

    @module(entry="gemm", target=CUDA_TARGET, topologies=CTA_TOPO)
    class RatedExternGemm:
        @func(flops={"bf16": 2 * M * 16 * 32})
        def gemm(
            a: Tensor[(M, 32), "bf16", "gmem"],
            b: Tensor[(32, 16), "bf16", "gmem"],
        ) -> Tensor[(M, 16), "bf16", "gmem"]:
            pass

    gemm_script = inspection.as_script(RatedExternGemm)
    assert "flops=" in gemm_script
    assert inspection.as_script(reload(gemm_script, RatedExternGemm.name)) == gemm_script

    checked_gemm, gemm_fn = analysis.check_program(
        RatedExternGemm, RatedExternGemm.entry_function(), dims={"M": 8}
    )
    gemm_res = analysis.analyze(checked_gemm, gemm_fn, analysis=("compute-cost", "memory", "roofline"))
    gemm_cost = expr.get_metadata(gemm_res.function, analysis.ComputeCostMetadata)
    assert gemm_cost.precision is analysis.Precision.EXACT
    assert gemm_cost.flops.of("bf16").total == 2 * 8 * 16 * 32

    @module(entry="forward", target=CUDA_TARGET, topologies=CTA_TOPO)
    class FusedSwiGLU:
        @func
        def forward(
            gate: Tensor[(8, 4), "f32", "gmem"],
            up: Tensor[(8, 4), "f32", "gmem"],
        ) -> Tensor[(8, 4), "f32", "gmem"]:
            pass

        @forward.reference
        def forward(
            gate: Tensor[(8, 4), "f32", "gmem"],
            up: Tensor[(8, 4), "f32", "gmem"],
        ):
            with Mesh(("cta",), (1,), ("b",)):
                sig = 1.0 / (1.0 + tf.exp(-gate))
                return tf.reshard(gate * sig * up, (8, 4), "gmem")

    swiglu_script = inspection.as_script(FusedSwiGLU)
    assert "@forward.reference" in swiglu_script
    assert inspection.as_script(reload(swiglu_script, FusedSwiGLU.name)) == swiglu_script

    keep_fwd, keep_bwd = differentiate(FusedSwiGLU, wrt=("gate", "up"))
    recomp_fwd, recomp_bwd = differentiate(
        FusedSwiGLU, wrt=("gate", "up"), recompute=("FusedSwiGLU",)
    )

    assert keep_fwd.children == {}
    assert keep_bwd.children == {}
    assert recomp_fwd.children == {}
    assert recomp_bwd.children == {}
    keep_saved_bytes = sum(utils.tensor_bytes(r.type) for r in diff_pass.saved_values(keep_fwd))
    recomp_saved_bytes = sum(utils.tensor_bytes(r.type) for r in diff_pass.saved_values(recomp_fwd))
    assert recomp_saved_bytes < keep_saved_bytes
    assert all(r.parameter for r in diff_pass.saved_values(recomp_fwd))

    pair_script = inspection.as_script((recomp_fwd, recomp_bwd))
    assert inspection.as_script(reload(pair_script, recomp_fwd.name)) == inspection.as_script(recomp_fwd)
    assert inspection.as_script(reload(pair_script, recomp_bwd.name)) == inspection.as_script(recomp_bwd)

    gen = torch.Generator().manual_seed(99)
    gate = torch.randn((8, 4), generator=gen, dtype=torch.float32)
    up = torch.randn((8, 4), generator=gen, dtype=torch.float32)
    dy = torch.randn((8, 4), generator=gen, dtype=torch.float32)
    rg, ru = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    ref_out = rg * torch.sigmoid(rg) * ru
    ref_dgate, ref_dup = torch.autograd.grad(ref_out, (rg, ru), dy)

    for fwd_mod, bwd_mod in ((keep_fwd, keep_bwd), (recomp_fwd, recomp_bwd)):
        out, saved = evaluator.evaluate(loaded(fwd_mod), gate, up)
        dgate, dup = evaluator.evaluate(loaded(bwd_mod), dy, saved)
        torch.testing.assert_close(out, ref_out.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dgate, ref_dgate, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dup, ref_dup, rtol=1e-5, atol=1e-5)

    ck_bwd, ck_fn = analysis.check_program(keep_bwd, keep_bwd.entry_function())
    cr_bwd, cr_fn = analysis.check_program(recomp_bwd, recomp_bwd.entry_function())
    rk = analysis.analyze(ck_bwd, ck_fn, analysis=("compute-cost", "memory", "roofline"))
    rr = analysis.analyze(cr_bwd, cr_fn, analysis=("compute-cost", "memory", "roofline"))
    keep_mem = expr.get_metadata(rk.function, analysis.RegionMemoryMetadata)
    recomp_mem = expr.get_metadata(rr.function, analysis.RegionMemoryMetadata)
    assert recomp_mem.traffic.storage.of("gmem").total.read < keep_mem.traffic.storage.of("gmem").total.read
    assert (
        expr.get_metadata(rr.function, analysis.ComputeCostMetadata).precision
        is analysis.Precision.EXACT
    )

