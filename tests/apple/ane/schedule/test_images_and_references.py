"""Independent numeric references and direct API checks not expressible by a program."""

from __future__ import annotations

import os
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import tilefoundry
from tests.apple.ane import _device
from tests.common import _lower_for_build, _reload
from tilefoundry import analysis, cli, utils
from tilefoundry.interfaces import evaluator
from tilefoundry.ir import core, expr
from tilefoundry.ir.hir import schedule as hir_schedule
from tilefoundry_apple.ane.codegen import hwx, plan
from tilefoundry_apple.ane.codegen import module as ane_codegen
from tilefoundry_apple.ane.codegen import tir as ane_tir
from tilefoundry_apple.ane.ir import tir

INPUTS = Path(__file__).with_name("Inputs")


def small(shape, seed, low=-1, high=1):
    """An f16 tensor of *shape* whose entries are integers in [low, high]."""
    generator = utils.torch.Generator().manual_seed(seed)
    return utils.torch.randint(low, high + 1, shape, generator=generator).to(utils.torch.float16)


def inside_average(x, *window, **options):
    """An average pool of *x*: each window sum times the fp16 reciprocal of its cells in the map."""
    sums = utils.F.avg_pool2d(x.float(), *window, **options, divisor_override=1)
    inside = utils.F.avg_pool2d(
        utils.torch.ones(1, 1, *x.shape[2:]), *window, **options, divisor_override=1
    )
    return tir.evaluation.f16(sums * tir.evaluation.f16(1 / inside)).to(utils.torch.float16)


def centred(channels, tokens, deviations, means):
    """A [1, channels, 1, tokens] map whose token t is an integer mean plus opposite deviations.

    Token t takes ``means[t % len(means)]`` and the (count, value) pairs of
    ``deviations[t % len(deviations)]``: count channels at +value and count at -value, the
    rest at zero, rolled by t.
    """
    columns = []
    for token in range(tokens):
        deviation = []
        for count, value in deviations[token % len(deviations)]:
            deviation += [value] * count + [-value] * count
        column = utils.torch.tensor(deviation + [0] * (channels - len(deviation))).roll(token)
        columns.append(column + means[token % len(means)])
    return utils.torch.stack(columns, 1).reshape(1, channels, 1, tokens).to(utils.torch.float16)


def grid(shape, modulus, offset):
    """An f16 tensor of *shape* whose entries cycle through *modulus* integers from *offset*."""
    count = utils.torch.tensor(shape).prod().item()
    return (utils.torch.arange(count) % modulus + offset).reshape(shape).to(utils.torch.float16)


def palettized(generator, shape):
    """Weights N(0, 1/fan-in) rounded to the nearest of 16 values at the normal's quantiles."""
    sigma = shape[1] ** -0.5
    levels = utils.torch.distributions.Normal(0.0, sigma).icdf((utils.torch.arange(16) + 0.5) / 16)
    values = utils.torch.randn(shape, generator=generator) * sigma
    return levels[(values[..., None] - levels).abs().argmin(-1)]


def _binary_inputs(selector):
    return (small((1, 32, 16, 16), 0, -3, 3), small((1, 32, 16, 16), 1, -3, 3))


_SUBNORMAL_BITS = (
    (0x3884, 0x0626, 0x0021, 0x039A),
    (0x3C2C, 0x01F4, 0x072F, 0x089D),
    (0xBBE2, 0x8137, 0x8CE2, 0x8C95),
    (0x341A, 0x892F, 0x077F, 0x04D6),
    (0x39CE, 0x8490, 0x85B3, 0x8882),
    (0xA07C, 0x1D3E, 0x184F, 0x1837),
)


def _binary_subnormal_inputs(selector):
    tensors = utils.torch.zeros((3, 1, 32, 1, 64), dtype=utils.torch.uint16)
    tensors[:, 0, 0, 0, : len(_SUBNORMAL_BITS)] = utils.torch.tensor(
        _SUBNORMAL_BITS, dtype=utils.torch.uint16
    ).T[:3]
    return tuple(tensors.view(utils.torch.float16))


def _check_binary_subnormal(module, result, inputs):
    expected = utils.torch.zeros((1, 32, 1, 64), dtype=utils.torch.uint16)
    expected[0, 0, 0, : len(_SUBNORMAL_BITS)] = utils.torch.tensor(
        [sample[-1] for sample in _SUBNORMAL_BITS], dtype=utils.torch.uint16
    )
    assert utils.torch.equal(result.view(utils.torch.uint16), expected)


def _chain_inputs(selector):
    return (small((1, 16, 8, 16), 0), small((16, 16, 1, 1), 1), small((16, 16, 1, 1), 2))


def _check_chain(module, result, inputs):
    a, b, w = (value.float() for value in inputs)
    assert utils.torch.equal(result, (a @ b.flatten(1).T @ w.flatten(1).T).to(utils.torch.float16))


def _conv_palette_cost_inputs(selector):
    torch = utils.torch
    x = torch.arange(256, dtype=torch.float16).reshape(1, 16, 1, 16) / 256
    weights = torch.eye(16, dtype=torch.float16).reshape(16, 16, 1, 1)
    return (x, weights, weights, weights)


def _check_conv_palette_cost(module, result, inputs):
    assert utils.torch.equal(result, inputs[0])
    result = analysis.analyze(
        *analysis.check_program(module, module.entry_function(), topology="engine"),
        analysis=("memory", "compute-cost", "performance"),
        topology="engine",
    )
    region = expr.get_metadata(result.function, analysis.RegionMemoryMetadata)
    assert {
        life.value.expr.name: life.bytes
        for life in region.lifetimes
        if life.persistent and isinstance(life.value.expr, expr.Var) and life.value.expr.is_const
    } == {"w4": 128, "w6": 192, "w8": 256}
    seen = {}
    for node in core.collect_exprs(result.function.body):
        if not isinstance(node, expr.Call) or not isinstance(node.target, hir_schedule.ScheduleOp):
            continue
        op = node.target.op
        work = expr.get_metadata(node, analysis.ComputeCostMetadata)
        moved = expr.get_metadata(node, analysis.MemoryMetadata)
        if isinstance(op, tir.Conv):
            seen[node.args[1].type.dtype.bit_width] = moved.operands[1].read
            assert work.flops.of("f16").total == 8192
        if isinstance(op, (tir.Load, tir.Conv)):
            assert work.other_ops.of("ane_td").total == 1
            timeline = expr.get_metadata(node, analysis.PerformanceMetadata).timeline
            assert timeline.end_ns - timeline.start_ns == (
                3301 if isinstance(op, tir.Load) else 3302
            )
        if isinstance(op, tir.Store):
            assert work.other_ops.of("ane_td") is None
            assert moved.traffic.of("gmem").total.write == 512
    assert seen == {4: 128, 6: 192, 8: 256}


def _conv_relu_inputs(selector):
    return (small((1, 32, 16, 16), 0), small((32, 32, 3, 3), 1), small((32,), 2, -3, 3))


def _check_conv_relu(module, result, inputs):
    x, w, b = (value.float() for value in inputs)
    assert utils.torch.equal(
        result, utils.F.conv2d(x, w, b, padding=1).relu().to(utils.torch.float16)
    )


def _conv_split_inputs(selector):
    return (small((1, 64, 16, 16), 30), small((1024, 64, 3, 3), 31), small((1024,), 32, -3, 3))


def _check_conv_split(module, result, inputs):
    x, w, b = (value.float() for value in inputs)
    expected = utils.F.conv2d(x, w, b, padding=1)
    assert utils.torch.equal(result, expected.to(utils.torch.float16))


def _conv_streamed_coefficients(selector):
    rng = np.random.default_rng(0)
    palette = (np.sort(rng.standard_normal(64)) / np.sqrt(1280)).astype("<f2")
    weights = palette[rng.integers(0, 64, (5120, 1280, 1, 1))]
    bias = (rng.standard_normal(5120) * 0.02).astype("<f2")
    return {"w": weights.tobytes(), "b": bias.tobytes()}


def _conv_tables_inputs(selector):
    x = utils.torch.linspace(-12, 12, 8192).reshape(1, 32, 16, 16).to(utils.torch.float16)
    identity = utils.torch.eye(32).reshape(32, 32, 1, 1).to(utils.torch.float16)
    return (
        x,
        identity,
        identity,
        identity,
        identity,
        small((640, 32, 1, 1), 40) / 8,
        small((640,), 41, -3, 3) / 4,
    )


def _check_conv_tables(module, result, inputs):
    x, *_, wide, b = (value.float() for value in inputs)
    h = tir.evaluation.f16(utils.F.conv2d(x, wide, b))
    expected = (utils.F.gelu(x), x.tanh(), utils.F.silu(x), x.sigmoid(), utils.F.gelu(h))
    bounds = (2 ** (-7), 2 ** (-9), 2 ** (-6), 2 ** (-8), 2 ** (-7))
    results = result.float().split((32, 32, 32, 32, 640), dim=1)
    for result, value, bound in zip(results, expected, bounds, strict=True):
        assert (result - value).abs().max() <= bound


def _conv_variants_inputs(selector):
    return (
        small((1, 32, 16, 16), 10),
        small((32, 32, 1, 1), 11),
        small((32,), 12, -3, 3),
        small((32, 32, 1, 1), 13),
        small((32, 32, 1, 1), 14),
        small((32, 32, 3, 3), 15),
        small((32, 1, 3, 3), 16),
    )


def _check_conv_variants(module, result, inputs):
    x, rectified, b, silu, sigmoid, padded, depthwise = inputs
    relu, smooth, squashed, same, grouped = result.split(32, dim=1)
    assert utils.torch.equal(relu, utils.F.conv2d(x, rectified, b).relu())
    assert (smooth.float() - utils.F.silu(utils.F.conv2d(x, silu).float())).abs().max() <= 2 ** (-6)
    assert (squashed.float() - utils.F.conv2d(x, sigmoid).float().sigmoid()).abs().max() <= 2 ** (
        -11
    )
    assert utils.torch.equal(same, utils.F.conv2d(x, padded, padding=1))
    assert utils.torch.equal(grouped, utils.F.conv2d(x, depthwise, padding=1, groups=32))


def _conv_wide_inputs(selector):
    return (
        small((1, 32, 16, 16), 20),
        small((640, 32, 1, 1), 21),
        small((640,), 22, -3, 3),
        small((32, 640, 1, 1), 23),
        small((128, 32, 3, 3), 24),
    )


def _check_conv_wide(module, result, inputs):
    x, wide, b, down, padded = (value.float() for value in inputs)
    y = utils.F.conv2d(x, wide, b)
    expected = utils.torch.cat(
        (y, utils.F.conv2d(y, down), utils.F.conv2d(x, padded, padding=1)), dim=1
    )
    assert utils.torch.equal(result, expected.to(utils.torch.float16))


def _ffn_inputs(selector):
    return (
        small((1, 32, 16, 16), 10),
        small((32, 32, 1, 1), 11),
        small((32, 32, 1, 1), 12),
        small((32, 32, 1, 1), 13),
    )


def _check_ffn(module, result, inputs):
    x, gate, up, down = (value.float() for value in inputs)
    hidden = utils.F.silu(utils.F.conv2d(x, gate)) * utils.F.conv2d(x, up)
    assert (result.float() - utils.F.conv2d(hidden, down)).abs().max() <= 0.5


def _ffn_tile_inputs(selector):
    generator = utils.torch.Generator().manual_seed(52)
    x = utils.torch.randn((1, 1280, 1, 128), generator=generator)
    w1 = utils.torch.randn((5120, 1280, 1, 1), generator=generator) * 1280 ** (-0.5)
    b1 = utils.torch.randn((5120,), generator=generator) / 64
    w2 = utils.torch.randn((1280, 5120, 1, 1), generator=generator) * 5120 ** (-0.5)
    b2 = utils.torch.randn((1280,), generator=generator) / 64
    return tuple((value.to(utils.torch.float16) for value in (x, w1, b1, w2, b2)))


def _check_ffn_tile(module, result, inputs):
    x, w1, b1, w2, b2 = (value.double() for value in inputs)
    expected = x + utils.F.conv2d(utils.F.gelu(utils.F.conv2d(x, w1, b1)), w2, b2)
    assert ((result.double() - expected).abs() <= 2 ** (-6) * expected.abs().clamp(min=1)).all()


def _ffn_tile_palette_inputs(selector):
    generator = utils.torch.Generator().manual_seed(53)
    x = utils.torch.randn((1, 1280, 1, 128), generator=generator)
    w1 = palettized(generator, (5120, 1280, 1, 1))
    b1 = utils.torch.randn((5120,), generator=generator) / 64
    w2 = palettized(generator, (1280, 5120, 1, 1))
    b2 = utils.torch.randn((1280,), generator=generator) / 64
    return tuple((value.to(utils.torch.float16) for value in (x, w1, b1, w2, b2)))


def _check_ffn_tile_palette(module, result, inputs):
    x, w1, b1, w2, b2 = (value.double() for value in inputs)
    expected = x + utils.F.conv2d(utils.F.gelu(utils.F.conv2d(x, w1, b1)), w2, b2)
    assert ((result.double() - expected).abs() <= 2 ** (-6) * expected.abs().clamp(min=1)).all()


def _layer_norm_inputs(selector):
    generator = utils.torch.Generator().manual_seed(50)
    spread = 2.0 ** (utils.torch.rand((1, 1, 1, 64), generator=generator) * 4 - 2)
    centre = utils.torch.rand((1, 1, 1, 64), generator=generator) * 4 - 2
    x = utils.torch.randn((1, 32, 1, 64), generator=generator) * spread + centre
    return (x.to(utils.torch.float16),)


def _check_layer_norm(module, result, inputs):
    (x,) = inputs
    expected = utils.F.layer_norm(x.float().transpose(1, 3), (x.shape[1],), eps=1e-05).transpose(
        1, 3
    )
    assert ((result.float() - expected).abs() <= 2 ** (-7) * expected.abs().clamp(min=1)).all()


def _layer_norm_wide_inputs(selector):
    pairs = (15, 20, 25, 40, 60, 70, 80, 105, 130, 160, 225, 320, 445, 510)
    return (centred(1280, 64, tuple((((count, 1),) for count in pairs)), (-1, 0, 1)),)


def _check_layer_norm_wide(module, result, inputs):
    (x,) = inputs
    expected = utils.F.layer_norm(x.float().transpose(1, 3), (x.shape[1],), eps=1e-05).transpose(
        1, 3
    )
    assert ((result.float() - expected).abs() <= 2 ** (-7) * expected.abs().clamp(min=1)).all()


def _matmul_inputs(selector):
    return (small((256, 16), 0), small((32, 16, 1, 1), 1))


def _check_matmul(module, result, inputs):
    a, w = (value.float() for value in inputs)
    assert utils.torch.equal(result, (a @ w.flatten(1).T).to(utils.torch.float16))


def _matmul_tiled_inputs(selector):
    return (small((1, 64, 8, 16), 0), small((16, 16, 1, 1), 1))


def _check_matmul_tiled(module, result, inputs):
    a, w = (value.float() for value in inputs)
    assert utils.torch.equal(result, (a @ w.flatten(1).T).to(utils.torch.float16))


def _mixed_chain_inputs(selector):
    return (small((1, 16, 16, 16), 10), small((32, 16, 1, 1), 11), small((16, 32, 3, 3), 12))


def _check_mixed_chain(module, result, inputs):
    x, v, w = (value.float() for value in inputs)
    h = utils.F.conv2d((x + 1) * 2, v)
    expected = utils.torch.cat((utils.F.conv2d(h + h.abs(), w), utils.F.conv2d(h, w)), dim=1)
    assert utils.torch.equal(result, expected.to(utils.torch.float16))


def _pool_inputs(selector):
    return (small((1, 32, 16, 16), 0, -3, 3),)


def _check_pool(module, result, inputs):
    (x,) = inputs
    sums = utils.F.avg_pool2d(x.float(), 3, 2, 1, divisor_override=1)
    reciprocal = tir.evaluation.f16(utils.torch.tensor(1 / 9))
    assert utils.torch.equal(result, tir.evaluation.f16(sums * reciprocal).to(utils.torch.float16))


def _pool_variants_inputs(selector):
    return (small((1, 32, 16, 16), 0, -7, -1),)


def _check_pool_variants(module, result, inputs):
    (x,) = inputs
    m = utils.F.max_pool2d(x, 2, 2)
    expected = utils.torch.cat(
        (
            (m + 1) * 2,
            inside_average(m, 3, 1, 1),
            utils.F.max_pool2d(x, 3, 2, 1),
            utils.F.max_pool2d(x, 3, 2, ceil_mode=True),
            inside_average(x, 3, 2, ceil_mode=True),
        ),
        dim=1,
    )
    assert utils.torch.equal(result, expected)


def _reduce_rows_inputs(selector):
    generator = utils.torch.Generator().manual_seed(51)
    spread = 2.0 ** (utils.torch.arange(32).reshape(1, 32, 1, 1) / 4 - 2)
    return (
        (utils.torch.randn((1, 32, 4, 64), generator=generator) * spread).to(utils.torch.float16),
    )


def _check_reduce_rows(module, result, inputs):
    x = inputs[0].double()
    result = result.double()
    total = x.sum((2, 3), keepdim=True)
    norm = (x * x).mean((2, 3), keepdim=True).rsqrt()
    assert ((result[:, :32] - total).abs() <= 2 ** (-10) * x.abs().sum((2, 3), keepdim=True)).all()
    assert ((result[:, 32:] - norm).abs() <= 2 ** (-8) * norm).all()


def _reduce_variants_inputs(selector):
    return (small((1, 32, 16, 16), 0, -2, 2),)


def _check_reduce_variants(module, result, inputs):
    (x,) = inputs
    total = x.float().sum((2, 3), keepdim=True)
    mean = tir.evaluation.f16(total * tir.evaluation.f16(utils.torch.tensor(1 / 256)))
    squares = (x.float() ** 2).sum((2, 3), keepdim=True)
    expected = utils.torch.cat((total, (mean + 1) * 2, squares), dim=1)
    assert utils.torch.equal(result, expected.to(utils.torch.float16))


def _transpose_hwc_inputs(selector):
    return ((utils.torch.arange(4096) - 2048).reshape(1, 32, 8, 16).to(utils.torch.float16),)


def _unary_inputs(selector):
    return (small((1, 32, 16, 16), 0, -3, 3),)


def _unary_tiled_inputs(selector):
    return (small((1, 64, 128, 128), 5, -7, 7),)


def _sparse_stride2_fp16_stride_coefficients(selector):
    rng = np.random.default_rng(33)
    pattern = rng.integers(0, 64, (640, 64, 1, 3), dtype=np.uint8)
    palette = (np.arange(-32, 32) / 256).astype("<f2")
    biases = (rng.integers(-16, 16, 640) / 256).astype("<f2")
    weights = {"w": palette[pattern[:32, :32]].tobytes()}
    if selector in ("PaletteBias", "PaletteGelu"):
        weights["b"] = biases[:32].tobytes()
    return weights


def _ffn_palette_windows_palette6_coefficients(selector):
    bits = int(selector[-1])
    generator = utils.torch.Generator().manual_seed(60 + bits)
    capacity = 1 << bits
    shapes = {"w1": (5120, 1280, 1, 1), "b1": (5120,), "w2": (1280, 5120, 1, 1), "b2": (1280,)}
    return {
        name: (
            utils.torch.randint(-capacity // 2, capacity // 2, shape, generator=generator).to(
                utils.torch.float16
            )
            / 4096
        )
        .numpy()
        .tobytes()
        for name, shape in shapes.items()
    }


def _values_average_pool_inside_inputs(selector):
    return (grid((1, 2, 5, 6), 11, -5),)


def _values_average_pool_inside_expected(inputs):
    (x,) = inputs
    return inside_average(x, 3, 2, 1)


def _check_values_average_pool_inside(module, result, inputs):
    if _values_average_pool_inside_expected(inputs) is not None:
        assert utils.torch.equal(
            result, _values_average_pool_inside_expected(inputs).to(utils.torch.float16)
        )


def _values_matrix_bias_inputs(selector):
    return (grid((8, 16), 9, -4), grid((16, 5), 7, -3), grid((5,), 4, -1))


def _values_matrix_bias_expected(inputs):
    a, w, b = (value.float() for value in inputs)
    return a @ w + b


def _check_values_matrix_bias(module, result, inputs):
    if _values_matrix_bias_expected(inputs) is not None:
        assert utils.torch.equal(
            result, _values_matrix_bias_expected(inputs).to(utils.torch.float16)
        )


def _values_max_pool_ceil_inputs(selector):
    return (grid((1, 2, 5, 6), 11, -5),)


def _values_max_pool_ceil_expected(inputs):
    (x,) = inputs
    return utils.F.max_pool2d(x.float(), 3, 2, ceil_mode=True)


def _check_values_max_pool_ceil(module, result, inputs):
    if _values_max_pool_ceil_expected(inputs) is not None:
        assert utils.torch.equal(
            result, _values_max_pool_ceil_expected(inputs).to(utils.torch.float16)
        )


def _values_reduce_dropped_inputs(selector):
    return (grid((1, 2, 3, 4), 5, 1),)


def _values_reduce_dropped_expected(inputs):
    (x,) = inputs
    return x.sum((2, 3))


def _check_values_reduce_dropped(module, result, inputs):
    if _values_reduce_dropped_expected(inputs) is not None:
        assert utils.torch.equal(
            result, _values_reduce_dropped_expected(inputs).to(utils.torch.float16)
        )


def _values_reduce_norm_inputs(selector):
    return (grid((1, 2, 3, 4), 5, 1),)


def _check_values_reduce_norm(module, result, inputs):
    (x,) = inputs
    exact = (x.double() ** 2).sum((1, 3), keepdim=True).rsqrt()
    assert ((result.double() - exact).abs() <= 1.5 * 2.0 ** (exact.log2().floor() - 10)).all()


def _values_unary_order_inputs(selector):
    return (
        utils.torch.tensor([-4, -3, -2, -1, 0, 1, 2, 2 ** (-11)])
        .reshape(1, 1, 1, 8)
        .to(utils.torch.float16),
    )


def _values_unary_order_expected(inputs):
    return utils.torch.tensor([9, 4, 1, 0, 1, 4, 9, 1 + 2 ** (-9)]).reshape(1, 1, 1, 8)


def _check_values_unary_order(module, result, inputs):
    if _values_unary_order_expected(inputs) is not None:
        assert utils.torch.equal(
            result, _values_unary_order_expected(inputs).to(utils.torch.float16)
        )


def _sparse_stride2_split_palette_gelu_coefficients(selector):
    output, channel, tap = np.indices((64, 32, 3))
    values = (channel + tap) % 31 + 1
    values = np.where(output < 32, values, -values)
    values = np.where((output + channel) % 5 < output % 5, 0, values)
    weights = (values / 256).astype("<f2").reshape(64, 32, 1, 3)
    bias = (np.arange(-32, 32) / 256).astype("<f2")
    return {"w": weights.tobytes(), "b": bias.tobytes()}


def _load(source, selector):
    path = INPUTS / source
    return cli.load_authored_ir(f"{path}:{selector}" if selector else str(path))


@pytest.mark.parametrize(
    ("source", "selector", "make_inputs", "check_value"),
    [
        pytest.param(
            "binary_subnormal.py",
            None,
            _binary_subnormal_inputs,
            _check_binary_subnormal,
            id="scheduled/binary_subnormal",
        ),
        pytest.param("chain.py", None, _chain_inputs, _check_chain, id="scheduled/chain"),
        pytest.param(
            "conv_palette_cost.py",
            None,
            _conv_palette_cost_inputs,
            _check_conv_palette_cost,
            id="scheduled/conv_palette_cost",
        ),
        pytest.param(
            "conv_relu.py", None, _conv_relu_inputs, _check_conv_relu, id="scheduled/conv_relu"
        ),
        pytest.param(
            "conv_split.py", None, _conv_split_inputs, _check_conv_split, id="scheduled/conv_split"
        ),
        pytest.param(
            "conv_tables.py",
            None,
            _conv_tables_inputs,
            _check_conv_tables,
            id="scheduled/conv_tables",
        ),
        pytest.param(
            "conv_variants.py",
            None,
            _conv_variants_inputs,
            _check_conv_variants,
            id="scheduled/conv_variants",
        ),
        pytest.param(
            "conv_wide.py", None, _conv_wide_inputs, _check_conv_wide, id="scheduled/conv_wide"
        ),
        pytest.param("ffn.py", None, _ffn_inputs, _check_ffn, id="scheduled/ffn"),
        pytest.param(
            "ffn_tile.py", None, _ffn_tile_inputs, _check_ffn_tile, id="scheduled/ffn_tile"
        ),
        pytest.param(
            "ffn_tile_palette.py",
            None,
            _ffn_tile_palette_inputs,
            _check_ffn_tile_palette,
            id="scheduled/ffn_tile_palette",
        ),
        pytest.param(
            "layer_norm.py", None, _layer_norm_inputs, _check_layer_norm, id="scheduled/layer_norm"
        ),
        pytest.param(
            "layer_norm_wide.py",
            None,
            _layer_norm_wide_inputs,
            _check_layer_norm_wide,
            id="scheduled/layer_norm_wide",
        ),
        pytest.param("matmul.py", None, _matmul_inputs, _check_matmul, id="scheduled/matmul"),
        pytest.param(
            "matmul_tiled.py",
            None,
            _matmul_tiled_inputs,
            _check_matmul_tiled,
            id="scheduled/matmul_tiled",
        ),
        pytest.param(
            "mixed_chain.py",
            None,
            _mixed_chain_inputs,
            _check_mixed_chain,
            id="scheduled/mixed_chain",
        ),
        pytest.param("pool.py", None, _pool_inputs, _check_pool, id="scheduled/pool"),
        pytest.param(
            "pool_variants.py",
            None,
            _pool_variants_inputs,
            _check_pool_variants,
            id="scheduled/pool_variants",
        ),
        pytest.param(
            "reduce_rows.py",
            None,
            _reduce_rows_inputs,
            _check_reduce_rows,
            id="scheduled/reduce_rows",
        ),
        pytest.param(
            "reduce_variants.py",
            None,
            _reduce_variants_inputs,
            _check_reduce_variants,
            id="scheduled/reduce_variants",
        ),
        pytest.param(
            "values.py",
            "AveragePoolInside",
            _values_average_pool_inside_inputs,
            _check_values_average_pool_inside,
            id="ops/values.AveragePoolInside",
        ),
        pytest.param(
            "values.py",
            "MatrixBias",
            _values_matrix_bias_inputs,
            _check_values_matrix_bias,
            id="ops/values.MatrixBias",
        ),
        pytest.param(
            "values.py",
            "MaxPoolCeil",
            _values_max_pool_ceil_inputs,
            _check_values_max_pool_ceil,
            id="ops/values.MaxPoolCeil",
        ),
        pytest.param(
            "values.py",
            "ReduceDropped",
            _values_reduce_dropped_inputs,
            _check_values_reduce_dropped,
            id="ops/values.ReduceDropped",
        ),
        pytest.param(
            "values.py",
            "ReduceNorm",
            _values_reduce_norm_inputs,
            _check_values_reduce_norm,
            id="ops/values.ReduceNorm",
        ),
        pytest.param(
            "values.py",
            "UnaryOrder",
            _values_unary_order_inputs,
            _check_values_unary_order,
            id="ops/values.UnaryOrder",
        ),
    ],
)
def test_evaluator_matches_independent_reference(source, selector, make_inputs, check_value):
    module = _load(source, selector)
    inputs = make_inputs(selector)
    result = evaluator.evaluate(module, *(value.clone() for value in inputs))
    check_value(module, result, inputs)


@pytest.mark.parametrize(
    ("source", "selector", "make_constants", "image"),
    [
        pytest.param(
            "conv_streamed.py",
            None,
            _conv_streamed_coefficients,
            "bf9fa4104fd9a850b85937c2adfdcb7ab6d40e2c17d59465ec9ca04101b31521",
            id="scheduled/conv_streamed",
        ),
        pytest.param(
            "sparse_stride2.py",
            "Fp16Stride",
            _sparse_stride2_fp16_stride_coefficients,
            "8a7eac599a757472ad9dc7676ece7ef18c080974107e29ce7c2ea9d58006d16a",
            id="scheduled/sparse_stride2.Fp16Stride",
        ),
        pytest.param(
            "sparse_stride2.py",
            "Fp16Padded",
            _sparse_stride2_fp16_stride_coefficients,
            "793fd191abadec31c526df095c4bb6e6d82243fc5fb7808ff2b4b4e15332d86a",
            id="scheduled/sparse_stride2.Fp16Padded",
        ),
        pytest.param(
            "sparse_stride2.py",
            "PalettePadded",
            _sparse_stride2_fp16_stride_coefficients,
            "d5da17109a006c2ec38adcc517ca03d0320abb4d0e4806e1a80ceee58012d610",
            id="scheduled/sparse_stride2.PalettePadded",
        ),
        pytest.param(
            "sparse_stride2.py",
            "PaletteBias",
            _sparse_stride2_fp16_stride_coefficients,
            "2a32b9c40bf1622201a3c55675be362aa34632631857a4ab256dbb1e63ba389a",
            id="scheduled/sparse_stride2.PaletteBias",
        ),
        pytest.param(
            "sparse_stride2.py",
            "PaletteGelu",
            _sparse_stride2_fp16_stride_coefficients,
            "f75dd42b7417f4bcf7961a79141dccefbc72e9f7544d02dfedb85938bf3f3459",
            id="scheduled/sparse_stride2.PaletteGelu",
        ),
        pytest.param(
            "ffn_palette_windows.py",
            "Palette6",
            _ffn_palette_windows_palette6_coefficients,
            "560e15afbd0bc539f15eb77fc7c1beb82accdcee0adb8ca80f65ecb8b875dc60",
            id="scheduled/ffn_palette_windows.Palette6",
        ),
        pytest.param(
            "ffn_palette_windows.py",
            "Palette8",
            _ffn_palette_windows_palette6_coefficients,
            "135e3f0d4131aa1dcc9299606056ed0a38500a375bb7dcb8793c4ff98eefb786",
            id="scheduled/ffn_palette_windows.Palette8",
        ),
    ],
)
def test_image_with_supplied_weights(source, selector, make_constants, image):
    lowered = _lower_for_build(_load(source, selector))
    assembled = ane_codegen.function_image(lowered.entry_function(), make_constants(selector))
    assert sha256(assembled.to_bytes()).hexdigest() == image


@pytest.mark.parametrize(
    ("source", "selector", "make_inputs", "make_constants", "image", "runs"),
    [
        pytest.param(
            "binary.py",
            None,
            _binary_inputs,
            None,
            "4b486a0ea19b8ff0e813d4e2b8cd23c57752fdf88e9f52261c816337f0e0da65",
            True,
            id="scheduled/binary",
        ),
        pytest.param(
            "binary_subnormal.py",
            None,
            _binary_subnormal_inputs,
            None,
            "abf8416b20468ea35d2a6360b3e3601765d6f1f7cf4f3ab7fa97955c04032594",
            False,
            id="scheduled/binary_subnormal",
        ),
        pytest.param(
            "chain.py",
            None,
            _chain_inputs,
            None,
            "c94a5db3ba9eee6755e1e6f93e07833585ccb9a94a7fdabc6bd04b0e07c20d56",
            True,
            id="scheduled/chain",
        ),
        pytest.param(
            "conv_split.py",
            None,
            _conv_split_inputs,
            None,
            "4b892931f17ff12b4415155de68ec9112d2b33b96ff57d3d1096ae0d4e15fe05",
            True,
            id="scheduled/conv_split",
        ),
        pytest.param(
            "conv_tables.py",
            None,
            _conv_tables_inputs,
            None,
            "2bb323bf3ab789b1670f4a1987c5f10403e78a0cadacd8beb00de3717377818b",
            True,
            id="scheduled/conv_tables",
        ),
        pytest.param(
            "conv_variants.py",
            None,
            _conv_variants_inputs,
            None,
            "996e9a2e1ebff5bc5eb06706540e2374ab940c246c6945706caf76ce61b26bfc",
            True,
            id="scheduled/conv_variants",
        ),
        pytest.param(
            "conv_wide.py",
            None,
            _conv_wide_inputs,
            None,
            "5fbda42ece840355b6e394bf11a500a30ca6fe49f14cd6b06fedc571f154cb65",
            True,
            id="scheduled/conv_wide",
        ),
        pytest.param(
            "ffn.py",
            None,
            _ffn_inputs,
            None,
            "1895c9caffd4cc18def062d68bbdd9df2e72aca76010760f4d1c86e1de3f2de6",
            True,
            id="scheduled/ffn",
        ),
        pytest.param(
            "ffn_tile.py",
            None,
            _ffn_tile_inputs,
            None,
            "1403bdf658acb2e8e31ac0169a46f8e3a6b84ff7ae36104cb17e1892d09eb7a4",
            True,
            id="scheduled/ffn_tile",
        ),
        pytest.param(
            "ffn_tile_palette.py",
            None,
            _ffn_tile_palette_inputs,
            None,
            "c6f98c0946c4ad8dc3031092a3aba4142ad5eadd9f7daef48620de44c8735007",
            True,
            id="scheduled/ffn_tile_palette",
        ),
        pytest.param(
            "layer_norm.py",
            None,
            _layer_norm_inputs,
            None,
            "38dcf6f1d5b5f51f0c81b2933830d72c4ae055d7f64e133207c3311175586aef",
            True,
            id="scheduled/layer_norm",
        ),
        pytest.param(
            "layer_norm_wide.py",
            None,
            _layer_norm_wide_inputs,
            None,
            "2af7668d31309ca48b1b799b0d480752c2d4e03cdfff6ad0951741a500e3fef5",
            True,
            id="scheduled/layer_norm_wide",
        ),
        pytest.param(
            "matmul.py",
            None,
            _matmul_inputs,
            None,
            "77cf662a86dae9923940f4f044bea84e93925a127d8355b12301a512685f6247",
            True,
            id="scheduled/matmul",
        ),
        pytest.param(
            "matmul_tiled.py",
            None,
            _matmul_tiled_inputs,
            None,
            "19af0869e923f90989b58e3c05014f2fc5a151d7e68be4a13203ca0274175457",
            True,
            id="scheduled/matmul_tiled",
        ),
        pytest.param(
            "mixed_chain.py",
            None,
            _mixed_chain_inputs,
            None,
            "77727ba9052492f4634b89821dccca4bef81af50ea81f40590b2a6d1381d132f",
            True,
            id="scheduled/mixed_chain",
        ),
        pytest.param(
            "pool.py",
            None,
            _pool_inputs,
            None,
            "4e852695698d625262579ecccd488576f0ffb81cef98f86455d831ec23196ab4",
            False,
            id="scheduled/pool",
        ),
        pytest.param(
            "pool_variants.py",
            None,
            _pool_variants_inputs,
            None,
            "2b11c8b368adb58ed43f6979a06bad36fd5627afd2463a4eab957e37ff656958",
            True,
            id="scheduled/pool_variants",
        ),
        pytest.param(
            "reduce_rows.py",
            None,
            _reduce_rows_inputs,
            None,
            "f593b13da77afbb18386c64846dbeb9fc7047f888be6d50b957b9b9084ad0d91",
            True,
            id="scheduled/reduce_rows",
        ),
        pytest.param(
            "reduce_variants.py",
            None,
            _reduce_variants_inputs,
            None,
            "aa0d082c725d3fd6bf521543864209f3aabf3175fd4d71b9a93e337e230af35d",
            True,
            id="scheduled/reduce_variants",
        ),
        pytest.param(
            "transpose_hwc.py",
            None,
            _transpose_hwc_inputs,
            None,
            "d8b3d4f035302248fb8283d4f795e0b52032f0fb06e4fc1c8ab2fd4e52be55a6",
            True,
            id="scheduled/transpose_hwc",
        ),
        pytest.param(
            "unary.py",
            None,
            _unary_inputs,
            None,
            "15d9dfd2f7545740d24dda4639c7e160a98df224c6de7cd4dc765335241b7369",
            True,
            id="scheduled/unary",
        ),
        pytest.param(
            "unary_tiled.py",
            None,
            _unary_tiled_inputs,
            None,
            "d9b733a63f17f3ff0304f7dfa348b25c2110cd174ec4295e254b36985575ee97",
            True,
            id="scheduled/unary_tiled",
        ),
    ],
)
def test_device_matches_evaluator(source, selector, make_inputs, make_constants, image, runs):
    capture = os.environ.get("TILEFOUNDRY_ANE_D5_DIR")
    if not (capture or runs) or not _device.available():
        pytest.skip("a provisioned Apple Neural Engine is required")
    module = _load(source, selector)
    lowered = _reload(_lower_for_build(module))
    inputs = make_inputs(selector)
    if capture:
        fn = lowered.entry_function()
        constants = {} if make_constants is None else make_constants(selector)
        raw = ane_codegen.function_image(fn, constants).to_bytes()
        assert sha256(raw).hexdigest() == image
        device_inputs = []
        for param, value in zip(fn.params, inputs):
            if param.is_const:
                weight = constants.get(param.name)
                value = (
                    utils.torch.zeros_like(value)
                    if weight is None
                    else utils.torch.from_numpy(np.frombuffer(weight, dtype="<f2").copy()).reshape(
                        value.shape
                    )
                )
            device_inputs.append(value)
        inputs = tuple(device_inputs)
    expected = evaluator.evaluate(module, *(value.clone() for value in inputs))
    label = Path(source).stem + (f".{selector}" if selector else "")
    if capture:
        print(f"D5_DEVICE_BEGIN scheduled/{label} {image}", flush=True)
    actual = _device.run(
        tilefoundry.compile(lowered), lowered, inputs, image=raw if capture else None
    )
    if capture:
        np.savez(
            Path(capture) / f"{label}.npz", actual=actual[0].numpy(), expected=expected.numpy()
        )
        different = (
            (actual[0].view(utils.torch.int16) != expected.view(utils.torch.int16))
            .count_nonzero()
            .item()
        )
        print(
            f"D5_DEVICE_RESULT scheduled/{label} {different}/{actual[0].numel()} different",
            flush=True,
        )
    for value in actual:
        assert value.shape == expected.shape and value.dtype == expected.dtype
        assert utils.torch.equal(value.view(utils.torch.int16), expected.view(utils.torch.int16))


@pytest.mark.parametrize(
    ("source", "selector", "make_constants"),
    [
        pytest.param(
            "conv_streamed.py", None, _conv_streamed_coefficients, id="scheduled/conv_streamed"
        ),
        pytest.param("conv_tables.py", None, None, id="scheduled/conv_tables"),
        pytest.param("conv_variants.py", None, None, id="scheduled/conv_variants"),
        pytest.param("ffn_tile_palette.py", None, None, id="scheduled/ffn_tile_palette"),
        pytest.param(
            "sparse_stride2.py",
            "Fp16Stride",
            _sparse_stride2_fp16_stride_coefficients,
            id="scheduled/sparse_stride2.Fp16Stride",
        ),
        pytest.param(
            "sparse_stride2.py",
            "Fp16Padded",
            _sparse_stride2_fp16_stride_coefficients,
            id="scheduled/sparse_stride2.Fp16Padded",
        ),
        pytest.param(
            "sparse_stride2.py",
            "PalettePadded",
            _sparse_stride2_fp16_stride_coefficients,
            id="scheduled/sparse_stride2.PalettePadded",
        ),
        pytest.param(
            "sparse_stride2.py",
            "PaletteBias",
            _sparse_stride2_fp16_stride_coefficients,
            id="scheduled/sparse_stride2.PaletteBias",
        ),
        pytest.param(
            "sparse_stride2.py",
            "PaletteGelu",
            _sparse_stride2_fp16_stride_coefficients,
            id="scheduled/sparse_stride2.PaletteGelu",
        ),
        pytest.param(
            "ffn_palette_windows.py",
            "Palette6",
            _ffn_palette_windows_palette6_coefficients,
            id="scheduled/ffn_palette_windows.Palette6",
        ),
        pytest.param(
            "ffn_palette_windows.py",
            "Palette8",
            _ffn_palette_windows_palette6_coefficients,
            id="scheduled/ffn_palette_windows.Palette8",
        ),
        pytest.param(
            "sparse_stride2.py",
            "SplitPaletteGelu",
            _sparse_stride2_split_palette_gelu_coefficients,
            id="scheduled/sparse_stride2.SplitPaletteGelu",
        ),
    ],
)
def test_sdk_image_fixture(source, selector, make_constants, tmp_path):
    """The portable SDK and the pinned offline assembly agree on canonical images."""
    compiler = shutil.which("c++")
    assert compiler is not None, "the ANE coefficient fixture requires a C++17 compiler"
    fn = _lower_for_build(_load(source, selector)).entry_function()
    ctx = ane_tir.build_context(fn, defer_sparse=True)
    image = ane_codegen.assemble_image(fn, ctx)
    skeleton = image.to_bytes(skeleton=True)
    constants = None if make_constants is None else make_constants(selector)
    if constants is None:
        patterns = np.array(
            [0x8000, 0, 0x3C00, 0xBC00, 0x7E01, 0x0001, 0x4400, 0xC800], dtype="<u2"
        )
        constants = {
            param.name: np.resize(patterns, np.prod(param.type.shape)).tobytes()
            for param in fn.params
            if param.is_const
        }
    inputs = dict.fromkeys(
        item.constant.name
        for weight, bias, *_ in ctx.coefficients
        for item in (weight, bias)
        if item is not None
    )
    weights = []
    for name in inputs:
        path = tmp_path / name
        path.write_bytes(constants[name])
        weights.append(path)
    prefix = tmp_path / "prefix.hwx"
    prefix.write_bytes(skeleton[: hwx.coefficient_offset(skeleton)])
    expected = tmp_path / "expected.hwx"
    expected.write_bytes(ane_codegen.function_image(fn, constants).to_bytes())
    definitions, pointer = plan.emit("fixture", ctx, image, skeleton)
    fixture = tmp_path / "fixture.cpp"
    fixture.write_text(
        (INPUTS / "packing.cpp").read_text()
        + "\n"
        + definitions
        + f"int main(int argc, char **argv) {{ return run_fixture(*({pointer}), argc, argv); }}\n"
    )
    sdk = Path(ane_codegen.__file__).parent
    binary = tmp_path / "fixture"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-I",
            sdk / "include",
            fixture,
            sdk / "coefficients.cpp",
            "-o",
            binary,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run([binary, prefix, expected, *weights], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
