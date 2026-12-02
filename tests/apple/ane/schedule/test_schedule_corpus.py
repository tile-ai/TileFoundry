"""ANE HIR offered to the candidate report; hand-scheduled ANE IR evaluated and lowered.

A fixture under ``hir/`` is checked through the candidate report. A fixture under
``scheduled/``, and each module of a fixture under ``ops/``, is loaded, type-checked,
evaluated by core's HIR evaluator, lowered, printed as TIR and reloaded; lowered TIR
is not evaluated.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import tilefoundry
from tests.apple.ane import device
from tests.core._corpus import Case, Problems, case, cases, reload, special
from tilefoundry import analysis, inspection, utils
from tilefoundry.interfaces import evaluator, schedule
from tilefoundry.ir import core, expr
from tilefoundry.ir.hir import schedule as hir_schedule
from tilefoundry.passes import transforms
from tilefoundry.schedule import candidates, finalize
from tilefoundry_apple.ane.codegen import hwx, plan
from tilefoundry_apple.ane.codegen import module as ane_codegen
from tilefoundry_apple.ane.codegen import tir as ane_tir
from tilefoundry_apple.ane.ir import tir

ROOT = Path(__file__).parents[1] / "fixtures"
SCHEDULED = ROOT / "scheduled"


def small(shape, seed, low=-1, high=1):
    """An f16 tensor of *shape* whose entries are integers in [low, high]."""
    generator = utils.torch.Generator().manual_seed(seed)
    return utils.torch.randint(low, high + 1, shape, generator=generator).to(utils.torch.float16)


def inside_average(x, *window, **options):
    """An average pool of *x*: each window sum times the fp16 reciprocal of its cells in the map."""
    sums = utils.F.avg_pool2d(x.float(), *window, **options, divisor_override=1)
    inside = utils.F.avg_pool2d(utils.torch.ones(1, 1, *x.shape[2:]), *window, **options, divisor_override=1)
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


@dataclass(frozen=True)
class AneCase(Case):
    """One ANE fixture; a field names the error its stage must raise.

    ``refusal`` is the load-time VerifyError, ``finalize_refusal`` the LoweringError and
    ``emit_refusal`` the error code generation raises. ``runs`` marks a scheduled fixture
    that goes through the whole flow: every host generates its code, and a machine with a
    neural engine also compiles it, runs it and requires the result to equal the evaluator's.
    ``image`` pins the SHA-256 of the complete serialized HWX.
    """

    refusal: str | None = None
    finalize_refusal: str | None = None
    emit_refusal: str | None = None
    runs: bool = False
    image: str | None = None
    exact_reprint: bool = True

    def inputs(self) -> tuple | None:
        """The entry's torch inputs, or None when the case is not evaluated."""
        return None

    def constants(self):
        """Return image coefficients, or None to use the emitter's zero coefficients."""
        return None

    def image_bytes(self, fn):
        return ane_codegen.function_image(fn, self.constants()).to_bytes()


@dataclass(frozen=True)
class CandidateState:
    module: object
    entry: object
    candidates: dict


@dataclass(frozen=True)
class ScheduledState:
    module: core.Module | None
    result: object
    lowered: core.Module | None


def _rows(state, label):
    return [row for row in state.candidates["lines"] if row["line"].split(":")[0] == label]


def _row(state, label):
    rows = _rows(state, label)
    assert len(rows) == 1, (label, state.candidates)
    return rows[0]


def _bindings(fit):
    return dict((p["name"], p["value"]) for p in fit["path"])


def _requires(state, label, instruction, **bindings):
    row = _row(state, label)
    fits = [fit for fit in row["candidates"] if fit["id"] == instruction]
    assert fits, (label, instruction, row)
    assert any(
        all(str(value) == _bindings(fit).get(key) for key, value in bindings.items()) for fit in fits
    ), (label, instruction, bindings, fits)


def _rejects(state, label, instruction, reason):
    row = _row(state, label)
    assert all(fit["id"] != instruction for fit in row["candidates"]), row
    assert any(fit["id"] == instruction and reason in fit["reason"] for fit in row["refused"]), row


def _attributes(state, label, instruction):
    """The attributes the HIR match gives *instruction* for the call labelled *label*."""
    (call,) = (
        node for node in core.collect_exprs(state.entry.body)
        if isinstance(node, expr.Call) and (expr.value_label(node) or "").split(":")[0] == label
    )
    attributes, _ = schedule.candidate_operands(call, instruction)
    return attributes


def _no_ane(state, label):
    """No ``T.ane.*`` instruction lists *label*, whether its row refuses them all or is absent.

    A call whose HIR op has no instruction at all has no row.
    """
    for row in _rows(state, label):
        assert all(not fit["id"].startswith("T.ane.") for fit in row["candidates"]), row


class _Issued(core.StmtVisitor[None]):
    def visit_Evaluate(self, stmt, found):
        found.append(stmt)


def _statements(lowered: core.Module) -> list[core.Evaluate]:
    statements: list[core.Evaluate] = []
    _Issued().visit(lowered.entry_function(), statements)
    return statements


def _attribute(op, declared):
    value = getattr(op, declared.name)
    if declared.has_default and value == declared.default:
        return None
    return f"{declared.name}={getattr(value, 'name', value)}"


def issued(lowered: core.Module) -> list[str]:
    """Each statement the lowered entry issues: its Op, operands and non-default attributes.

    An operand is a parameter's name or ``t<i>``, a temporary numbered by its first use.
    """
    params = {param.name for param in lowered.entry_function().params}
    temporaries: dict[str, str] = {}

    def operand(arg):
        return arg.name if arg.name in params else temporaries.setdefault(arg.name, f"t{len(temporaries)}")

    described = []
    for stmt in _statements(lowered):
        op = stmt.callable
        attributes = (_attribute(op, declared) for declared in expr.signature_of(type(op)) if declared.kind == "attribute")
        fields = [*map(operand, stmt.args), *filter(None, attributes)]
        described.append(f"{expr.get_registered_name(type(op))}({', '.join(fields)})")
    return described


def _hir(case, problems):
    module = problems.run("load", case.load)
    checked = problems.run("check", lambda m: analysis.check_program(m, m.entry_function()), module)
    report = problems.run("candidates", lambda pair: candidates(*pair), checked)
    if report is not None:
        problems.run("guard", case.guard, CandidateState(*checked, report), problems)


def _refused(case):
    with pytest.raises(expr.VerifyError, match=case.refusal):
        case.load()


def _evaluate(case, module):
    return evaluator.evaluate(module, *(value.clone() for value in case.inputs()))


def _finalize(case, checked):
    analyzed = analysis.analyze(*checked, analysis=("memory",))
    if case.finalize_refusal is None:
        return finalize(analyzed)
    with pytest.raises(transforms.LoweringError) as refused:
        finalize(analyzed)
    assert case.finalize_refusal in str(refused.value)
    return None


def _unemitted(case, lowered):
    with pytest.raises(ValueError, match=case.emit_refusal):
        device.emit(lowered)


def _compare_image(case, lowered):
    actual = sha256(case.image_bytes(lowered.entry_function())).hexdigest()
    assert actual == case.image, f"HWX SHA-256 {actual} != {case.image}"


def _capture_device_result(case, lowered, directory):
    """Compare one execution of the exact pinned image and retain both fp16 tensors."""
    assert device.available(), "SUDO_NOT_PRIMED or device execution is disabled"
    fn = lowered.entry_function()
    image = case.image_bytes(fn)
    assert sha256(image).hexdigest() == case.image
    constants = case.constants() or {}
    inputs = []
    for param, value in zip(fn.params, case.inputs()):
        if param.is_const:
            raw = constants.get(param.name)
            value = (utils.torch.zeros_like(value) if raw is None else
                     utils.torch.from_numpy(np.frombuffer(raw, dtype="<f2").copy()).reshape(value.shape))
        inputs.append(value)
    expected = evaluator.evaluate(case.load(), *(value.clone() for value in inputs))
    print(f"D5_DEVICE_BEGIN {case.id} {case.image}", flush=True)
    (actual,) = device.run(tilefoundry.compile(lowered), lowered, tuple(inputs), image=image)
    label = case.id.removeprefix("scheduled/")
    np.savez(directory / f"{label}.npz", actual=actual.numpy(), expected=expected.numpy())
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    different = (actual.view(utils.torch.int16) != expected.view(utils.torch.int16)).count_nonzero().item()
    print(f"D5_DEVICE_RESULT {case.id} {different}/{actual.numel()} different", flush=True)
    assert different == 0, f"{different}/{actual.numel()} fp16 values differ bitwise"


def _scheduled(case, problems):
    if case.refusal is not None:
        problems.run("load refusal", _refused, case)
        return
    module = problems.run("load", case.load)
    checked = problems.run("check", lambda m: analysis.check_program(m, m.entry_function()), module)
    result = None
    if case.inputs() is not None:
        result = problems.run("evaluate", _evaluate, case, module)
    lowered = problems.run("finalize", _finalize, case, checked)
    if case.image is not None:
        problems.run("image", _compare_image, case, lowered)
    if case.finalize_refusal is None:
        printed = problems.run("print TIR", inspection.as_script, lowered)
        lowered = problems.run("reload TIR", lambda text: reload(text, lowered.name), printed)
        reprinted = problems.run("reprint TIR", inspection.as_script, lowered)
        if case.exact_reprint:
            problems.expect("reprinted TIR", lambda text: text == printed, reprinted)
    capture = os.environ.get("TILEFOUNDRY_ANE_D5_DIR")
    if capture and case.image is not None:
        if case.inputs() is None:
            pytest.fail(f"{case.id} has no existing evaluator inputs")
        problems.run("D5 device capture", _capture_device_result, case, lowered, Path(capture))
    elif case.runs:
        problems.run("emit", device.emit, lowered)
        if device.available():
            compiled = problems.run("compile", tilefoundry.compile, lowered)
            ran = problems.run("run", device.run, compiled, lowered, case.inputs())
            problems.expect(
                "device results", lambda results: all(
                    utils.torch.equal(r.view(utils.torch.int16), result.view(utils.torch.int16)) for r in results
                ), ran
            )
    if case.emit_refusal is not None:
        problems.run("emit refusal", _unemitted, case, lowered)
    problems.run("guard", case.guard, ScheduledState(module, result, lowered), problems)


@case
class ConvCandidates(AneCase):
    path: Path = ROOT / "hir" / "conv.py"

    def guard(self, state, problems):
        _requires(state, "same", "T.ane.conv", stride=(1, 1))
        _rejects(state, "horizontal_step", "T.ane.conv", "stride")
        _rejects(state, "strided", "T.ane.conv", "stride")
        _requires(state, "grouped", "T.ane.conv", stride=(1, 1), groups=2)
        _rejects(state, "single", "T.ane.conv", "no applicable HIR declaration")
        _rejects(state, "dilated", "T.ane.conv", "dilation")
        _rejects(state, "wide_step", "T.ane.conv", "stride")
        _rejects(state, "wide_pad", "T.ane.conv", "padding")


@case
class MatMulCandidates(AneCase):
    path: Path = ROOT / "hir" / "matmul.py"

    def guard(self, state, problems):
        _requires(state, "product", "T.ane.conv")
        _rejects(state, "rows", "T.ane.conv", "layout")
        _rejects(state, "single", "T.ane.conv", "no applicable HIR declaration")


@case
class ActivationCandidates(AneCase):
    path: Path = ROOT / "hir" / "activation.py"

    def guard(self, state, problems):
        _requires(state, "rectified", "T.ane.bypass", nonlinear="RELU")
        _no_ane(state, "squashed")
        _rejects(state, "single", "T.ane.bypass", "no applicable HIR declaration")


@case
class PoolCandidates(AneCase):
    path: Path = ROOT / "hir" / "pool.py"

    def guard(self, state, problems):
        for label in ("maximum", "average", "padded", "ceiled", "ceiled_valid"):
            _requires(state, label, "T.ane.pool")
        _rejects(state, "wide_step", "T.ane.pool", "stride")
        _rejects(state, "ceiled_average", "T.ane.pool", "no applicable HIR declaration")


@case
class UnaryCandidates(AneCase):
    """The report path omits the attributes a match fixes, so they are read from the pairing."""

    path: Path = ROOT / "hir" / "unary.py"

    def guard(self, state, problems):
        for label, fixed in (("absolute", {"abs": True}), ("squared", {"square": True}), ("negated", {"scale": -1.0})):
            _requires(state, label, "T.ane.unary")
            assert _attributes(state, label, tir.Unary) == fixed, label
        _no_ane(state, "rounded")


@case
class BinaryCandidates(AneCase):
    path: Path = ROOT / "hir" / "binary.py"

    def guard(self, state, problems):
        for label, kind in (
            ("added", "ADD"), ("subtracted", "SUB"), ("multiplied", "MUL"), ("smaller", "MIN"), ("larger", "MAX"),
        ):
            _requires(state, label, "T.ane.binary", kind=kind)
        _rejects(state, "divided", "T.ane.binary", "kind")
        _rejects(state, "broadcast", "T.ane.binary", "shape")
        _requires(state, "channel_broadcast", "T.ane.binary", kind="ADD")
        _rejects(state, "single", "T.ane.binary", "no applicable HIR declaration")


@case
class ReduceCandidates(AneCase):
    path: Path = ROOT / "hir" / "reduce.py"

    def guard(self, state, problems):
        for label in ("total", "largest", "smallest", "width", "flat"):
            _requires(state, label, "T.ane.reduce")
        _rejects(state, "mean", "T.ane.reduce", "kind")
        _rejects(state, "channels", "T.ane.reduce", "axes")
        _rejects(state, "height", "T.ane.reduce", "axes")


@case
class TransposeCandidates(AneCase):
    path: Path = ROOT / "hir" / "transpose.py"

    def guard(self, state, problems):
        _requires(state, "swapped", "T.ane.bypass", perm=(2, 1, 0))
        _requires(state, "rotated", "T.ane.bypass", perm=(1, 2, 0))
        _rejects(state, "batch", "T.ane.bypass", "perm")


@case
class ConvVariants(AneCase):
    """The engine's SiLU and sigmoid tables stay within 2**-6 and 2**-11 of the functions."""

    path: Path = ROOT / "scheduled" / "conv_variants.py"
    runs: bool = True

    def inputs(self):
        return (
            small((1, 32, 16, 16), 10), small((32, 32, 1, 1), 11), small((32,), 12, -3, 3), small((32, 32, 1, 1), 13),
            small((32, 32, 1, 1), 14), small((32, 32, 3, 3), 15), small((32, 1, 3, 3), 16),
        )

    def guard(self, state, problems):
        x, rectified, b, silu, sigmoid, padded, depthwise = self.inputs()
        relu, smooth, squashed, same, grouped = state.result.split(32, dim=1)
        assert utils.torch.equal(relu, utils.F.conv2d(x, rectified, b).relu())
        assert (smooth.float() - utils.F.silu(utils.F.conv2d(x, silu).float())).abs().max() <= 2**-6
        assert (squashed.float() - utils.F.conv2d(x, sigmoid).float().sigmoid()).abs().max() <= 2**-11
        assert utils.torch.equal(same, utils.F.conv2d(x, padded, padding=1))
        assert utils.torch.equal(grouped, utils.F.conv2d(x, depthwise, padding=1, groups=32))
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.conv(t0, rectified, t1, b, nonlinear=RELU)", "T.ane.store(t1, t2)",
            "T.ane.conv(t0, silu, t3, nonlinear=SILU)", "T.ane.store(t3, t4)",
            "T.ane.conv(t0, sigmoid, t5, nonlinear=SIGMOID)", "T.ane.store(t5, t6)",
            "T.ane.conv(t0, padded, t7, padding=(1, 1))", "T.ane.bypass(t7, t8)", "T.ane.store(t8, t9)",
            "T.ane.conv(t0, depthwise, t10, padding=(1, 1), groups=32)", "T.ane.store(t10, t11)",
        ]


@case
class ConvWide(AneCase):
    """A lane computes at most 16 outputs a pass: 640 outputs take three passes, 128 one."""

    path: Path = ROOT / "scheduled" / "conv_wide.py"
    runs: bool = True

    def inputs(self):
        return (
            small((1, 32, 16, 16), 20), small((640, 32, 1, 1), 21), small((640,), 22, -3, 3),
            small((32, 640, 1, 1), 23), small((128, 32, 3, 3), 24),
        )

    def guard(self, state, problems):
        x, wide, b, down, padded = (value.float() for value in self.inputs())
        y = utils.F.conv2d(x, wide, b)
        expected = utils.torch.cat((y, utils.F.conv2d(y, down), utils.F.conv2d(x, padded, padding=1)), dim=1)
        assert utils.torch.equal(state.result, expected.to(utils.torch.float16))
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.conv(t0, wide, t1, b)", "T.ane.conv(t1, down, t2)", "T.ane.store(t2, t3)",
            "T.ane.conv(t0, wide, t4, b)", "T.ane.store(t4, t5)",
            "T.ane.conv(t0, padded, t6, padding=(1, 1))", "T.ane.store(t6, t7)",
        ]


@case
class ConvSplit(AneCase):
    """Each task reads its window of one weight and one bias constant."""

    path: Path = ROOT / "scheduled" / "conv_split.py"
    runs: bool = True

    def inputs(self):
        return small((1, 64, 16, 16), 30), small((1024, 64, 3, 3), 31), small((1024,), 32, -3, 3)

    def guard(self, state, problems):
        x, w, b = (value.float() for value in self.inputs())
        expected = utils.F.conv2d(x, w, b, padding=1)
        assert utils.torch.equal(state.result, expected.to(utils.torch.float16))
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.conv(t0, t1, t2, t3, padding=(1, 1))", "T.ane.store(t2, t4)",
            "T.ane.conv(t0, t5, t6, t7, padding=(1, 1))", "T.ane.store(t6, t8)",
        ]


@case
class ConvTables(AneCase):
    """The GELU, tanh, SiLU and sigmoid tables stay within 2**-7, 2**-9, 2**-6 and 2**-8."""

    path: Path = ROOT / "scheduled" / "conv_tables.py"
    runs: bool = True

    def inputs(self):
        x = utils.torch.linspace(-12, 12, 8192).reshape(1, 32, 16, 16).to(utils.torch.float16)
        identity = utils.torch.eye(32).reshape(32, 32, 1, 1).to(utils.torch.float16)
        return (x, identity, identity, identity, identity, small((640, 32, 1, 1), 40) / 8, small((640,), 41, -3, 3) / 4)

    def guard(self, state, problems):
        x, *_, wide, b = (value.float() for value in self.inputs())
        h = tir.evaluation.f16(utils.F.conv2d(x, wide, b))
        expected = (utils.F.gelu(x), x.tanh(), utils.F.silu(x), x.sigmoid(), utils.F.gelu(h))
        bounds = (2**-7, 2**-9, 2**-6, 2**-8, 2**-7)
        results = state.result.float().split((32, 32, 32, 32, 640), dim=1)
        for result, value, bound in zip(results, expected, bounds, strict=True):
            assert (result - value).abs().max() <= bound
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.conv(t0, gelu, t1, nonlinear=GELU)", "T.ane.store(t1, t2)",
            "T.ane.conv(t0, tanh, t3, nonlinear=TANH)", "T.ane.store(t3, t4)",
            "T.ane.conv(t0, silu, t5, nonlinear=SILU)", "T.ane.store(t5, t6)",
            "T.ane.conv(t0, sigmoid, t7, nonlinear=SIGMOID)", "T.ane.store(t7, t8)",
            "T.ane.conv(t0, wide, t9, b, nonlinear=GELU)", "T.ane.store(t9, t10)",
        ]


@case
class LayerNorm(AneCase):
    """Random tokens of mean within 2 and deviation from 1/4 to 4.

    The result stays within 2**-7 of the exact normalization, relative above 1: the fp16
    centring loses most of it, the engine's reciprocal square root at most 1.5 units.
    """

    path: Path = ROOT / "scheduled" / "layer_norm.py"
    runs: bool = True

    def inputs(self):
        generator = utils.torch.Generator().manual_seed(50)
        spread = 2.0 ** (utils.torch.rand((1, 1, 1, 64), generator=generator) * 4 - 2)
        centre = utils.torch.rand((1, 1, 1, 64), generator=generator) * 4 - 2
        x = utils.torch.randn((1, 32, 1, 64), generator=generator) * spread + centre
        return (x.to(utils.torch.float16),)

    def guard(self, state, problems):
        (x,) = self.inputs()
        expected = utils.F.layer_norm(x.float().transpose(1, 3), (x.shape[1],), eps=1e-5).transpose(1, 3)
        assert ((state.result.float() - expected).abs() <= 2**-7 * expected.abs().clamp(min=1)).all()
        scale = 1 / x.shape[1]
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.bypass(t0, t1, perm=(2, 1, 0))",
            f"T.ane.reduce(t1, t2, axes=(3,), keepdim=True, kind=SUM, scale={scale}, to_width=True)",
            "T.ane.binary(t0, t2, t3, kind=SUB)", "T.ane.bypass(t3, t4, perm=(2, 1, 0))",
            f"T.ane.reduce(t4, t5, axes=(3,), keepdim=True, kind=SUM, square=True, scale={scale}, post=RSQRT, "
            "epsilon=1e-05, to_width=True)",
            "T.ane.binary(t3, t5, t6, kind=MUL)", "T.ane.store(t6, out)",
        ]


@case
class LayerNormWide(LayerNorm):
    """Integer tokens over 1280 channels whose sums fp16 holds exactly.

    The engine's order along a row longer than 256 is not decoded, so the sums stay exact:
    every token has an integer mean within one and deviations of one in 5j pairs.
    """

    path: Path = ROOT / "scheduled" / "layer_norm_wide.py"

    def inputs(self):
        pairs = (15, 20, 25, 40, 60, 70, 80, 105, 130, 160, 225, 320, 445, 510)
        return (centred(1280, 64, tuple(((count, 1),) for count in pairs), (-1, 0, 1)),)


@case
class MixedChain(AneCase):
    """Each engine reads the other's results from L2; a planar sum reads one result of each."""

    path: Path = ROOT / "scheduled" / "mixed_chain.py"
    runs: bool = True

    def inputs(self):
        return small((1, 16, 16, 16), 10), small((32, 16, 1, 1), 11), small((16, 32, 3, 3), 12)

    def guard(self, state, problems):
        x, v, w = (value.float() for value in self.inputs())
        h = utils.F.conv2d((x + 1) * 2, v)
        expected = utils.torch.cat((utils.F.conv2d(h + h.abs(), w), utils.F.conv2d(h, w)), dim=1)
        assert utils.torch.equal(state.result, expected.to(utils.torch.float16))
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.bypass(t0, t1)", "T.ane.unary(t1, t2, scale=2.0, bias=1.0)",
            "T.ane.conv(t2, v, t3)", "T.ane.unary(t3, t4, abs=True)", "T.ane.binary(t3, t4, t5, kind=ADD)",
            "T.ane.conv(t5, w, t6)", "T.ane.store(t6, t7)", "T.ane.conv(t3, w, t8)", "T.ane.store(t8, t9)",
        ]


@case
class Ffn(AneCase):
    """The four passes stay within 0.5 of the block computed with an exact SiLU."""

    path: Path = ROOT / "scheduled" / "ffn.py"
    runs: bool = True

    def inputs(self):
        return (small((1, 32, 16, 16), 10), small((32, 32, 1, 1), 11),
                small((32, 32, 1, 1), 12), small((32, 32, 1, 1), 13))

    def guard(self, state, problems):
        x, gate, up, down = (value.float() for value in self.inputs())
        hidden = utils.F.silu(utils.F.conv2d(x, gate)) * utils.F.conv2d(x, up)
        assert (state.result.float() - utils.F.conv2d(hidden, down)).abs().max() <= 0.5


@case
class FfnTile(AneCase):
    """A Whisper feed-forward tile of 128 tokens at realistic scale, within 2**-6 of the exact.

    The GELU table's 2**-7 dominates the error. No product or partial sum leaves [-8, 8],
    far inside the 2**15 the accumulator holds.
    """

    path: Path = ROOT / "scheduled" / "ffn_tile.py"
    runs: bool = True

    def inputs(self):
        generator = utils.torch.Generator().manual_seed(52)
        x = utils.torch.randn((1, 1280, 1, 128), generator=generator)
        w1 = utils.torch.randn((5120, 1280, 1, 1), generator=generator) * 1280**-0.5
        b1 = utils.torch.randn((5120,), generator=generator) / 64
        w2 = utils.torch.randn((1280, 5120, 1, 1), generator=generator) * 5120**-0.5
        b2 = utils.torch.randn((1280,), generator=generator) / 64
        return tuple(value.to(utils.torch.float16) for value in (x, w1, b1, w2, b2))

    def guard(self, state, problems):
        x, w1, b1, w2, b2 = (value.double() for value in self.inputs())
        expected = x + utils.F.conv2d(utils.F.gelu(utils.F.conv2d(x, w1, b1)), w2, b2)
        assert ((state.result.double() - expected).abs() <= 2**-6 * expected.abs().clamp(min=1)).all()
        fc1 = [f"T.ane.conv(t0, t{k}, t{k + 1}, t{k + 2}, nonlinear=GELU)" for k in range(1, 49, 3)]
        fc2 = [f"T.ane.conv(t49, t{k}, t{k + 1}, t{k + 2})" for k in range(50, 110, 3)]
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", *fc1, *fc2, "T.ane.binary(t110, t0, t111, kind=ADD)", "T.ane.store(t111, out)",
        ]


def palettized(generator, shape):
    """Weights N(0, 1/fan-in) rounded to the nearest of 16 values at the normal's quantiles."""
    sigma = shape[1] ** -0.5
    levels = utils.torch.distributions.Normal(0.0, sigma).icdf((utils.torch.arange(16) + 0.5) / 16)
    values = utils.torch.randn(shape, generator=generator) * sigma
    return levels[(values[..., None] - levels).abs().argmin(-1)]


@case
class FfnTilePalette(FfnTile):
    """The feed-forward tile with weights of 16 values each, the engine reading 4-bit indices."""

    path: Path = ROOT / "scheduled" / "ffn_tile_palette.py"

    def inputs(self):
        generator = utils.torch.Generator().manual_seed(53)
        x = utils.torch.randn((1, 1280, 1, 128), generator=generator)
        w1 = palettized(generator, (5120, 1280, 1, 1))
        b1 = utils.torch.randn((5120,), generator=generator) / 64
        w2 = palettized(generator, (1280, 5120, 1, 1))
        b2 = utils.torch.randn((1280,), generator=generator) / 64
        return tuple(value.to(utils.torch.float16) for value in (x, w1, b1, w2, b2))

    def guard(self, state, problems):
        x, w1, b1, w2, b2 = (value.double() for value in self.inputs())
        expected = x + utils.F.conv2d(utils.F.gelu(utils.F.conv2d(x, w1, b1)), w2, b2)
        assert ((state.result.double() - expected).abs() <= 2**-6 * expected.abs().clamp(min=1)).all()
        fc1 = [f"T.ane.conv(t0, t{k}, t{k + 1}, t{k + 2}, nonlinear=GELU)" for k in range(1, 13, 3)]
        fc2 = [f"T.ane.conv(t13, t{k}, t{k + 1}, t{k + 2})" for k in range(14, 26, 3)]
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", *fc1, *fc2, "T.ane.binary(t26, t0, t27, kind=ADD)", "T.ane.store(t27, out)",
        ]


@case
class ConvRelu(AneCase):
    path: Path = ROOT / "scheduled" / "conv_relu.py"
    emit_refusal: str = "convolution weights and biases must be constant parameters or windows of them"

    def inputs(self):
        return small((1, 32, 16, 16), 0), small((32, 32, 3, 3), 1), small((32,), 2, -3, 3)

    def guard(self, state, problems):
        x, w, b = (value.float() for value in self.inputs())
        assert utils.torch.equal(state.result, utils.F.conv2d(x, w, b, padding=1).relu().to(utils.torch.float16))
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.conv(t0, w, t1, b, padding=(1, 1), nonlinear=RELU)", "T.ane.store(t1, out)"
        ]


@case
class MatMul(AneCase):
    """Row m of the [256, 16] matrix is row m % 8 of channel m // 8; w holds the right operand."""

    path: Path = ROOT / "scheduled" / "matmul.py"
    runs: bool = True

    def inputs(self):
        return small((256, 16), 0), small((32, 16, 1, 1), 1)

    def guard(self, state, problems):
        a, w = (value.float() for value in self.inputs())
        assert utils.torch.equal(state.result, (a @ w.flatten(1).T).to(utils.torch.float16))
        assert issued(state.lowered) == [
            "T.ane.load(a, t0)", "T.ane.bypass(t0, t1, perm=(2, 1, 0))", "T.ane.conv(t1, w, t2)",
            "T.ane.bypass(t2, t3, perm=(2, 1, 0))", "T.ane.store(t3, out)",
        ]


@case
class MatMulTiled(MatMul):
    """Four tiles of 16 channels share one weight constant; each stores into its output window."""

    path: Path = ROOT / "scheduled" / "matmul_tiled.py"

    def inputs(self):
        return small((1, 64, 8, 16), 0), small((16, 16, 1, 1), 1)

    def guard(self, state, problems):
        a, w = (value.float() for value in self.inputs())
        assert utils.torch.equal(state.result, (a @ w.flatten(1).T).to(utils.torch.float16))
        assert issued(state.lowered)[:5] == [
            "T.ane.load(t0, t1)", "T.ane.bypass(t1, t2, perm=(2, 1, 0))", "T.ane.conv(t2, w, t3)",
            "T.ane.bypass(t3, t4, perm=(2, 1, 0))", "T.ane.store(t4, t5)",
        ]


@case
class Chain(AneCase):
    """The first product stays in the on-chip buffer: the second reads it there."""

    path: Path = ROOT / "scheduled" / "chain.py"
    runs: bool = True

    def inputs(self):
        return small((1, 16, 8, 16), 0), small((16, 16, 1, 1), 1), small((16, 16, 1, 1), 2)

    def guard(self, state, problems):
        a, b, w = (value.float() for value in self.inputs())
        assert utils.torch.equal(state.result, (a @ b.flatten(1).T @ w.flatten(1).T).to(utils.torch.float16))
        assert issued(state.lowered) == [
            "T.ane.load(a, t0)", "T.ane.bypass(t0, t1, perm=(2, 1, 0))", "T.ane.conv(t1, b, t2)",
            "T.ane.conv(t2, w, t3)", "T.ane.bypass(t3, t4, perm=(2, 1, 0))", "T.ane.store(t4, out)",
        ]


@case
class TransposeHwc(AneCase):
    path: Path = ROOT / "scheduled" / "transpose_hwc.py"
    runs: bool = True

    def inputs(self):
        return ((utils.torch.arange(4096) - 2048).reshape(1, 32, 8, 16).to(utils.torch.float16),)

    def guard(self, state, problems):
        (x,) = self.inputs()
        assert utils.torch.equal(state.result, x.permute(0, 2, 3, 1))
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.bypass(t0, t1, perm=(1, 2, 0))", "T.ane.store(t1, out)"
        ]


@case
class Pool(AneCase):
    """An average multiplies the window sum by the fp16 reciprocal of the window size."""

    path: Path = ROOT / "scheduled" / "pool.py"

    def inputs(self):
        return (small((1, 32, 16, 16), 0, -3, 3),)

    def guard(self, state, problems):
        (x,) = self.inputs()
        sums = utils.F.avg_pool2d(x.float(), 3, 2, 1, divisor_override=1)
        reciprocal = tir.evaluation.f16(utils.torch.tensor(1 / 9))
        assert utils.torch.equal(state.result, tir.evaluation.f16(sums * reciprocal).to(utils.torch.float16))
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)",
            "T.ane.pool(t0, t1, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), kind=AVG)",
            "T.ane.store(t1, out)",
        ]


@case
class PoolVariants(AneCase):
    """Padding and an overhang take no part in a max: every input is negative."""

    path: Path = ROOT / "scheduled" / "pool_variants.py"
    runs: bool = True

    def inputs(self):
        return (small((1, 32, 16, 16), 0, -7, -1),)

    def guard(self, state, problems):
        (x,) = self.inputs()
        m = utils.F.max_pool2d(x, 2, 2)
        expected = utils.torch.cat((
            (m + 1) * 2, inside_average(m, 3, 1, 1), utils.F.max_pool2d(x, 3, 2, 1),
            utils.F.max_pool2d(x, 3, 2, ceil_mode=True), inside_average(x, 3, 2, ceil_mode=True),
        ), dim=1)
        assert utils.torch.equal(state.result, expected)
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.pool(t0, t1, kernel_size=(2, 2), stride=(2, 2), kind=MAX)",
            "T.ane.unary(t1, t2, scale=2.0, bias=1.0)", "T.ane.store(t2, t3)",
            "T.ane.pool(t1, t4, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), count_include_pad=False, kind=AVG)",
            "T.ane.store(t4, t5)",
            "T.ane.pool(t0, t6, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), kind=MAX)", "T.ane.store(t6, t7)",
            "T.ane.pool(t0, t8, kernel_size=(3, 3), stride=(2, 2), ceil_mode=True, kind=MAX)", "T.ane.store(t8, t9)",
            "T.ane.pool(t0, t10, kernel_size=(3, 3), stride=(2, 2), ceil_mode=True, count_include_pad=False, kind=AVG)",
            "T.ane.store(t10, t11)",
        ]


@case
class Unary(AneCase):
    path: Path = ROOT / "scheduled" / "unary.py"
    runs: bool = True

    def inputs(self):
        return (small((1, 32, 16, 16), 0, -3, 3),)

    def guard(self, state, problems):
        (x,) = self.inputs()
        clipped = (2 * x + 3).clamp(0, 6)
        assert utils.torch.equal(state.result, (((clipped - 2).abs().clamp(0, 3) + 1) * 2 - 5) ** 2)
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.unary(t0, t1, pre_scale=2.0, bias=3.0, clamp=(0.0, 6.0))",
            "T.ane.unary(t1, t2, bias=-2.0, abs=True, clamp=(0.0, 3.0))", "T.ane.unary(t2, t3, scale=2.0, bias=1.0)",
            "T.ane.unary(t3, t4, bias=-5.0, square=True)", "T.ane.bypass(t4, t5)", "T.ane.store(t5, out)",
        ]


@case
class UnaryTiled(AneCase):
    """Each tile is a load, a planar pass and a store into its window of the output."""

    path: Path = ROOT / "scheduled" / "unary_tiled.py"
    runs: bool = True

    def inputs(self):
        return (small((1, 64, 128, 128), 5, -7, 7),)

    def guard(self, state, problems):
        (x,) = self.inputs()
        assert utils.torch.equal(state.result, x + 1)
        assert issued(state.lowered)[:3] == [
            "T.ane.load(t0, t1)", "T.ane.unary(t1, t2, bias=1.0)", "T.ane.store(t2, t3)"
        ]


@case
class Binary(AneCase):
    path: Path = ROOT / "scheduled" / "binary.py"
    runs: bool = True

    def inputs(self):
        return small((1, 32, 16, 16), 0, -3, 3), small((1, 32, 16, 16), 1, -3, 3)

    def guard(self, state, problems):
        x, y = self.inputs()
        h = (x + y).abs()
        assert utils.torch.equal(state.result, utils.torch.cat((y - x, h + (h - 2), (h * (h - 2) + 1) * 2), dim=1))
        assert issued(state.lowered) == [
            "T.ane.load(y, t0)", "T.ane.load(x, t1)", "T.ane.binary(t0, t1, t2, kind=SUB)", "T.ane.store(t2, t3)",
            "T.ane.binary(t1, t0, t4, kind=ADD)", "T.ane.unary(t4, t5, abs=True)", "T.ane.unary(t5, t6, bias=-2.0)",
            "T.ane.binary(t5, t6, t7, kind=ADD)", "T.ane.store(t7, t8)",
            "T.ane.binary(t5, t6, t9, kind=MUL)", "T.ane.unary(t9, t10, scale=2.0, bias=1.0)", "T.ane.store(t10, t11)",
        ]


@case
class BinarySubnormal(AneCase):
    """Norm, gain, bias and measured affine bits at six W1536 offsets.

    The offsets are (517, 1476), (477, 1284), (746, 165), (497, 768), (499, 1303) and (835, 542).
    """

    path: Path = ROOT / "scheduled" / "binary_subnormal.py"

    bits = (
        (0x3884, 0x0626, 0x0021, 0x039A),
        (0x3C2C, 0x01F4, 0x072F, 0x089D),
        (0xBBE2, 0x8137, 0x8CE2, 0x8C95),
        (0x341A, 0x892F, 0x077F, 0x04D6),
        (0x39CE, 0x8490, 0x85B3, 0x8882),
        (0xA07C, 0x1D3E, 0x184F, 0x1837),
    )

    def inputs(self):
        tensors = utils.torch.zeros((3, 1, 32, 1, 64), dtype=utils.torch.uint16)
        tensors[:, 0, 0, 0, :len(self.bits)] = utils.torch.tensor(self.bits, dtype=utils.torch.uint16).T[:3]
        return tuple(tensors.view(utils.torch.float16))

    def guard(self, state, problems):
        expected = utils.torch.zeros((1, 32, 1, 64), dtype=utils.torch.uint16)
        expected[0, 0, 0, :len(self.bits)] = utils.torch.tensor([sample[-1] for sample in self.bits],
                                                               dtype=utils.torch.uint16)
        assert utils.torch.equal(state.result.view(utils.torch.uint16), expected)


@case
class ReduceVariants(AneCase):
    """The mean is the sum scaled by 1/256; the engine squares each element before it adds."""

    path: Path = ROOT / "scheduled" / "reduce_variants.py"
    runs: bool = True

    def inputs(self):
        return (small((1, 32, 16, 16), 0, -2, 2),)

    def guard(self, state, problems):
        (x,) = self.inputs()
        total = x.float().sum((2, 3), keepdim=True)
        mean = tir.evaluation.f16(total * tir.evaluation.f16(utils.torch.tensor(1 / 256)))
        squares = (x.float() ** 2).sum((2, 3), keepdim=True)
        expected = utils.torch.cat((total, (mean + 1) * 2, squares), dim=1)
        assert utils.torch.equal(state.result, expected.to(utils.torch.float16))
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.reduce(t0, t1, axes=(2, 3), keepdim=True, kind=SUM)", "T.ane.store(t1, t2)",
            "T.ane.reduce(t0, t3, axes=(2, 3), keepdim=True, kind=SUM, scale=0.00390625)",
            "T.ane.unary(t3, t4, scale=2.0, bias=1.0)", "T.ane.store(t4, t5)",
            "T.ane.reduce(t0, t6, axes=(2, 3), keepdim=True, kind=SUM, square=True)", "T.ane.store(t6, t7)",
        ]


@case
class ReduceRows(AneCase):
    """Random sums over four rows of 64, of deviation 1/4 to 54 by channel.

    The result stays within 2**-10 of the magnitudes for the sum and 2**-8 relative for the
    root mean square; some units of 32 squares exceed the fp16 range and stay finite.
    """

    path: Path = ROOT / "scheduled" / "reduce_rows.py"
    runs: bool = True

    def inputs(self):
        generator = utils.torch.Generator().manual_seed(51)
        spread = 2.0 ** (utils.torch.arange(32).reshape(1, 32, 1, 1) / 4 - 2)
        return ((utils.torch.randn((1, 32, 4, 64), generator=generator) * spread).to(utils.torch.float16),)

    def guard(self, state, problems):
        x = self.inputs()[0].double()
        result = state.result.double()
        total = x.sum((2, 3), keepdim=True)
        norm = (x * x).mean((2, 3), keepdim=True).rsqrt()
        assert ((result[:, :32] - total).abs() <= 2**-10 * x.abs().sum((2, 3), keepdim=True)).all()
        assert ((result[:, 32:] - norm).abs() <= 2**-8 * norm).all()
        assert issued(state.lowered) == [
            "T.ane.load(x, t0)", "T.ane.reduce(t0, t1, axes=(2, 3), keepdim=True, kind=SUM)", "T.ane.store(t1, t2)",
            "T.ane.reduce(t0, t3, axes=(2, 3), keepdim=True, kind=SUM, square=True, scale=0.00390625, post=RSQRT)",
            "T.ane.store(t3, t4)",
        ]


@case
class Core(AneCase):
    path: Path = ROOT / "scheduled" / "core.py"
    finalize_refusal: str = "has no lowering for Copy"


def grid(shape, modulus, offset):
    """An f16 tensor of *shape* whose entries cycle through *modulus* integers from *offset*."""
    count = utils.torch.tensor(shape).prod().item()
    return (utils.torch.arange(count) % modulus + offset).reshape(shape).to(utils.torch.float16)


class OpCase(AneCase):
    """One module of a fixture under ``ops/``; ``expected`` is the torch value of its result."""

    def expected(self):
        """The value the entry must return, or None for a case that is refused."""
        return None

    def guard(self, state, problems):
        if self.expected() is not None:
            assert utils.torch.equal(state.result, self.expected().to(utils.torch.float16))


VALUES = ROOT / "ops" / "values.py"
REFUSED = ROOT / "ops" / "refused.py"
UNPLANNED = ROOT / "ops" / "unplanned.py"


@case
class UnaryOrder(OpCase):
    """The last input makes ``x + 1`` an fp16 tie, rounded before the square."""

    path: Path = VALUES
    name: str | None = "UnaryOrder"

    def inputs(self):
        return (utils.torch.tensor([-4, -3, -2, -1, 0, 1, 2, 2**-11]).reshape(1, 1, 1, 8).to(utils.torch.float16),)

    def expected(self):
        return utils.torch.tensor([9, 4, 1, 0, 1, 4, 9, 1 + 2**-9]).reshape(1, 1, 1, 8)


@case
class MaxPoolCeil(OpCase):
    path: Path = VALUES
    name: str | None = "MaxPoolCeil"

    def inputs(self):
        return (grid((1, 2, 5, 6), 11, -5),)

    def expected(self):
        (x,) = self.inputs()
        return utils.F.max_pool2d(x.float(), 3, 2, ceil_mode=True)


@case
class AveragePoolInside(OpCase):
    """Each window sum is multiplied by the fp16 reciprocal of the cells it has inside the map."""

    path: Path = VALUES
    name: str | None = "AveragePoolInside"

    def inputs(self):
        return (grid((1, 2, 5, 6), 11, -5),)

    def expected(self):
        (x,) = self.inputs()
        return inside_average(x, 3, 2, 1)


@case
class ReduceDropped(OpCase):
    path: Path = VALUES
    name: str | None = "ReduceDropped"

    def inputs(self):
        return (grid((1, 2, 3, 4), 5, 1),)

    def expected(self):
        (x,) = self.inputs()
        return x.sum((2, 3))


@case
class ReduceNorm(OpCase):
    """The engine's reciprocal square root is within 1.5 units in the last place of the exact."""

    path: Path = VALUES
    name: str | None = "ReduceNorm"

    def inputs(self):
        return (grid((1, 2, 3, 4), 5, 1),)

    def guard(self, state, problems):
        (x,) = self.inputs()
        exact = (x.double() ** 2).sum((1, 3), keepdim=True).rsqrt()
        assert ((state.result.double() - exact).abs() <= 1.5 * 2.0 ** (exact.log2().floor() - 10)).all()


@case
class ConvStridedGrouped(OpCase):
    path: Path = VALUES
    name: str | None = "ConvStridedGrouped"
    refusal: str = r"stride \(2,2\) is outside the decoded convolution forms"


@case
class MatrixBias(OpCase):
    path: Path = VALUES
    name: str | None = "MatrixBias"

    def inputs(self):
        return grid((8, 16), 9, -4), grid((16, 5), 7, -3), grid((5,), 4, -1)

    def expected(self):
        a, w, b = (value.float() for value in self.inputs())
        return a @ w + b


@case
class Gapped(OpCase):
    path: Path = REFUSED
    name: str | None = "Gapped"
    refusal: str = "src: could not satisfy"


@case
class Unloaded(OpCase):
    path: Path = REFUSED
    name: str | None = "Unloaded"
    refusal: str = "src: gmem does not match smem"


@case
class ClampReversed(OpCase):
    path: Path = REFUSED
    name: str | None = "ClampReversed"
    refusal: str = "clamp_low <= clamp_high"


@case
class KeepdimWidth(OpCase):
    path: Path = REFUSED
    name: str | None = "KeepdimWidth"
    refusal: str = "keepdim: could not satisfy"


@case
class WeightOnChip(OpCase):
    path: Path = REFUSED
    name: str | None = "WeightOnChip"
    refusal: str = "weight: smem does not match gmem"


@case
class WrongResultShape(OpCase):
    path: Path = REFUSED
    name: str | None = "WrongResultShape"
    refusal: str = "differs from the pooled shape"


@case
class GroupsUneven(OpCase):
    path: Path = REFUSED
    name: str | None = "GroupsUneven"
    refusal: str = "groups 3 must divide the input channels 4"


@case
class StoreLoaded(OpCase):
    path: Path = UNPLANNED
    name: str | None = "StoreLoaded"
    emit_refusal: str = "T.ane.store: its source must be the result of a computation"


@case
class StoreRead(OpCase):
    path: Path = UNPLANNED
    name: str | None = "StoreRead"
    emit_refusal: str = "T.ane.store: its source is read again after being written out"


@case
class Unstored(OpCase):
    path: Path = UNPLANNED
    name: str | None = "Unstored"
    emit_refusal: str = "the output must be written by T.ane.store"


@case
class StoredTwice(OpCase):
    path: Path = UNPLANNED
    name: str | None = "StoredTwice"
    emit_refusal: str = "an L2 tensor is written out once"


@case
class LaneOverflow(OpCase):
    path: Path = UNPLANNED
    name: str | None = "LaneOverflow"
    emit_refusal: str = "coefficient lane of 73728 bytes above 65536 is not decoded yet"


@case
class WindowUnwritten(OpCase):
    path: Path = UNPLANNED
    name: str | None = "WindowUnwritten"
    emit_refusal: str = "an L2 source written in channel windows is read before every window"


@case
class WindowStored(OpCase):
    path: Path = UNPLANNED
    name: str | None = "WindowStored"
    emit_refusal: str = "an L2 tensor written in channel windows is not written out"


@case
class WindowOfRows(OpCase):
    path: Path = UNPLANNED
    name: str | None = "WindowOfRows"
    emit_refusal: str = "an L2 result other than a channel window of a one-row map is not decoded yet"


@case
class PassesUnbiased(OpCase):
    path: Path = UNPLANNED
    name: str | None = "PassesUnbiased"
    emit_refusal: str = "coefficients of more than one pass without a bias are not decoded yet"


@case
class Copied(OpCase):
    path: Path = UNPLANNED
    name: str | None = "Copied"
    finalize_refusal: str = "needs a copy; store the update into the window instead"


@case
class PaletteCost(AneCase):
    path: Path = SCHEDULED / "conv_palette_cost.py"
    emit_refusal: str = "src: channel stride 32 bytes must be a multiple of 64"

    def inputs(self):
        torch = utils.torch
        x = torch.arange(256, dtype=torch.float16).reshape(1, 16, 1, 16) / 256
        weights = torch.eye(16, dtype=torch.float16).reshape(16, 16, 1, 1)
        return x, weights, weights, weights

    def guard(self, state, problems):
        assert utils.torch.equal(state.result, self.inputs()[0])
        result = analysis.analyze(
            *analysis.check_program(state.module, state.module.entry_function(), topology="engine"),
            analysis=("memory", "compute-cost", "performance"), topology="engine",
        )
        region = expr.get_metadata(result.function, analysis.RegionMemoryMetadata)
        assert {life.value.expr.name: life.bytes for life in region.lifetimes
                if life.persistent and isinstance(life.value.expr, expr.Var) and life.value.expr.is_const} == {
            "w4": 128, "w6": 192, "w8": 256,
        }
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
                assert timeline.end_ns - timeline.start_ns == (3301 if isinstance(op, tir.Load) else 3302)
            if isinstance(op, tir.Store):
                assert work.other_ops.of("ane_td") is None
                assert moved.traffic.storage.of("gmem").total.write == 512
        assert seen == {4: 128, 6: 192, 8: 256}


@case
class Streamed(AneCase):
    path: Path = SCHEDULED / "conv_streamed.py"

    def constants(self):
        rng = np.random.default_rng(0)
        palette = (np.sort(rng.standard_normal(64)) / np.sqrt(1280)).astype("<f2")
        weights = palette[rng.integers(0, 64, (5120, 1280, 1, 1))]
        bias = (rng.standard_normal(5120) * 0.02).astype("<f2")
        return {"w": weights.tobytes(), "b": bias.tobytes()}


class SparseCase(AneCase):
    def constants(self):
        rng = np.random.default_rng(33)
        pattern = rng.integers(0, 64, (640, 64, 1, 3), dtype=np.uint8)
        palette = (np.arange(-32, 32) / 256).astype("<f2")
        biases = (rng.integers(-16, 16, 640) / 256).astype("<f2")
        weights = {"w": palette[pattern[:32, :32]].tobytes()}
        if self.name in ("PaletteBias", "PaletteGelu"):
            weights["b"] = biases[:32].tobytes()
        return weights


class SplitSparseCase(AneCase):
    def constants(self):
        output, channel, tap = np.indices((64, 32, 3))
        values = (channel + tap) % 31 + 1
        values = np.where(output < 32, values, -values)
        values = np.where((output + channel) % 5 < output % 5, 0, values)
        weights = (values / 256).astype("<f2").reshape(64, 32, 1, 3)
        bias = (np.arange(-32, 32) / 256).astype("<f2")
        return {"w": weights.tobytes(), "b": bias.tobytes()}


class PaletteWindowCase(AneCase):
    def constants(self):
        bits = int(self.name[-1])
        generator = utils.torch.Generator().manual_seed(60 + bits)
        capacity = 1 << bits
        shapes = {"w1": (5120, 1280, 1, 1), "b1": (5120,), "w2": (1280, 5120, 1, 1), "b2": (1280,)}
        return {
            name: (utils.torch.randint(-capacity // 2, capacity // 2, shape, generator=generator)
                   .to(utils.torch.float16) / 4096).numpy().tobytes()
            for name, shape in shapes.items()
        }


SPARSE = SCHEDULED / "sparse_stride2.py"
MULTISLOT = SCHEDULED / "multislot.py"
PALETTE = SCHEDULED / "ffn_palette_windows.py"
NAMED = (
    *(SparseCase(SPARSE, name) for name in
      ("Fp16Stride", "Fp16Padded", "PalettePadded", "PaletteBias", "PaletteGelu")),
    PaletteWindowCase(PALETTE, "Palette6"),
    PaletteWindowCase(PALETTE, "Palette8"),
    *(AneCase(MULTISLOT, name) for name in
      ("OneInOneOut", "TwoInOneOut", "ThreeInThreeOut", "FourInOneOut", "SevenBytes")),
    AneCase(MULTISLOT, "MissingStore", emit_refusal="each output must be written by T.ane.store"),
    *(AneCase(MULTISLOT, name, emit_refusal="needs a NUL terminator in the 8-byte buffer reference")
      for name in ("EightBytes", "NineBytes")),
)
IMAGES = {
    "scheduled/binary": "4b486a0ea19b8ff0e813d4e2b8cd23c57752fdf88e9f52261c816337f0e0da65",
    "scheduled/binary_subnormal": "abf8416b20468ea35d2a6360b3e3601765d6f1f7cf4f3ab7fa97955c04032594",
    "scheduled/chain": "c94a5db3ba9eee6755e1e6f93e07833585ccb9a94a7fdabc6bd04b0e07c20d56",
    "scheduled/conv_split": "4b892931f17ff12b4415155de68ec9112d2b33b96ff57d3d1096ae0d4e15fe05",
    "scheduled/conv_streamed": "bf9fa4104fd9a850b85937c2adfdcb7ab6d40e2c17d59465ec9ca04101b31521",
    "scheduled/conv_tables": "2bb323bf3ab789b1670f4a1987c5f10403e78a0cadacd8beb00de3717377818b",
    "scheduled/conv_variants": "996e9a2e1ebff5bc5eb06706540e2374ab940c246c6945706caf76ce61b26bfc",
    "scheduled/conv_wide": "5fbda42ece840355b6e394bf11a500a30ca6fe49f14cd6b06fedc571f154cb65",
    "scheduled/ffn": "1895c9caffd4cc18def062d68bbdd9df2e72aca76010760f4d1c86e1de3f2de6",
    "scheduled/ffn_palette_windows.Palette6": "560e15afbd0bc539f15eb77fc7c1beb82accdcee0adb8ca80f65ecb8b875dc60",
    "scheduled/ffn_palette_windows.Palette8": "135e3f0d4131aa1dcc9299606056ed0a38500a375bb7dcb8793c4ff98eefb786",
    "scheduled/ffn_tile": "1403bdf658acb2e8e31ac0169a46f8e3a6b84ff7ae36104cb17e1892d09eb7a4",
    "scheduled/ffn_tile_palette": "c6f98c0946c4ad8dc3031092a3aba4142ad5eadd9f7daef48620de44c8735007",
    "scheduled/layer_norm": "38dcf6f1d5b5f51f0c81b2933830d72c4ae055d7f64e133207c3311175586aef",
    "scheduled/layer_norm_wide": "2af7668d31309ca48b1b799b0d480752c2d4e03cdfff6ad0951741a500e3fef5",
    "scheduled/matmul": "77cf662a86dae9923940f4f044bea84e93925a127d8355b12301a512685f6247",
    "scheduled/matmul_tiled": "19af0869e923f90989b58e3c05014f2fc5a151d7e68be4a13203ca0274175457",
    "scheduled/mixed_chain": "77727ba9052492f4634b89821dccca4bef81af50ea81f40590b2a6d1381d132f",
    "scheduled/multislot.FourInOneOut": "407e7c3a88d80a6713d1edc92e76688d820f5ea701849a086645372e8ba0e74a",
    "scheduled/multislot.OneInOneOut": "04b7113c72775c244ce56d8d655fae466e643390ee191576bfe09579ea40ff1b",
    "scheduled/multislot.SevenBytes": "c50878683d2ef6f666529fb29b1052dd07bd181326516c0899b7e3fcd90d6985",
    "scheduled/multislot.ThreeInThreeOut": "c1306d90d394adac7c24630b7de7a8097e1e6aeb53dbc35164dbfe7a9ee4d1bb",
    "scheduled/multislot.TwoInOneOut": "a8f89bb397fb8fafd172b35c15fd628f01a7d1a7613e6f0b8b82cca66138dfc3",
    "scheduled/pool": "4e852695698d625262579ecccd488576f0ffb81cef98f86455d831ec23196ab4",
    "scheduled/pool_variants": "2b11c8b368adb58ed43f6979a06bad36fd5627afd2463a4eab957e37ff656958",
    "scheduled/reduce_rows": "f593b13da77afbb18386c64846dbeb9fc7047f888be6d50b957b9b9084ad0d91",
    "scheduled/reduce_variants": "aa0d082c725d3fd6bf521543864209f3aabf3175fd4d71b9a93e337e230af35d",
    "scheduled/sparse_stride2.Fp16Padded": "793fd191abadec31c526df095c4bb6e6d82243fc5fb7808ff2b4b4e15332d86a",
    "scheduled/sparse_stride2.Fp16Stride": "8a7eac599a757472ad9dc7676ece7ef18c080974107e29ce7c2ea9d58006d16a",
    "scheduled/sparse_stride2.PaletteBias": "2a32b9c40bf1622201a3c55675be362aa34632631857a4ab256dbb1e63ba389a",
    "scheduled/sparse_stride2.PaletteGelu": "f75dd42b7417f4bcf7961a79141dccefbc72e9f7544d02dfedb85938bf3f3459",
    "scheduled/sparse_stride2.PalettePadded": "d5da17109a006c2ec38adcc517ca03d0320abb4d0e4806e1a80ceee58012d610",
    "scheduled/transpose_hwc": "d8b3d4f035302248fb8283d4f795e0b52032f0fb06e4fc1c8ab2fd4e52be55a6",
    "scheduled/unary": "15d9dfd2f7545740d24dda4639c7e160a98df224c6de7cd4dc765335241b7369",
    "scheduled/unary_tiled": "d9b733a63f17f3ff0304f7dfa348b25c2110cd174ec4295e254b36985575ee97",
}
NAMED_PATHS = {item.path for item in NAMED}
_CASES = (
    *(item for item in cases(ROOT / "hir", SCHEDULED, case_type=AneCase) if item.path not in NAMED_PATHS),
    *NAMED,
    *special(OpCase),
)
CASES = tuple(
    replace(item, image=IMAGES[item.id])
    if item.path.parent == SCHEDULED and not (item.refusal or item.finalize_refusal or item.emit_refusal)
    else item
    for item in _CASES
)
STAGES = {"hir": _hir, "scheduled": _scheduled, "ops": _scheduled}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_schedule_case(case: AneCase) -> None:
    problems = Problems(case)
    STAGES[case.path.parent.name](case, problems)
    problems.dump()


SDK_CASES = (SplitSparseCase(SPARSE, "SplitPaletteGelu"), *(
    item for item in CASES
    if item.path.stem in ("conv_streamed", "conv_tables", "ffn_tile_palette", "sparse_stride2",
                          "ffn_palette_windows", "conv_variants")
))


@pytest.mark.parametrize("case", SDK_CASES, ids=lambda case: case.id)
def test_sdk_image_fixture(case: AneCase, tmp_path: Path) -> None:
    """The portable SDK and the pinned offline assembly agree on canonical images."""
    compiler = shutil.which("c++")
    assert compiler is not None, "the ANE coefficient fixture requires a C++17 compiler"
    module = case.load()
    checked = analysis.check_program(module, module.entry_function())
    fn = _finalize(case, checked).entry_function()
    ctx = ane_tir.build_context(fn, defer_sparse=True)
    image = ane_codegen.assemble_image(fn, ctx)
    skeleton = image.to_bytes(skeleton=True)
    constants = case.constants()
    if constants is None:
        patterns = np.array([0x8000, 0, 0x3C00, 0xBC00, 0x7E01, 0x0001, 0x4400, 0xC800], dtype="<u2")
        constants = {
            param.name: np.resize(patterns, np.prod(param.type.shape)).tobytes()
            for param in fn.params if param.is_const
        }
    inputs = dict.fromkeys(
        item.constant.name for weight, bias, *_ in ctx.coefficients
        for item in (weight, bias) if item is not None
    )
    weights = []
    for name in inputs:
        path = tmp_path / name
        path.write_bytes(constants[name])
        weights.append(path)
    prefix = tmp_path / "prefix.hwx"
    prefix.write_bytes(skeleton[:hwx.coefficient_offset(skeleton)])
    expected = tmp_path / "expected.hwx"
    expected.write_bytes(ane_codegen.function_image(fn, constants).to_bytes())
    definitions, pointer = plan.emit("fixture", ctx, image, skeleton)
    fixture = tmp_path / "fixture.cpp"
    fixture.write_text((ROOT / "packing.cpp").read_text() + "\n" + definitions
                       + f"int main(int argc, char **argv) {{ return run_fixture(*({pointer}), argc, argv); }}\n")
    sdk = Path(ane_codegen.__file__).parent
    binary = tmp_path / "fixture"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", sdk / "include", fixture,
                    sdk / "coefficients.cpp", "-o", binary], check=True, capture_output=True, text=True)
    result = subprocess.run([binary, prefix, expected, *weights], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
