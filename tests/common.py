"""Program operations shared by program tests and unit tests."""

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import tilefoundry
from tilefoundry import analysis, cli, codegen, inspection, passes, runtime
from tilefoundry.interfaces import evaluator, valuation
from tilefoundry.ir import core, expr, types
from tilefoundry.passes import transforms
from tilefoundry.schedule import finalize

as_script = inspection.as_script


def lower(module: core.Module, dims: Mapping[str, int] | None = None) -> core.Module:
    """Lower HIR using target analyses, or prepare authored TIR with the default pipeline."""
    if isinstance(module.entry_function(), core.PrimFunction):
        if dims is not None:
            module, _ = valuation.instantiate(module, module.entry_function(), dims)
        return passes.default_pipeline(module).run(module)
    checked = analysis.check_program(module, module.entry_function(), dims=dims)
    lowering = module.resolve_target().resolve(transforms.ConvertHIRToTIR, passes.Options())
    return finalize(analysis.analyze(*checked, analysis=lowering.analyses))


def emit(module: core.Module, dims: Mapping[str, int] | None = None) -> str:
    """Join generated device and host sources in build order."""
    return "\n".join(part.source for part in codegen.build_module(lower(module, dims)))


def _poisoned(shape, dtype, device):
    return torch.full(shape, float("nan") if dtype.is_floating_point else -1, dtype=dtype, device=device)


def draw_inputs(module: core.Module, seed: int = 0, device: str = "cuda") -> tuple:
    """Draw exact small values, preserving flat integer layouts and poisoning their gaps."""
    function = module.entry_function()
    valuation.residual_dims(function, valuation.Context(module, function))
    generator = torch.Generator(device=device).manual_seed(seed)
    inputs = []
    for param in function.params:
        if param.is_const:
            continue
        declared = param.type
        shape = tuple(declared.shape)
        dtype = evaluator.to_torch_dtype(declared.dtype)
        if isinstance(declared.dtype, expr.PaletteDType):
            values = runtime.draw_tensor(declared, generator, device)
        else:
            low, high = (-4, 5) if dtype.is_floating_point else (0, 2 if dtype == torch.bool else 8)
            values = torch.randint(low, high, shape, generator=generator, device=device).to(dtype)
        layout = declared.layout
        if (
            isinstance(layout, types.Layout)
            and isinstance(layout.shape, tuple)
            and isinstance(layout.strides, tuple)
            and len(layout.shape) == len(layout.strides) == len(shape)
            and all(isinstance(value, int) for value in (*layout.shape, *layout.strides))
        ):
            buffer = _poisoned((types.cosize(layout),), dtype, device)
            view = buffer.as_strided(shape, layout.strides)
            view.copy_(values)
            values = view
        inputs.append(values)
    return tuple(inputs)


def execute(
    module: core.Module,
    reference: core.Module | None = None,
    dims: Mapping[str, int] | None = None,
) -> None:
    """Compile and compare every output exactly with the evaluator, preserving inputs."""
    if any(param.is_const for param in module.entry_function().params):
        raise ValueError("execute does not support const parameters")
    if dims is not None:
        module, _ = valuation.instantiate(module, module.entry_function(), dims)
        if reference is not None:
            reference, _ = valuation.instantiate(reference, reference.entry_function(), dims)
    compiled = tilefoundry.build(lower(module))
    inputs = draw_inputs(module)
    originals = tuple(value.clone() for value in inputs)
    scratch = tuple(
        _poisoned(tuple(param.type.shape), evaluator.to_torch_dtype(param.type.dtype), "cuda")
        for param in compiled.type.input_params[len(inputs):]
    )
    expected = evaluator.evaluate(module if reference is None else reference, *inputs)
    report = runtime.check(
        lambda *args: compiled(*args, *scratch),
        lambda *_: expected,
        inputs,
        expect={path: (runtime.Equal(),) for path, _ in runtime.flatten_outputs(expected)},
    )
    assert report.passed, report
    for value, original in zip(inputs, originals, strict=True):
        torch.testing.assert_close(value, original, rtol=0, atol=0)


class _BodyTypes(core.StmtExprVisitor):
    def visit_expr(self, node, ctx):
        super().visit_expr(node, ctx)
        ctx.append(node.type)


def _body_types(function):
    if isinstance(function, core.PrimFunction):
        found = []
        _BodyTypes().visit(function.body, found)
        return found
    return [node.type for node in core.collect_exprs(function.body)]


def roundtrip(module: core.Module) -> str:
    """Require a print fixed point and preserve every function's parameter and body types."""
    printed = inspection.as_script(module)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "roundtrip.py"
        path.write_text(printed)
        rebuilt = cli.load_authored_ir(f"{path}:{module.name}")
    assert inspection.as_script(rebuilt) == printed
    before, after = (valuation.collect_functions(value) for value in (module, rebuilt))
    assert before.keys() == after.keys()
    for ref in before:
        original, restored = before[ref].function, after[ref].function
        functions = (original, *original.variants), (restored, *restored.variants)
        for left, right in zip(*functions, strict=True):
            assert [param.type for param in left.params] == [param.type for param in right.params], str(ref)
            assert _body_types(left) == _body_types(right), str(ref)
    return printed


__all__ = ["as_script", "draw_inputs", "emit", "execute", "lower", "roundtrip"]
