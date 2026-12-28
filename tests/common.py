"""Program operations shared by program tests and unit tests."""

import ast
import json
import re
import shlex
from collections import Counter
from collections.abc import Mapping
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import fields, is_dataclass
from inspect import signature
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import isl
import torch

import tilefoundry
from tests import _program_cache
from tilefoundry import analysis, cli, codegen, inspection, passes, runtime, target, verifier
from tilefoundry.interfaces import autodiff, evaluator, valuation
from tilefoundry.ir import core, dim, expr, types, utils
from tilefoundry.ir.hir import sharding, tensor
from tilefoundry.passes import transforms
from tilefoundry.passes.transforms import differentiate as autodiff_pass
from tilefoundry.schedule import finalize
from tilefoundry.target import cpu

verify = verifier.verify_module


def _program_scope(runs):
    """Snapshot work only when a Program can reuse a source with the same bindings."""
    requests = Counter()
    loads = Counter()
    for run in runs:
        for command in run.split("|"):
            words = shlex.split(command)
            if words[0] == "not":
                words = words[1:]
            if words[0] in __all__:
                call = signature(globals()[words[0]])
                parameters = tuple(call.parameters.values())
                index, position = 1, 0
                while index < len(words):
                    word = words[index]
                    if word == ">":
                        break
                    if word == "2>&1":
                        index += 1
                    elif word.startswith("--"):
                        parameter = call.parameters.get(word[2:].replace("-", "_"))
                        index += 1 if parameter is not None and parameter.annotation is bool else 2
                    else:
                        parameter = parameters[min(position, len(parameters) - 1)]
                        if parameter.annotation is not str:
                            loads[word] += 1
                        position += 1
                        index += 1
            if words[0] not in ("analyze", "lower", "build", "emit", "execute") and not (
                words[0] == "roundtrip" and "--prepare" in words
            ):
                continue
            options = tuple(sorted(
                (word, words[index + 1]) for index, word in enumerate(words[:-1])
                if word in ("--dim", "--topology")
            ))
            requests[words[1], options] += 1
    repeated_work = any(count > 1 for count in requests.values())
    repeated_load = any(count > 1 for count in loads.values())
    return (
        _program_cache.scope(load_only=not repeated_work)
        if repeated_work or repeated_load else nullcontext()
    )


def _work_key(operation, module, dims=None, *options):
    bindings = None if dims is None else tuple(sorted(dims.items()))
    return operation, inspection.as_script(module), module.entry, bindings, options


def _checked(module, dims=None, topology=None):
    return _program_cache.reuse(
        lambda: _work_key("check", module, dims, topology),
        lambda: analysis.check_program(module, module.entry_function(), dims=dims, topology=topology),
    )


def _analyzed(checked, families, topology=None, *, dims=None):
    def compute():
        result = analysis.analyze(*checked, analysis=families, topology=topology)
        assert result.module is checked[0]
        return result

    return _program_cache.reuse(lambda: _work_key("analyze", checked[0], dims, families, topology), compute)


def as_script(module: core.Module, *others: core.Module, **options) -> str:
    """Print one module or a tuple of modules through the inspection API."""
    return inspection.as_script((module, *others) if others else module, **options)


def lower(
    module: core.Module,
    dims: Mapping[str, int] | None = None,
    *,
    contracts: bool = False,
    details: str | None = None,
) -> core.Module | str:
    """Lower HIR using target analyses, or prepare authored TIR with the default pipeline."""
    queries = {"addresses": _address_details, "slots": _slot_details, "ranges": _range_details}
    query = _detail_query(details, queries)
    if isinstance(module.entry_function(), core.PrimFunction):
        if details is not None:
            raise ValueError("lower details require authored HIR")
        if dims is not None:
            module, _ = valuation.instantiate(module, module.entry_function(), dims)
        return passes.default_pipeline(module).run(module)
    checked = _checked(module, dims)
    if contracts:
        from tests.nvidia.cuda.schedule import _contracts

        result = _contracts.analyzed(module, checked, dims)
    lowering = module.resolve_target().resolve(transforms.ConvertHIRToTIR, passes.Options())
    analyzed = _analyzed(checked, lowering.analyses, dims=dims)
    lowered = (
        finalize(analyzed) if query is not None else _program_cache.reuse(
            lambda: _work_key("lower", analyzed.module, dims, analyzed.analyses, analyzed.topology),
            lambda: finalize(analyzed),
        )
    )
    if contracts:
        _contracts.finalized(lowered, result)
    if query is not None:
        return _fact_lines(query(lowered, analyzed))
    return lowered


def emit(
    module: core.Module, dims: Mapping[str, int] | None = None, *, contracts: bool = False,
) -> str:
    """Join generated device and host sources in build order."""
    lowered = lower(module, dims)
    parts = codegen.build_module(lowered)
    if contracts:
        _linkable_contracts(lowered, parts)
    return "\n".join(part.source for part in parts)


def _linkable_contracts(module, parts):
    def parameter_types(signature):
        inner = signature[signature.index("(") + 1:signature.rindex(")")]
        return [part.strip().rsplit(" ", 1)[0].strip() for part in inner.split(",")]

    refs = {id(ctx.function): ref for ref, ctx in valuation.collect_functions(module).items()}
    for part in parts:
        for function in part.functions:
            authored = function.function
            if not isinstance(authored.target, cpu.Target):
                continue
            assert parameter_types(function.declaration) == parameter_types(function.definition.split("{")[0])
            assert part.source.index(function.declaration) < part.source.index(function.definition)
            assert function.declaration not in part.preamble
            path = refs[id(authored)].qualified_name
            if authored.display_name not in (None, authored.name):
                path = authored.display_name
            assert function.name == f"{module.name}.{path}"
            if authored is module.entry_function():
                assert part.functions[0] is function


def _reload(module, *, printed=None):
    """Reload one printed module, reusing an existing rendering when supplied."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "reload.py"
        path.write_text(inspection.as_script(module) if printed is None else printed)
        return cli.load_authored_ir(f"{path}:{module.name}")


def _compile(module, dims=None, *, reload=False):
    lowered = lower(module, dims)
    if reload:
        lowered = _reload(lowered)
    return tilefoundry.build(lowered)


def build(module: core.Module, dims: Mapping[str, int] | None = None, *, reload: bool = False) -> None:
    """Compile lowered code, optionally after printing and reloading it, without execution."""
    _compile(module, dims, reload=reload)


def canonical(source: str) -> None:
    """Require canonical authored text after the leading directive comment block."""
    path = Path(source.partition(":")[0])
    text = path.read_text()
    lines = text.splitlines(keepends=True)
    while lines and lines[0].startswith("#"):
        lines.pop(0)
    while lines and not lines[0].strip():
        lines.pop(0)
    if ":" in source:
        modules = (cli.load_authored_ir(source),)
    else:
        namespace, _ = cli.load_namespace(source)
        names = []
        for node in ast.parse(text).body:
            if not isinstance(node, ast.ClassDef):
                continue
            for decorator in node.decorator_list:
                callee = decorator.func if isinstance(decorator, ast.Call) else decorator
                if getattr(callee, "id", getattr(callee, "attr", None)) == "module":
                    names.append(node.name)
                    break
        modules = tuple(namespace[name] for name in names if name in namespace)
        if not modules:
            raise ValueError("canonical requires a top-level @module declaration")
    assert inspection.as_script(modules[0] if len(modules) == 1 else modules) == "".join(lines)


def _poisoned(shape, dtype, device):
    return torch.full(shape, float("nan") if dtype.is_floating_point else -1, dtype=dtype, device=device)


def draw_inputs(
    module: core.Module,
    seed: int = 0,
    device: str = "cuda",
    dims: Mapping[str, int] | None = None,
    *,
    normal: bool = False,
) -> tuple:
    """Draw exact small values, preserving flat integer layouts and poisoning their gaps."""
    function = module.entry_function()
    if isinstance(function, core.Function):
        valuation.residual_dims(function, valuation.Context(module, function))
    generator = torch.Generator(device=device).manual_seed(seed)
    inputs = []
    for param in function.params:
        if param.is_const:
            continue
        declared = dim.substitute_dims(param.type, dims or {})
        shape = tuple(declared.shape)
        dtype = evaluator.to_torch_dtype(declared.dtype)
        if isinstance(declared.dtype, expr.PaletteDType):
            values = runtime.draw_tensor(declared, generator, device)
        elif normal and dtype.is_floating_point:
            values = torch.randn(shape, generator=generator, device=device).to(dtype)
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


def _compiled_candidate(module, inputs, *, reload=False):
    compiled = _compile(module, reload=reload)
    trailing = tuple(
        _poisoned(tuple(param.type.shape), evaluator.to_torch_dtype(param.type.dtype), "cuda")
        for param in compiled.type.params[len(inputs):]
    )
    return lambda *args: compiled(*args, *trailing)


def _compare(module, reference, prepare, *, device, dims, writes=None, rtol=0, atol=0, copies=1, normal=False):
    if any(param.is_const for param in module.entry_function().params):
        raise ValueError("comparison does not support const parameters")
    if dims is not None:
        if isinstance(module.entry_function(), core.Function):
            module, _ = valuation.instantiate(module, module.entry_function(), dims)
        reference, _ = valuation.instantiate(reference, reference.entry_function(), dims)
    inputs = draw_inputs(module, device=device, dims=dims, normal=normal)
    names = [param.name for param in module.entry_function().params]
    written = tuple(names.index(name) for name in writes.split(",")) if writes else ()
    if written:
        reference_inputs = tuple(inputs[names.index(param.name)] for param in reference.entry_function().params)
        used = {param.name for param in reference.entry_function().params}
        for index in written:
            if names[index] not in used:
                inputs[index].fill_(float("nan") if inputs[index].dtype.is_floating_point else -1)
    else:
        reference_inputs = inputs
    originals = tuple(value.clone() for value in inputs)
    expected = evaluator.evaluate(reference.load(runtime.DictResource({})), *reference_inputs)

    def snapshot(value):
        return tuple(snapshot(item) for item in value) if isinstance(value, tuple) else value.to(device).clone()

    expected = snapshot(expected)
    rtol, atol = float(rtol), float(atol)
    predicate = runtime.AllClose(rtol=rtol, atol=atol) if rtol or atol else runtime.Equal()
    runs = []
    for ordinal in range(1, copies + 1):
        try:
            runs.append(prepare(module, inputs))
        except Exception as error:
            if copies > 1:
                raise AssertionError(f"copy {ordinal}/{copies} compilation: {error}") from error
            raise
    for ordinal, run in enumerate(runs, 1):
        def candidate(*args):
            actual = run(*args)
            if written:
                values = tuple(args[index] for index in written)
                return values[0] if len(values) == 1 else values
            return actual

        try:
            for value, original in zip(inputs, originals, strict=True):
                value.copy_(original)
            report = runtime.check(
                candidate,
                lambda *_: expected,
                inputs,
                expect={path: (predicate,) for path, _ in runtime.flatten_outputs(expected)},
            )
            assert report.passed, report
            for index, (value, original) in enumerate(zip(inputs, originals, strict=True)):
                if index not in written:
                    torch.testing.assert_close(value, original, rtol=0, atol=0)
        except Exception as error:
            if copies > 1:
                raise AssertionError(f"copy {ordinal}/{copies}: {error}") from error
            raise


def execute(
    module: core.Module,
    reference: core.Module | None = None,
    dims: Mapping[str, int] | None = None,
    *,
    writes: str | None = None,
    rtol: float = 0,
    atol: float = 0,
    copies: int = 1,
    reload: bool = False,
) -> None:
    """Compile and compare returns or named written parameters; preserve other inputs."""
    copies = int(copies)
    if copies < 1:
        raise ValueError("copies must be at least 1")
    if writes and reference is None:
        raise ValueError("written parameters require an explicit reference")
    _compare(
        module, module if reference is None else reference,
        lambda held, inputs: _compiled_candidate(held, inputs, reload=reload),
        device="cuda", dims=dims, writes=writes, rtol=rtol, atol=atol, copies=copies,
    )


def evaluate(
    module: core.Module,
    reference: core.Module,
    *,
    rtol: float = 0,
    atol: float = 0,
    dims: Mapping[str, int] | None = None,
    normal: bool = False,
) -> None:
    """Compare two explicit HIR programs through the CPU evaluator, preserving inputs."""
    _compare(
        module, reference,
        lambda module, _: lambda *args: evaluator.evaluate(module.load(runtime.DictResource({})), *args),
        device="cpu", dims=dims, rtol=rtol, atol=atol, normal=normal,
    )


def differentiate(
    module: core.Module, *, wrt: str, recompute: str = "",
) -> str:
    """Print the API's generated pair for comparison with CLI artifacts."""
    pair = autodiff_pass.differentiate(
        module, wrt=tuple(name.strip() for name in wrt.split(",") if name.strip()),
        recompute=tuple(recompute.split(",")) if recompute else (),
    )
    return inspection.as_script(pair)


def json_facts(source: str, *, key: str | None = None) -> str:
    """Select an RFC 6901 JSON Pointer; print strings raw and other subtrees as facts."""
    value = json.loads(Path(source).read_text())
    if key is not None:
        if key and not key.startswith("/"):
            raise ValueError("key must be an RFC 6901 JSON Pointer")
        for token in key.split("/")[1:]:
            if re.search(r"~(?:[^01]|$)", token):
                raise ValueError(f"invalid JSON Pointer escape in {key!r}")
            token = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                if re.fullmatch(r"0|[1-9][0-9]*", token) is None:
                    raise KeyError(key)
                token = int(token)
            value = value[token]
    return value if key is not None and isinstance(value, str) else _fact_lines(value, "$")


def _difference(a, b, path: str, seen=None) -> str | None:
    """Exclude authored return_annotation (docs/spec/hir.md, Return type)."""
    if a is b:
        return None
    if seen is None:
        seen = set()
    pair = (id(a), id(b))
    if pair in seen:
        return None
    seen.add(pair)
    if type(a) is not type(b):
        return path
    if isinstance(a, expr.Var):
        if a.name != b.name or a.is_const != b.is_const:
            return path
        pairs = [(".type", a.type, b.type)]
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            return path
        pairs = [(f"[{index}]", x, y) for index, (x, y) in enumerate(zip(a, b))]
    elif isinstance(a, expr.Op):
        pairs = [
            (f".{param.name}", getattr(a, param.name, None), getattr(b, param.name, None))
            for param in expr.parameters_of(type(a))
            if param.kind == "attribute"
        ]
    elif is_dataclass(a) and not isinstance(a, type):
        pairs = [
            (f".{field.name}", getattr(a, field.name), getattr(b, field.name))
            for field in fields(a)
            if field.compare
            and not (isinstance(a, core.Function) and field.name == "return_annotation")
        ]
    else:
        return None if a == b else path
    for step, x, y in pairs:
        if (found := _difference(x, y, path + step, seen)) is not None:
            return found
    return None


def _require_call_spans(module):
    for ctx in valuation.collect_functions(module).values():
        if isinstance(ctx.function, core.Function):
            for node in core.collect_exprs(ctx.function.body):
                if isinstance(node, expr.Call):
                    assert expr.get_metadata(node, expr.SourceSpanMetadata) is not None


def roundtrip(module: core.Module, *, prepare: str | None = None) -> str:
    """Require a print fixed point and structural equality, optionally after lowering."""
    _require_call_spans(module)
    if prepare not in (None, "lower"):
        raise ValueError("prepare must be lower")
    if prepare == "lower":
        module = lower(module)
    printed = inspection.as_script(module)
    rebuilt = _reload(module, printed=printed)
    _require_call_spans(rebuilt)
    assert inspection.as_script(rebuilt) == printed
    before, after = (valuation.collect_functions(value) for value in (module, rebuilt))
    assert before.keys() == after.keys()
    for ref in before:
        difference = _difference(before[ref].function, after[ref].function, ref.qualified_name)
        assert difference is None, difference
    return printed


def _gradient_inputs_for(type_: types.Type, generator: torch.Generator):
    if isinstance(type_, types.TupleType):
        return tuple(_gradient_inputs_for(item, generator) for item in type_.fields)
    if isinstance(type_.dtype, expr.FloatDType):
        return torch.randn(tuple(type_.shape), generator=generator) * 0.5 + 0.1
    return torch.randint(0, 3, tuple(type_.shape), generator=generator)


def _gradient_leaves(value):
    if isinstance(value, tuple):
        for item in value:
            yield from _gradient_leaves(item)
    else:
        yield value


def _gradient_detached(value):
    if isinstance(value, tuple):
        return tuple(_gradient_detached(item) for item in value)
    return value.detach() if isinstance(value, torch.Tensor) else value


def _gradient_ones_like(type_: types.Type):
    if isinstance(type_, types.TupleType):
        return tuple(_gradient_ones_like(item) for item in type_.fields)
    return torch.ones(tuple(type_.shape))


def _gradient_is_float(type_: types.Type) -> bool:
    if isinstance(type_, types.TupleType):
        return any(_gradient_is_float(item) for item in type_.fields)
    return isinstance(type_.dtype, expr.FloatDType)


def _gradient_fields(type_: types.Type) -> tuple[types.Type, ...]:
    return type_.fields if isinstance(type_, types.TupleType) else (type_,)


def _gradient_pieces(value) -> tuple:
    """Each unit's own piece of a local view, which the loss sums; a tensor is one piece."""
    if isinstance(value, torch.Tensor) or value.is_global:
        return (value,)
    return tuple(data for _, data in value.tensor)


def gradients(
    module: core.Module,
    forward: core.Module | None = None,
    backward: core.Module | None = None,
    *,
    wrt: str | tuple[str, ...],
    rtol: float = 1e-5,
    atol: float = 1e-6,
    dims: Mapping[str, int] | None = None,
    recompute: str | tuple[str, ...] = (),
    details: bool = False,
) -> str | None:
    """The backward's gradients equal autograd's through the evaluator, for ones (D36).

    *dims* binds each open dimension to the extent its inputs are drawn at.
    """
    if (forward is None) != (backward is None):
        raise ValueError("gradients requires both forward and backward, or neither")
    wrt = tuple(wrt.split(",")) if isinstance(wrt, str) else wrt
    dims = {} if dims is None else dims
    recompute = tuple(recompute.split(",")) if isinstance(recompute, str) else recompute
    if forward is None:
        before = inspection.as_script(module)
        forward, backward = autodiff_pass.differentiate(module, wrt=wrt, recompute=recompute)
        assert inspection.as_script(module) == before, "differentiate changed its input Module"
    params = {param.name: param for param in module.entry_function().params}
    returned = _gradient_fields(backward.entry_function().return_type) if len(wrt) > 1 else (
        backward.entry_function().return_type,
    )
    def tensor_fields(type_):
        if isinstance(type_, types.TupleType):
            for field in type_.fields:
                yield from tensor_fields(field)
        else:
            yield type_
    for name, type_ in zip(wrt, returned, strict=True):
        for got, held in zip(tensor_fields(type_), tensor_fields(params[name].type), strict=True):
            assert got.layout == autodiff.gradient_layout(held.layout), name
    for value in core.collect_exprs(backward.entry_function().body):
        if isinstance(value, expr.Call) and isinstance(value.target, sharding.Reshard):
            source = value.args[0].type
            assert (source.layout, source.storage) != (value.type.layout, value.type.storage)
    rtol, atol = float(rtol), float(atol)
    function = module.entry_function()
    generator = torch.Generator().manual_seed(0)
    inputs = [
        _gradient_inputs_for(dim.substitute_dims(param.type, dims), generator)
        for param in function.params
    ]
    names = [param.name for param in function.params]
    trained = [leaf for name in wrt for leaf in _gradient_leaves(inputs[names.index(name)])]
    for leaf in trained:
        leaf.requires_grad_(True)
    results = evaluator.evaluate(module.load(runtime.DictResource({})), *inputs)
    results = results if isinstance(function.return_type, types.TupleType) else (results,)
    total = sum(
        piece.sum()
        for value, type_ in zip(results, _gradient_fields(function.return_type))
        if _gradient_is_float(type_)
        for piece in _gradient_pieces(value)
    )
    reference = torch.autograd.grad(total, trained, allow_unused=True)
    saved = _gradient_detached(
        evaluator.evaluate(
            forward.load(runtime.DictResource({})), *_gradient_detached(tuple(inputs))
        )[-1]
    )
    returned = dim.substitute_dims(function.return_type, dims)
    gradients = [
        _gradient_ones_like(type_)
        for type_ in _gradient_fields(returned)
        if _gradient_is_float(type_)
    ]
    computed = evaluator.evaluate(backward.load(runtime.DictResource({})), *gradients, saved)
    computed = computed if len(wrt) > 1 else (computed,)
    for want, got in zip(reference, _gradient_leaves(computed), strict=True):
        want = torch.zeros_like(got) if want is None else want
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol)
    if details:
        return _fact_lines(_gradient_details(forward, backward))
    return None


def _gradient_details(forward, backward):
    """Only the saved-value, child-slot, loop and reshard facts used by the corpus."""
    def shape(type_):
        if isinstance(type_, types.TupleType):
            return [shape(field) for field in type_.fields]
        return [value if isinstance(value, int) else str(value) for value in type_.shape]

    saved = autodiff_pass.saved_values(forward)
    for value in saved:
        if stack := re.match(r"stack of ([0-9]+): ", value.origin):
            assert value.type.shape[0] == int(stack[1])
    reshards = []
    for module in core.module_definition_order(backward):
        for function in module.functions:
            for value in core.collect_exprs(function.body) if function.body is not None else ():
                if isinstance(value, expr.Call) and isinstance(value.target, sharding.Reshard):
                    source = types.shard_layout_of(value.args[0].type.layout)
                    if source is not None:
                        destination = tuple(utils.attrs_by_axis(value.type, source.mesh).values())
                        reshards.append(f"{source.attrs!r} -> {destination!r}")
    return {
        "saved": {
            value.name: {
                "shape": shape(value.type),
                "origin": value.origin,
                "buffer": None if value.buffer is None else value.buffer.name,
            }
            for value in saved
        },
        "slots": {
            key: [module.name for module in core.instances(slot)]
            for key, slot in forward.children.items()
        },
        "loops": sum(
            isinstance(value, core.LoopRegion)
            for value in core.collect_exprs(forward.entry_function().body)
        ),
        "reshards": sorted(reshards),
    }


def _assert_reported_contract(report: dict) -> None:
    """Every performance conclusion traces back to what it was derived from.

    The prediction contains each occurrence it timed and is no faster than the
    ideal bound, and a solve that proved nothing says so. One a loop repeats is
    written once, and its last trip still lands inside the prediction that
    contains it. A loop is not an occurrence and carries no timeline of its own.
    """
    records = report["functions"][0]["function_records"]
    summary = records["performance"]
    timeline = summary["timeline"]
    assert 0 <= timeline["start_ns"] <= timeline["end_ns"]
    assert records["memory"]["solver_status"] in ("optimal", "feasible")
    predicted_ns = timeline["end_ns"] - timeline["start_ns"]
    assert predicted_ns % -(-summary["wave"][0] // summary["wave"][1]) == 0
    assert records["roofline"]["ideal_ns"] <= predicted_ns

    timed = 0
    for call in report["functions"][0]["calls"]:
        record = call.get("performance")
        if record is None:
            continue
        timed += 1
        occurrence = record["timeline"]
        start, end = occurrence["start_ns"], occurrence["end_ns"]
        assert timeline["start_ns"] <= start <= end <= timeline["end_ns"], call["value"]
        trips, stride = occurrence["trips"], occurrence["stride_ns"]
        assert trips >= 1, call["value"]
        assert (stride == 0) if trips == 1 else (stride >= end - start), call["value"]
        assert end + (trips - 1) * stride <= timeline["end_ns"], call["value"]
    assert bool(timed) is bool(predicted_ns)
    for loop in report["functions"][0]["loops"]:
        assert "performance" not in loop, loop["value"]

    def nonnegative(value: object) -> None:
        """Every quantity these four families report is a count, so none is below zero.

        Work, moved bytes, memory peaks and a bound are all counts of something that
        happened or has to happen. A negative one is not a small answer but a
        derivation that ran backwards -- a projection dividing what it should have
        multiplied, or a difference taken the wrong way round -- and it would then be
        added into a total that still looks plausible.
        """
        if isinstance(value, dict):
            for item in value.values():
                nonnegative(item)
        elif isinstance(value, list):
            for item in value:
                nonnegative(item)
        elif isinstance(value, (int, float)):
            assert value >= 0, value

    nonnegative(report)
    for lifetime in records["memory"]["lifetimes"]:
        assert 0 <= lifetime["defined_at"] <= lifetime["last_used_at"]
        assert "<buffer " not in lifetime["binding"]


def _assert_internal_contract(
    result: analysis.Result, scopes: tuple[analysis.IterationScope, ...]
) -> None:
    """Each duration matches its priced work and divides the enclosing loop trips.

    A definition-local duration is its own compute-cost record priced at the
    target's rates for the units its definition runs. One a loop repeats is
    written once, so its interval is that many of its own durations.
    """
    contexts = {
        id(ctx.function): ctx for ctx in valuation.collect_functions(result.module).values()
    }
    module_target = result.module.resolve_target()
    throughput = module_target.get_facts(target.ThroughputFacts)
    physical = (
        module_target.get_facts(target.TopologyFacts).topology(result.topology).max_physical_units
    )
    for function, node in (
        (function, node2)
        for function in result.functions
        for node2 in core.collect_exprs(function.body)
    ):
        if (
            not isinstance(node, expr.Call)
            or contexts[id(function)].callee_context(node) is not None
        ):
            continue
        cost = expr.get_metadata(node, analysis.ComputeCostMetadata)
        assert cost is not None
        owner = next(
            scope.snapshot.definition.locations[id(node)]
            for scope in scopes
            if id(node) in scope.snapshot.definition.locations
        )
        active = min(owner.root.active_units(result.topology), physical)
        inflight = analysis.inflight_bytes(node, owner, module_target, throughput.bandwidth_level)
        duration = analysis.local_duration_ns(
            cost,
            throughput,
            module_target.get_facts(
                target.PerformanceServiceFacts, (result.topology, active, inflight)
            ),
            moved=expr.get_metadata(node, analysis.MemoryMetadata),
            topology=result.topology,
            units=min(owner.mesh_units(result.topology), active),
        )
        record = expr.get_metadata(node, analysis.PerformanceMetadata)
        if not duration:
            assert record is None
            continue
        assert record is not None
        span = record.timeline.end_ns - record.timeline.start_ns
        assert span % duration == 0, expr.describe_value(node)
        runs = span // duration
        available = 1
        cursor = owner
        while cursor.parent is not None:
            available *= cursor.trips()
            cursor = cursor.parent
        assert 1 <= runs <= available and available % runs == 0, expr.describe_value(node)
        trips = record.timeline.trips
        assert 1 <= trips <= available and available % trips == 0, expr.describe_value(node)


def _analysis_details(result, contexts, units):
    """The scope, placement and liveness queries exercised by program assertions."""
    coordinates = None
    if units is not None:
        coordinates = tuple(tuple(map(int, unit.split(","))) for unit in units.split(":"))
        if len(coordinates) != 2 or len(coordinates[0]) != len(coordinates[1]):
            raise ValueError("units must name two equally ranked coordinates, e.g. 0,0:1,0")
    names = {
        id(ctx.function): f"{ctx.module.name}.{ctx.function.name}"
        for ctx in valuation.collect_functions(result.module).values()
    }
    found = {}
    for local in contexts:
        function = local.function
        root = analysis.build_scopes(result.module, function, ctx=local)
        scopes = tuple(dict.fromkeys((root, *root.snapshot.definition.locations.values())))
        loops = {
            scope.owner.induction_var.name: scope
            for scope in scopes
            if isinstance(scope.owner, core.LoopRegion)
        }
        calls = [node for node in core.collect_exprs(function.body) if isinstance(node, expr.Call)]
        reshards = {
            expr.binding_name(call): call
            for call in calls
            if isinstance(call.target, sharding.Reshard) and expr.binding_name(call)
        }
        row = {
            "loops": {
                name: {
                    "trips": scope.trips(),
                    "variant": {
                        binding: scope.is_variant(call) for binding, call in reshards.items()
                    },
                }
                for name, scope in loops.items()
            },
            "owners": {},
            "last_used_at": {},
            "writes": {},
        }
        memory = expr.get_metadata(function, analysis.RegionMemoryMetadata)
        owners = local.target.storage_owners
        if memory is not None:
            for lifetime in memory.lifetimes:
                if isinstance(lifetime.value.expr, expr.Var):
                    row["owners"][lifetime.value.expr.name] = {
                        name: sorted(value) if value is not None else None
                        for name, value in analysis.owner_units(lifetime, owners).items()
                    }
        liveness = expr.get_metadata(function, analysis.LivenessMetadata)
        for call in calls:
            if isinstance(call.target, tensor.Reshape) and (binding := expr.binding_name(call)):
                interval = liveness.interval_of(core.SSAValue(call))
                if interval is not None:
                    row["last_used_at"][binding] = interval.last_used_at
        scopes_by_op = {}
        for scope in scopes:
            for path, (call, _) in scope.access.accesses.get("narrow", {}).items():
                if len(path) == 1 and scope.at(path) is scope:
                    scopes_by_op.setdefault(type(call.target).__name__, []).append(scope)
        row["scopes_by_op"] = {
            name: {
                "count": len(op_scopes),
                "has_outer_loop": any(scope.loop_scopes for scope in op_scopes),
            }
            for name, op_scopes in scopes_by_op.items()
        }
        for scope in scopes:
            scope_name = (
                scope.owner.induction_var.name
                if isinstance(scope.owner, core.LoopRegion)
                else function.name
            )
            for call, accesses in scope.access.outputs.get("narrow", {}).values():
                if not isinstance(call.target, (tensor.InsertSlice, tensor.CacheUpdate)):
                    continue
                for access in accesses:
                    binding = expr.binding_name(call) or expr.binding_name(access.target.expr)
                    if binding is None:
                        continue
                    relation, precision = analysis.eliminate_parameters(
                        access.relation, scope, access.target.leaf(), narrow=True
                    )
                    record = {"precision": precision.value}
                    if coordinates is not None:
                        written = relation.project(
                            tuple(loop.owner.induction_var for loop in scope.loop_scopes)
                        ).relation.range()
                        images = []
                        if written.dim(isl.dim_type.PARAM) == len(coordinates[0]):
                            for coordinate in coordinates:
                                image = written
                                for axis, value in enumerate(coordinate):
                                    image = image.fix_si(isl.dim_type.PARAM, axis, value)
                                images.append(image)
                        record["disjoint"] = images[0].is_disjoint(images[1]) if images else None
                    bucket = row["writes"].setdefault(scope_name, {}).setdefault(binding, [])
                    if record not in bucket:
                        bucket.append(record)
        found[names[id(function)]] = row
    return found


def annotated(module: core.Module) -> str:
    """Print analyzed source and require that annotations preserve its plain source."""
    result = analysis.analyze(
        *analysis.check_program(module, module.entry_function()), analysis=("compute-cost", "memory")
    )
    rendered = inspection.render_analysis(result)
    def without_comments(text):
        return "\n".join(line.split("  # ", 1)[0].rstrip() for line in text.splitlines())
    plain = inspection.HirPrinter().render(
        result.function, target=result.module.target, module=result.module
    ).source
    assert without_comments(rendered.annotated) == without_comments(plain)
    return rendered.annotated


def _fact_lines(value, path=""):
    """Render preorder container keys/lengths and leaf values at their full paths."""
    if isinstance(value, dict) and value:
        return f"{path or '$'} keys = {json.dumps(sorted(value))}\n" + "".join(
            _fact_lines(
                value[key],
                (f"{path}." if path else "") + key
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                else f"{path}[{json.dumps(key)}]",
            )
            for key in sorted(value)
        )
    if isinstance(value, list) and value:
        return f"{path or '$'} length = {len(value)}\n" + "".join(
            _fact_lines(item, f"{path}[{index}]") for index, item in enumerate(value)
        )
    return f"{path or '$'} = {json.dumps(value)}\n"


def _detail_query(name, queries):
    if name is None:
        return None
    try:
        return queries[name]
    except KeyError:
        raise ValueError(f"details must be one of {', '.join(sorted(queries))}") from None


def _range_details(lowered, result):
    """Expose each lowered For index's inherited half-open RangeMetadata, or null."""
    class Indices(core.StmtVisitor):
        def __init__(self):
            self.values = []

        def visit_For(self, stmt, ctx=None):
            self.values.append(stmt.induction_var)
            self.generic_visit(stmt, ctx)

    facts = {}
    for ref, context in valuation.collect_functions(lowered).items():
        visitor = Indices()
        visitor.visit(context.function.body)
        if not visitor.values:
            continue
        facts[ref.qualified_name] = {
            name: None if bounds is None else (bounds.lo, bounds.hi)
            for name, index in zip(_unique_labels([value.name for value in visitor.values]), visitor.values, strict=True)
            for bounds in [expr.get_metadata(index, expr.RangeMetadata)]
        }
    return facts


def _address_details(lowered, result):
    from tests.nvidia.cuda.schedule import _addresses

    return _addresses.operand_tiles(lowered, result)


def _slot_details(lowered, result):
    from tests.nvidia.cuda.schedule import _addresses

    return _addresses.physical_slots(lowered, result)


def _schedule_details(result, contexts, units):
    from tests.nvidia.cuda.schedule import _contracts

    return _contracts.details(result)


def _schedule_sync_details(result, contexts, units):
    facts = _schedule_details(result, contexts, units)
    synced = analysis.analyze(result.module, result.function, analysis=("memory", "sync"))
    records = inspection.render_analysis(synced).data["functions"][0]["function_records"]
    return {**facts, "sync_errors": records["sync"]["errors"]}


def _unique_labels(bases):
    """Disambiguate authored fact keys in traversal order without object identities."""
    seen = {}
    for base in bases:
        seen[base] = seen.get(base, 0) + 1
        yield base if seen[base] == 1 else f"{base}_{seen[base]}"


def _allocation_details(result, contexts, units):
    """Accepted aliases and composed address maps from analysis.md's BufferAlias contract."""
    names = {
        id(ctx.function): f"{result.module.name}.{ref.qualified_name}"
        for ref, ctx in valuation.collect_functions(result.module).items()
    }
    facts = {}
    for function in result.functions:
        summary = expr.get_metadata(function, analysis.AllocationSummaryMetadata)
        for node in core.collect_exprs(function.body):
            memory = expr.get_metadata(node, analysis.MemoryMetadata)
            if memory is not None:
                assert all(offset % 16 == 0 for offset in memory.offsets)
        values = list(summary.by_value)
        labels = dict(zip(values, _unique_labels([
            (getattr(value.expr, "name", None) or expr.binding_name(value.expr) or type(value.expr).__name__)
            + (f"[{value.index}]" if isinstance(value.expr.type, types.TupleType) else "")
            for value in values
        ]), strict=True))

        def alias_facts(alias):
            relation = _normalized_relation(alias.relation.relation, alias.relation.values)
            return {
                "target": labels[alias.target],
                "relation": str(relation),
                "is_identity": relation.is_identity(),
            }

        def accepted_aliases(value):
            aliases = {}
            for alias in value.aliases:
                aliases.setdefault(alias.kind.name, []).append(alias_facts(alias))
            return aliases

        facts[names[id(function)]] = {
            labels[value.value]: {
                "aliases": accepted_aliases(value),
                "address_alias": alias_facts(summary.address_alias(value)),
            }
            for value in summary.values
        }
    return facts


def _normalized_relation(relation, values=None):
    """Coalesce maps with stable coordinates and authored parameter names, never object ids."""
    parameters = [
        (getattr(value, "name", None) or expr.binding_name(value)) if value is not None else None
        for index in range(relation.dim(isl.dim_type.PARAM))
        for value in [(values or {}).get(relation.get_dim_name(isl.dim_type.PARAM, index))]
    ]
    for index, name in enumerate(_unique_labels([name or f"p{index}" for index, name in enumerate(parameters)])):
        relation = relation.set_dim_name(isl.dim_type.PARAM, index, name)
    for kind, prefix in ((isl.dim_type.IN, "i"), (isl.dim_type.OUT, "o")):
        for index in range(relation.dim(kind)):
            relation = relation.set_dim_name(kind, index, f"{prefix}{index}")
    return relation.coalesce()


def analyze(
    module: core.Module,
    dims: Mapping[str, int] | None = None,
    topology: str | None = None,
    cli_source: str | None = None,
    details: str | None = None,
    units: str | None = None,
) -> str:
    """Check analysis contracts, optionally compare the CLI, and print the report."""
    query = _detail_query(details, {
        "scopes": _analysis_details,
        "allocations": _allocation_details,
        "schedule": _schedule_details,
        "schedule-sync": _schedule_sync_details,
    })
    families = ("compute-cost", "memory", "roofline", "performance")
    checked = _checked(module, dims, topology)
    result = _analyzed(checked, families, topology, dims=dims)
    rendered = inspection.render_analysis(result)
    report = json.loads(inspection.render_json(rendered.data))
    assert set(report["executed"]) == set(families)
    _assert_reported_contract(report)
    names = [function["function"] for function in report["functions"]]
    callees = [
        call["callee"]
        for function in report["functions"]
        for call in function["calls"]
        if "callee" in call
    ]
    assert all(names.count(callee) == 1 for callee in callees)
    assert set(names) == {names[0], *callees}
    context = analysis.build_context(result.module, result.function, topology=result.topology)
    scopes = tuple(
        scope
        for local in context
        for scope in dict.fromkeys(
            (local.scope, *local.scope.snapshot.definition.locations.values())
        )
    )
    _assert_internal_contract(result, scopes)
    if cli_source is not None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "analysis.json"
            command = [
                "analyze",
                cli_source,
                str(path),
                "--json",
                *(f"--{name}" for name in families),
            ]
            for name, extent in (dims or {}).items():
                command.extend(("--dim", f"{name}={extent}"))
            if topology is not None:
                command.extend(("--topology", topology))
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = cli.main(command)
            assert status == 0, stderr.getvalue()
            assert not stdout.getvalue() and not stderr.getvalue()
            assert json.loads(path.read_text()) == {**report, "source": rendered.annotated}
    memory = report["functions"][0]["function_records"]["memory"]
    over_bound = []
    for peak in memory["peaks"]:
        sizes = [
            lifetime["bytes"]
            for lifetime in memory["lifetimes"]
            if lifetime["memory_level"] == peak["memory_level"]
        ]
        assert peak["peak_bytes"] >= max(sizes, default=0)
        if peak["peak_bytes"] > sum(analysis.aligned(size, 16) for size in sizes):
            over_bound.append(peak["memory_level"])
    report["allocation_over_bound"] = sorted(over_bound)
    if query is not None or units is not None:
        report["details"] = (query or _analysis_details)(result, context, units)
    return _fact_lines(report)


__all__ = [
    "analyze",
    "annotated",
    "as_script",
    "build",
    "canonical",
    "differentiate",
    "draw_inputs",
    "emit",
    "evaluate",
    "execute",
    "gradients",
    "json_facts",
    "lower",
    "roundtrip",
    "verify",
]
