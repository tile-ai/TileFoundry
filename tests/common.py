"""Program operations shared by program tests and unit tests."""

import json
import re
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import fields, is_dataclass
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import isl
import torch

import tilefoundry
from tilefoundry import analysis, cli, codegen, inspection, passes, runtime, target, verifier
from tilefoundry.interfaces import evaluator, valuation
from tilefoundry.ir import core, dim, expr, types
from tilefoundry.ir.hir import sharding, tensor
from tilefoundry.passes import transforms
from tilefoundry.passes.transforms import differentiate
from tilefoundry.schedule import finalize

verify = verifier.verify_module


def as_script(module: core.Module, *others: core.Module, **options) -> str:
    """Print one module or a tuple of modules through the inspection API."""
    return inspection.as_script((module, *others) if others else module, **options)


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
    with TemporaryDirectory() as directory:
        path = Path(directory) / "roundtrip.py"
        path.write_text(printed)
        rebuilt = cli.load_authored_ir(f"{path}:{module.name}")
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
) -> None:
    """The backward's gradients equal autograd's through the evaluator, for ones (D36).

    *dims* binds each open dimension to the extent its inputs are drawn at.
    """
    if (forward is None) != (backward is None):
        raise ValueError("gradients requires both forward and backward, or neither")
    wrt = tuple(wrt.split(",")) if isinstance(wrt, str) else wrt
    dims = {} if dims is None else dims
    if forward is None:
        forward, backward = differentiate.differentiate(module, wrt=wrt)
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


def _analysis_lines(value, path=""):
    """Render preorder container keys/lengths and leaf values at their full paths."""
    if isinstance(value, dict) and value:
        return f"{path or '$'} keys = {json.dumps(sorted(value))}\n" + "".join(
            _analysis_lines(
                value[key],
                (f"{path}." if path else "") + key
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                else f"{path}[{json.dumps(key)}]",
            )
            for key in sorted(value)
        )
    if isinstance(value, list) and value:
        return f"{path or '$'} length = {len(value)}\n" + "".join(
            _analysis_lines(item, f"{path}[{index}]") for index, item in enumerate(value)
        )
    return f"{path} = {json.dumps(value)}\n"


def analyze(
    module: core.Module,
    dims: Mapping[str, int] | None = None,
    topology: str | None = None,
    cli_source: str | None = None,
    details: str | None = None,
    units: str | None = None,
) -> str:
    """Check analysis contracts, optionally compare the CLI, and print the report."""
    if details not in (None, "scopes"):
        raise ValueError("details must be scopes")
    families = ("compute-cost", "memory", "roofline", "performance")
    checked = analysis.check_program(module, module.entry_function(), dims=dims, topology=topology)
    result = analysis.analyze(*checked, analysis=families, topology=topology)
    assert result.module is checked[0]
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
    if details is not None or units is not None:
        report["details"] = _analysis_details(result, context, units)
    return _analysis_lines(report)


__all__ = [
    "analyze",
    "annotated",
    "as_script",
    "draw_inputs",
    "emit",
    "execute",
    "gradients",
    "lower",
    "roundtrip",
    "verify",
]
