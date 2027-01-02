"""Program operations shared by program tests and unit tests."""

import ast
import difflib
import functools
import json
import os
import re
import shlex
from collections import Counter
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import fields, is_dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import tilefoundry
from tests import _program_cache
from tilefoundry import analysis, cli, codegen, inspection, passes, runtime
from tilefoundry.interfaces import autodiff, evaluator, typeinfer, valuation
from tilefoundry.ir import core, dim, expr, types, utils
from tilefoundry.ir.hir import sharding
from tilefoundry.passes import transforms
from tilefoundry.passes.transforms import differentiate as autodiff_pass
from tilefoundry.schedule import finalize
from tilefoundry.target import cpu


def _infer_module(module: core.Module) -> None:
    """Run type inference for every function in the selected Module tree."""
    for ctx in valuation.collect_functions(module).values():
        fn = ctx.function
        typeinfer.inference_type(
            fn, typeinfer.TypeInferContext(module=ctx.module, function=fn, target=ctx.target, topologies=ctx.topologies)
        )


def _program_scope(runs):
    """Snapshot work only when a Program can reuse a source with the same bindings."""
    requests = Counter()
    for run in runs:
        for command in run.split("|"):
            words = shlex.split(command)
            if words[0] == "not":
                words = words[1:]
            if words[0] not in ("build", "emit", "execute") and not (
                words[0] == "roundtrip" and "--prepare" in words
            ):
                continue
            options = tuple(sorted(
                (word, words[index + 1]) for index, word in enumerate(words[:-1])
                if word == "--dim"
            ))
            requests[words[1], options] += 1
    return _program_cache.scope() if any(count > 1 for count in requests.values()) else nullcontext()


def as_script(module: core.Module, *others: core.Module, **options) -> str:
    """Print one module or a tuple of modules through the inspection API."""
    return inspection.as_script((module, *others) if others else module, **options)


def _lower_for_build(module: core.Module, dims: Mapping[str, int] | None = None) -> core.Module:
    """Prepare the in-memory IR consumed by compilation and structural round-trip checks."""
    def prepare():
        if isinstance(module.entry_function(), core.PrimFunction):
            authored = module
            if dims is not None:
                authored, _ = valuation.instantiate(module, module.entry_function(), dims)
            return passes.default_pipeline(authored).run(authored)
        checked = analysis.check_program(module, module.entry_function(), dims=dims)
        lowering = module.resolve_target().resolve(transforms.ConvertHIRToTIR, passes.Options())
        return finalize(analysis.analyze(*checked, analysis=lowering.analyses))

    def key():
        bindings = None if dims is None else tuple(sorted(dims.items()))
        return inspection.as_script(module), module.entry, bindings

    return _program_cache.reuse(key, prepare)


def emit(
    module: core.Module, dims: Mapping[str, int] | None = None, *, contracts: bool = False,
) -> str:
    """Join generated device and host sources in build order."""
    lowered = _reload(_lower_for_build(module, dims))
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


def _compile(module, dims=None):
    return tilefoundry.build(_reload(_lower_for_build(module, dims)))


def build(module: core.Module, dims: Mapping[str, int] | None = None) -> None:
    """Compile lowered code after printing and reloading it, without execution."""
    _compile(module, dims)


def image_sha256(module: core.Module) -> str:
    """Fingerprint the complete ANE image including deterministic coefficients."""
    from tilefoundry_apple.ane.codegen import module as ane_codegen

    if not isinstance(module.entry_function(), core.PrimFunction):
        module = _lower_for_build(module)
    entry = module.entry_function()
    generator = _const_generator("cpu", seed=0)
    coefficients = {
        param.name: _draw_value(param.type, generator, "cpu").reshape(-1).view(torch.uint8).numpy().tobytes()
        for param in entry.params if param.is_const
    }
    image = ane_codegen.function_image(entry, coefficients or None)
    return sha256(image.to_bytes()).hexdigest() + "\n"


def dot(module: core.Module, *, viewer: bool = False) -> str:
    """Render the entry DOT or the interactive viewer's DOT graph."""
    if viewer:
        from tilefoundry.inspection import viewer as graph_viewer

        return graph_viewer.Builder(module, collapsed=set()).build().source
    return inspection.hir_function_to_dot(module.entry_function())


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


def _draw_value(declared, generator, device):
    dtype = evaluator.to_torch_dtype(declared.dtype)
    if isinstance(declared.dtype, expr.PaletteDType):
        return runtime.draw_tensor(declared, generator, device)
    low, high = (-4, 5) if dtype.is_floating_point else (0, 2 if dtype == torch.bool else 8)
    return torch.randint(low, high, tuple(declared.shape), generator=generator, device=device).to(dtype)


def _draw_parameter(declared, generator, device):
    values = _draw_value(declared, generator, device)
    shape = tuple(declared.shape)
    layout = declared.layout
    if (
        isinstance(layout, types.Layout)
        and isinstance(layout.shape, tuple)
        and isinstance(layout.strides, tuple)
        and len(layout.shape) == len(layout.strides) == len(shape)
        and all(isinstance(value, int) for value in (*layout.shape, *layout.strides))
    ):
        buffer = _poisoned((types.cosize(layout),), values.dtype, device)
        view = buffer.as_strided(shape, layout.strides)
        view.copy_(values)
        return view
    return values


def _const_generator(device, seed):
    """Use an independent stream for entry weights and reserve seed 1 for children."""
    weight_seed = (seed + 2) % (1 << 64)
    return torch.Generator(device=device).manual_seed(0 if weight_seed == 1 else weight_seed)


def draw_inputs(
    module: core.Module,
    seed: int = 0,
    device: str = "cuda",
    dims: Mapping[str, int] | None = None,
) -> tuple:
    """Draw all entry parameters in order, preserving flat layouts and poisoning gaps."""
    function = module.entry_function()
    if isinstance(function, core.Function):
        valuation.residual_dims(function, valuation.Context(module, function))
    generator = torch.Generator(device=device).manual_seed(seed)
    weight_generator = _const_generator(device, seed)
    return tuple(
        _draw_parameter(dim.substitute_dims(param.type, dims or {}),
                        weight_generator if param.is_const else generator, device)
        for param in function.params
    )


def _weight_types(module, prefix=""):
    for name, type_ in module.weights.items():
        yield prefix + name, type_
    for name, slot in module.children.items():
        if isinstance(slot, tuple):
            for index, child in enumerate(slot):
                yield from _weight_types(child, f"{prefix}{name}.{index}.")
        else:
            yield from _weight_types(slot, f"{prefix}{name}.")


def _draw_other_weights(module, device, entry_names, dims):
    generator = torch.Generator(device=device).manual_seed(1)
    return {
        name: _draw_value(dim.substitute_dims(type_, dims or {}), generator, device)
        for name, type_ in _weight_types(module)
        if name not in entry_names
    }


def _evaluated(module, args, weights):
    bound = dict(weights)
    activations = []
    for param, value in zip(module.entry_function().params, args, strict=True):
        if param.is_const:
            bound[param.name] = value
        else:
            activations.append(value)
    return evaluator.evaluate(module.load(runtime.DictResource(bound)), *activations)


def _names_cards(declared):
    shard = types.shard_layout_of(declared.layout)
    return shard is not None and "gpu" in utils.topology_names(shard.mesh)


def _card_part(declared, whole):
    """The part of the tensor *whole* that this card holds, by the type *declared*."""
    if not _names_cards(declared):
        return whole
    return tilefoundry.ShardTensor(declared, whole).to_local(runtime.placement_from_env()).clone()


def _wait_for_cards():
    torch.cuda.synchronize()
    torch.distributed.barrier()


def _mapped(declared, part, handles):
    """A ShardTensor that holds a copy of *part* in memory that every card maps.

    The mapping lives as long as its handle, which goes into *handles*. When *declared*
    states no distance on a mesh axis of the cards, the ShardTensor states none.
    """
    from torch.distributed import _symmetric_memory
    from torch.distributed.tensor import DeviceMesh, DTensor, Replicate, Shard

    if not _names_cards(declared):
        return part
    shard = types.shard_layout_of(declared.layout)
    _symmetric_memory.set_backend("NCCL")
    memory = _symmetric_memory.empty(*part.shape, dtype=part.dtype, device=part.device)
    handle = _symmetric_memory.rendezvous(memory, torch.distributed.group.WORLD)
    handles.append(handle)
    distance = (handle.buffer_ptrs[1] - handle.buffer_ptrs[0]) // memory.element_size()
    held = handle.get_buffer(torch.distributed.get_rank(), memory.shape, memory.dtype)
    held.copy_(part)
    cards = types.flatten(utils.topology_mesh(shard.mesh, "gpu").layout)
    held_axes = [axis for axis, (topology, _) in enumerate(utils.axis_keys(shard.mesh)) if topology == "gpu"]
    axes = [types.split_target_axes(shard, declared.shape)[axis] for axis in held_axes]
    stated = utils.split_strides(declared)
    strides = tuple(
        distance * step if isinstance(stated.get(axis), expr.DimVar) else 0
        for axis, step in zip(held_axes, cards.strides)
    )
    return tilefoundry.ShardTensor.from_dtensor(
        DTensor.from_local(
            held,
            DeviceMesh("cuda", torch.arange(types.size(cards)).view(cards.shape)),
            [Replicate() if axis is None else Shard(axis) for axis in axes],
        ),
        strides=strides,
    )


def _on_cards(module, inputs, build):
    """Run the entry on every card, each on its parts, and copy what it wrote back into them."""
    entry = build()
    entry.load(runtime.DictResource({}), placement=runtime.placement_from_env())
    params = module.entry_function().params
    handles = []
    held = [_mapped(param.type, value, handles) for param, value in zip(params, inputs, strict=True)]
    local = [value.to_local(entry.placement) if isinstance(value, tilefoundry.ShardTensor) else value for value in held]

    def run(*args):
        for value, given in zip(local, args, strict=True):
            value.copy_(given)
        _wait_for_cards()
        entry(*held)
        _wait_for_cards()
        for value, given in zip(local, args, strict=True):
            given.copy_(value)

    run.handles = handles
    return run


def _compiled_candidate(module, inputs, build):
    if "LOCAL_RANK" in os.environ:
        return _on_cards(module, inputs, build)
    compiled = build()
    trailing = tuple(
        _poisoned(tuple(param.type.shape), evaluator.to_torch_dtype(param.type.dtype), "cuda")
        for param in compiled.type.params[len(inputs):]
    )
    return lambda *args: compiled(*args, *trailing)


def _compare(module, reference, prepare, *, device, dims, writes=None, rtol=0, atol=0, copies=1, launches=1):
    if dims is not None:
        if isinstance(module.entry_function(), core.Function):
            module, _ = valuation.instantiate(module, module.entry_function(), dims)
        reference, _ = valuation.instantiate(reference, reference.entry_function(), dims)
    inputs = draw_inputs(module, device=device, dims=dims)
    params = module.entry_function().params
    names = [param.name for param in params]
    weights = _draw_other_weights(module, device, {param.name for param in params if param.is_const}, dims)
    written = tuple(names.index(name) for name in writes.split(",")) if writes else ()
    if written:
        reference_inputs = tuple(inputs[names.index(param.name)] for param in reference.entry_function().params)
        used = {param.name for param in reference.entry_function().params}
        for index in written:
            if names[index] not in used:
                inputs[index].fill_(float("nan") if inputs[index].dtype.is_floating_point else -1)
    else:
        reference_inputs = inputs
        if len(reference.entry_function().params) > len(inputs):
            reference_inputs = (*inputs, *weights.values())
    originals = tuple(value.clone() for value in inputs)
    expected = _evaluated(reference, reference_inputs, weights)

    def snapshot(value):
        return tuple(snapshot(item) for item in value) if isinstance(value, tuple) else value.to(device).clone()

    expected = snapshot(expected)
    if "LOCAL_RANK" in os.environ:
        if not written:
            raise ValueError("a program on several cards compares written parameters")
        inputs = tuple(_card_part(param.type, value) for param, value in zip(params, inputs, strict=True))
        originals = tuple(value.clone() for value in inputs)
        values = expected if isinstance(expected, tuple) else (expected,)
        values = tuple(_card_part(params[at].type, value) for at, value in zip(written, values, strict=True))
        expected = values if isinstance(expected, tuple) else values[0]
    rtol, atol = float(rtol), float(atol)
    predicate = runtime.AllClose(rtol=rtol, atol=atol) if rtol or atol else runtime.Equal()
    runs = []
    for ordinal in range(1, copies + 1):
        try:
            runs.append(prepare(module, inputs, weights))
        except Exception as error:
            if copies > 1:
                raise AssertionError(f"copy {ordinal}/{copies} compilation: {error}") from error
            raise
    runs *= launches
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
                expect={
                    path: (predicate if value.dtype.is_floating_point else runtime.Equal(),)
                    for path, value in runtime.flatten_outputs(expected)
                },
            )
            assert report.passed, report
            for index, (value, original) in enumerate(zip(inputs, originals, strict=True)):
                if index not in written:
                    torch.testing.assert_close(value, original, rtol=0, atol=0)
        except Exception as error:
            if len(runs) > 1:
                raise AssertionError(f"launch {ordinal}/{len(runs)}: {error}") from error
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
    launches: int = 1,
) -> None:
    """Compile and compare returns or named written parameters; preserve other inputs.

    The module is built *copies* times. Each build runs *launches* times, on the same inputs.
    A ``prim_func`` entry that reads dimensions at run time, given no *dims*, is built once
    and compared at their lower, middle and upper bounds.
    """
    copies = int(copies)
    launches = int(launches)
    if copies < 1 or launches < 1:
        raise ValueError("copies and launches must be at least 1")
    if writes and reference is None:
        raise ValueError("written parameters require an explicit reference")
    sizes = {}
    entry = module.entry_function()
    if dims is None and isinstance(entry, core.PrimFunction):
        sizes = dim.vars_by_name(tuple(param.type for param in entry.params), strides=False)
    build = functools.partial(_compile, module)
    chosen = (dims,)
    if sizes:
        build = functools.cache(build)
        chosen = tuple(
            {name: pick(var) for name, var in sizes.items()}
            for pick in (lambda var: var.lo, lambda var: (var.lo + var.hi) // 2, lambda var: var.hi)
        )
    for values in chosen:
        _compare(
            module, module if reference is None else reference,
            lambda held, inputs, _: _compiled_candidate(held, inputs, build),
            device="cuda", dims=values, writes=writes, rtol=rtol, atol=atol, copies=copies, launches=launches,
        )


def evaluate(
    module: core.Module,
    reference: core.Module,
    *,
    rtol: float = 0,
    atol: float = 0,
    dims: Mapping[str, int] | None = None,
) -> None:
    """Compare two explicit HIR programs through the CPU evaluator, preserving inputs."""
    _compare(
        module, reference,
        lambda held, _, weights: lambda *args: _evaluated(held, args, weights),
        device="cpu", dims=dims, rtol=rtol, atol=atol,
    )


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


def _difference(a, b, path: str, seen=None, bindings=None) -> str | None:
    """Compare the binding structure while allowing renames of local Vars."""
    if a is b and not isinstance(a, expr.Var):
        return None
    if seen is None:
        seen = {}
        bindings = ({}, {})
    pair = (id(a), id(b))
    if pair in seen:
        return None
    seen[pair] = (a, b)
    if type(a) is not type(b):
        return path
    if isinstance(a, expr.Var):
        left, right = bindings
        if left.setdefault(id(a), id(b)) != id(b) or right.setdefault(id(b), id(a)) != id(a):
            return path
        if a.is_const != b.is_const:
            return path
        pairs = [(".type", a.type, b.type)]
    elif isinstance(a, types.TensorType):
        a_layout = None if a.layout is None else types.normalize_layout(a.layout)
        b_layout = None if b.layout is None else types.normalize_layout(b.layout)
        pairs = [
            (".shape", a.shape, b.shape), (".dtype", a.dtype, b.dtype),
            (".storage", a.storage, b.storage), (".layout", a_layout, b_layout),
        ]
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
        if isinstance(a, (core.Function, core.PrimFunction)) and (
            tuple(param.name for param in a.params) != tuple(param.name for param in b.params)
        ):
            return path + ".params"
        pairs = [
            (f".{field.name}", getattr(a, field.name), getattr(b, field.name))
            for field in fields(a)
            if field.compare
            and not (isinstance(a, core.Function) and field.name == "return_annotation")
        ]
    else:
        return None if a == b else path
    for step, x, y in pairs:
        if (found := _difference(x, y, path + step, seen, bindings)) is not None:
            return found
    return None


def _require_call_spans(contexts):
    for ctx in contexts.values():
        if isinstance(ctx.function, core.Function):
            for node in core.collect_exprs(ctx.function.body):
                if isinstance(node, expr.Call):
                    assert expr.get_metadata(node, expr.SourceSpanMetadata) is not None


def roundtrip(module: core.Module, *others: core.Module, prepare: str | None = None) -> str:
    """Require a print fixed point and structural equality, optionally after lowering."""
    modules = (module, *others)
    for item in modules:
        _infer_module(item)
    if prepare not in (None, "lower"):
        raise ValueError("prepare must be lower")
    if prepare == "lower":
        modules = tuple(_lower_for_build(item) for item in modules)
    printed = as_script(*modules)
    if len(modules) == 1:
        rebuilt = (_reload(modules[0], printed=printed),)
    else:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reload.py"
            path.write_text(printed)
            namespace, _ = cli.load_namespace(str(path))
            rebuilt = tuple(cli.select_ir(namespace, item.name) for item in modules)
    reprinted = as_script(*rebuilt)
    if reprinted != printed:
        difference = difflib.unified_diff(printed.splitlines(), reprinted.splitlines())
        changed = "\n".join(line for _, line in zip(range(20), difference))
        raise AssertionError(f"roundtrip changed the printed program\n{changed}")
    for item, loaded in zip(modules, rebuilt, strict=True):
        before = valuation.collect_functions(item)
        after = valuation.collect_functions(loaded)
        _require_call_spans(after)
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


__all__ = [
    "as_script",
    "build",
    "canonical",
    "dot",
    "draw_inputs",
    "emit",
    "evaluate",
    "execute",
    "gradients",
    "image_sha256",
    "json_facts",
    "roundtrip",
]
