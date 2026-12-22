"""Write Launch statements in CPU host entries."""

from tilefoundry import target
from tilefoundry.codegen import emitter, registry, scalar_expr
from tilefoundry.ir import core, expr, tir
from tilefoundry.target import cpu


def extent(node, ctx) -> str:
    value = expr.static_dim_value(node)
    if value is not None:
        return scalar_expr.integer_literal(value)
    if not isinstance(node, (core.ShapeOf, expr.Call, expr.Constant)):
        raise ValueError(f"emit_host_module: unsupported launch-extent node {type(node).__name__}")
    return f"static_cast<int>({ctx.scalar(node)})"


def static_smem(value) -> int:
    """The dynamic shared-memory size, which the host states as a constant.

    Host index-expr codegen covers grid and block extents only; a shared-memory
    size that is decided at run time has nowhere to be decided.
    """
    static = expr.static_dim_value(value)
    if static is None:
        raise ValueError(
            "emit_host_module: dynamic_smem must be a static int/Constant; a "
            f"dynamic shared-memory size expression is not supported, got "
            f"{type(value).__name__}"
        )
    return static


def reject_unsupported_config(cfg: tir.launch.Launch) -> None:
    if cfg.cluster is not None:
        raise NotImplementedError("emit_host_module: launch `cluster` is not supported yet")
    if cfg.stream is not None:
        raise NotImplementedError("emit_host_module: launch `stream` is not supported yet")
    if cfg.attrs.entries:
        raise NotImplementedError("emit_host_module: launch `attrs` are not supported yet")


def storage_check_line(name: str, storage, callee_target) -> str:
    """Refuse a tensor that is not where the parameter's storage says it is."""
    if storage == expr.StorageKind.HOST:
        device_type = "kDLCPU"
    elif storage == expr.StorageKind.GMEM:
        if callee_target.torch_device_type() != "cuda":
            raise target.UnsupportedCapabilityError(f"{target.summary(callee_target)}: no host launch")
        device_type = "kDLCUDA"
    else:
        raise ValueError(
            f"emit_host_module: parameter {name!r} storage {storage!r} cannot "
            f"be a host ABI tensor argument (kernel-internal storage or unset)"
        )
    return (
        f"if ({name}.device().device_type != {device_type}) "
        f'throw std::runtime_error("tilefoundry: argument {name!r} must be a '
        f'{device_type} tensor");'
    )


@registry.register(cpu.Target, tir.launch.Launch)
def emit_launch(node: core.Evaluate, ctx) -> None:
    callee = ctx.launches.get(id(node))
    if callee is None:
        raise KeyError("codegen: Launch was not resolved by the root context")

    reject_unsupported_config(node.callable)
    symbol = ctx.declare_launcher(callee)
    forwarded = node.args[7:]
    arguments = [unit_id.name for unit_id in ctx.program.unit_ids]
    callee_target = ctx.program.targets[id(callee)]
    for arg, param in zip(forwarded, ctx.program.symbols.by_function[id(callee)].params, strict=True):
        ctx.emit(storage_check_line(arg.name, param.type.storage, callee_target))
        arguments.append(f"{arg.name}.data_ptr()")
        arguments.extend(f"static_cast<long long>({arg.name}.shape()[{axis}])" for axis in emitter.dynamic_axes(arg))
    arguments.extend((extent(node.args[1], ctx), extent(node.args[4], ctx), str(static_smem(node.callable.dynamic_smem))))
    ctx.emit(f"if (const char* error = {symbol}({', '.join(arguments)})) {{")
    ctx.indent()
    ctx.emit(f'TVM_FFI_THROW(RuntimeError) << "tilefoundry: launch of {callee.name} failed: " << error;')
    ctx.dedent()
    ctx.emit("}")


__all__: list[str] = []
