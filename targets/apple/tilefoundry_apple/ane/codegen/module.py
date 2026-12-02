"""Represent one ANE device translation unit and its C entry points."""

import json
import shutil
from collections.abc import Mapping
from importlib.resources import files

from tilefoundry import codegen, target, utils
from tilefoundry.ir import core, expr
from tilefoundry_apple.ane import isa, runtime
from tilefoundry_apple.ane import target as ane_target
from tilefoundry_apple.ane.codegen.tir.ne import conv
from tilefoundry_apple.ane.isa import row_rules
from tilefoundry_apple.ane.isa.serialize import TEXT_CONST_RELOCATION

from . import hwx, program, tir

PREAMBLE = '#include "tilefoundry/runtime/ane/launcher.h"'
LAUNCHER = "ane_launcher.cpp"
tvm_ffi = utils.LazyModule("tvm_ffi")


@codegen.register(ane_target.Target, codegen.Role.CALLEE, core.PrimFunction)
def called_as(
    fn: core.PrimFunction, symbol: str, unit_ids: tuple[codegen.UnitIdSignature, ...]
) -> codegen.CallableSignature:
    """Name the ANE entry and retain the logical input and output lists."""
    if unit_ids:
        raise ValueError(f"{fn.name}: ANE unit ids is not decoded yet")
    return codegen.CallableSignature(
        name=symbol,
        params=tuple(
            codegen.tensor_signature_of(param)
            for param in fn.params
            if not getattr(param, "is_const", False)
        ),
        output_count=fn.output_count,
    )


def function_image(
    fn: core.PrimFunction, constants: Mapping[str, bytes] | None = None
) -> hwx.Image:
    """Assemble an entry with supplied weights and biases, or zeros for its compiled skeleton.

    Each DMA base pair is flagged with the I/O segment of the buffer its task moves;
    the segments hold the outputs, then the inputs.
    """
    ctx = tir.build_context(fn, constants)
    io = tuple(
        hwx.TensorBinding(param.name, ctx.binding_desc(param))
        for param in fn.params
        if not getattr(param, "is_const", False) and param not in ctx.scratch_planes
    )
    outputs = fn.output_count
    if not 0 < outputs <= len(io):
        raise ValueError(f"{fn.name}: output count {outputs} does not fit {len(io)} parameters")
    split = len(io) - outputs
    if split > 4 or outputs > 3 or len(io) > 6:
        raise ValueError(f"{fn.name}: more than four inputs, three outputs or six I/O slots is not decoded yet")
    if ctx.whole_row:
        io = tuple(sorted(io[:split], key=lambda item: item.name)) + tuple(sorted(io[split:], key=lambda item: item.name))
        segments = sorted(binding.name for binding in io)
    else:
        segments = [binding.name for binding in (*io[split:], *io[:split])]
    kernel_flags = dict.fromkeys(isa.COEFFICIENT_RELOCATIONS.keys() & isa.RELOCATION_SLOTS.keys(),
                                 isa.io_relocation(len(io)))
    flags = [kernel_flags | {register: isa.io_relocation(segments.index(tensor.name))
                            for register, tensor in moved.items()} for moved in ctx.transfers]
    for index, register in ctx.text_sources.items():
        flags[index][register] = TEXT_CONST_RELOCATION
    for index, registers in ctx.scratch_slots.items():
        flags[index].update(dict.fromkeys(registers, row_rules.SCRATCH_RELOCATION))
    stream = program.to_program(ctx.passes, flags, spatial_window=ctx.position_window,
                                headers=ctx.task_headers, interleaved=ctx.interleaved_sources,
                                merged_source_masks=ctx.merged_source_masks)
    relocs = tuple(
        hwx.Reloc(word, ctx.transfers[index][register].name)
        for word, (index, register, _) in hwx.base_slots(stream).items()
        if register not in isa.COEFFICIENT_RELOCATIONS
        and register not in ctx.scratch_slots.get(index, ())
        and register != ctx.text_sources.get(index)
        and not (ctx.position_windows and register == isa.TileDMASrc.tile_dma_src2_base_addr_lo.addr)
    )

    coefficients = []
    for (window, bias, _, _, _, _), layout in ctx.coefficients.items():
        if layout.whole_row:
            if constants is None:
                raise ValueError("whole-row projection requires the original palette and six-bit indices")
            codebook, indices = constants[window.constant.name]
            start = window.offset // (layout.shape[1] * row_rules.row_desc().element_bytes)
            biases = b"" if bias is None else constants[bias.constant.name]
            coefficients.append(hwx.coefficients.PaletteWindow(layout, codebook, indices, biases, start))
            continue
        coefficients.append(hwx.Coefficient(
            layout,
            ctx.constant_bytes(window, layout.lanes * layout.lane_bytes),
            b"" if bias is None else ctx.constant_bytes(bias, layout.lanes * layout.bias_bytes),
        ))
    consumers = {
        index: tuple(ctx.coefficients).index(key) for key, index in ctx.weight_uses
    }
    # A chained sparse image carries six shared records and fourteen per task.
    record_count = 14 * len(stream.tds) + 6 if ctx.chained_sparse else hwx.records.DEFAULT_RECORD_COUNT
    if ctx.packed_spatial is not None:
        record_count = ctx.packed_spatial.record_count
    scratch_bytes = 0
    if ctx.whole_row:
        record_count = row_rules.RECORD_COUNT
        scratch_bytes = row_rules.ROW.scratch_planes * row_rules.row_desc().storage_bytes
    return hwx.Image(
        stream,
        io,
        relocs,
        output_count=outputs,
        record_count=record_count,
        coefficients=tuple(coefficients),
        coefficient_relocs=hwx.coefficient_relocations(stream, consumers),
        text_constants=bytes(ctx.text_constants),
        packed_spatial=ctx.packed_spatial,
        scratch_bytes=scratch_bytes,
        whole_row=ctx.whole_row,
    )


def byte_rows(image: bytes) -> str:
    """Render the bytes of one constant array."""
    return "\n".join(
        "  " + ", ".join(f"0x{byte:02x}" for byte in image[off : off + 16]) + ","
        for off in range(0, len(image), 16)
    )


def tensor_row(desc: isa.TensorDesc, host_shape: tuple[int, ...]) -> str:
    """Render one initializer compatible with the launcher header."""
    shape = ", ".join(map(str, desc.shape))
    strides = ", ".join(map(str, desc.strides))
    host = ", ".join(map(str, host_shape))
    return (
        f"  {{{json.dumps(desc.dtype)}, {{{shape}}}, {{{strides}}}, {desc.storage_bytes}, "
        f"{len(host_shape)}, {{{host}}}}},"
    )


def emit_function(
    fn: core.PrimFunction, sig: codegen.CallableSignature, entry_name: str,
    *, image: hwx.Image | None = None,
) -> codegen.LinkableFunction:
    """Export a validated image, with weight writers for a mutable skeleton."""
    bound = image is not None
    image = image if bound else function_image(fn)
    payload = image.to_bytes()
    symbol = sig.name
    fills: dict[expr.Var, list[tuple[hwx.CoefficientLayout, int, bool]]] = {}
    if not bound:
        ctx = tir.build_context(fn)
        for (window, bias, _, _, _, _), layout in ctx.coefficients.items():
            fills.setdefault(window.constant, []).append((layout, window.offset, False))
            if bias is not None:
                fills.setdefault(bias.constant, []).append((layout, bias.offset, True))
    writers, weights = [], []
    for index, (constant, blocks) in enumerate(fills.items()):
        writer = f"{symbol}_weight_{index}"
        writers.append(conv.weight_writer(writer, constant, blocks))
        weights.append(f"  {{{json.dumps(constant.name)}, {writer}}},")
    offset, size = hwx.coefficient_range(payload) if weights or image.whole_row else (0, 0)
    if offset and any(payload[offset + size:]):
        raise ValueError("expected only zero padding after the final coefficient section")
    params = ", ".join(f"DLTensor *arg_{index}" for index in range(len(sig.params)))
    declaration = f"void {symbol}(int64_t token, {params})"
    inputs = ", ".join(f"arg_{index}" for index in range(sig.input_count)) or "nullptr"
    outputs = ", ".join(f"arg_{index}" for index in range(sig.input_count, len(sig.params)))
    validation = "\n".join(
        f"  if (!ane_check_tensor(arg_{index}, {symbol}_io[{index}].host_shape, {symbol}_io[{index}].ndim, 16, false))\n"
        f'    TVM_FFI_THROW(ValueError) << "{entry_name}: {param.name} must be a CPU fp16 '
        f'tensor of shape {tuple(param.type.shape)} with nonnegative strides and bounded offsets";'
        for index, param in enumerate(sig.params)
    )
    rows = "\n".join(
        tensor_row(binding.desc, tuple(expr.static_dim_value(n) for n in param.type.shape))
        for binding, param in zip(image.io, sig.params)
    )
    definition = (
        f"static const uint8_t {symbol}_image[] = {{\n{byte_rows(payload)}\n}};\n"
        f"static const TensorDesc {symbol}_io[] = {{\n{rows}\n}};\n"
        + "\n".join(writers)
        + (
            f"static const AneWeight {symbol}_weights[] = {{\n" + "\n".join(weights) + "\n};\n"
            if weights
            else ""
        )
        + f"static const AneEntry {symbol}_entry = {{\n"
        f"  {symbol}_image, sizeof({symbol}_image), {offset},\n"
        f"  {symbol}_io, {len(image.io) - image.output_count}, {image.output_count},\n"
        + (f"  {symbol}_weights, {len(weights)}, {size}\n" if weights else f"  nullptr, 0, {size}\n")
        + f"}};\n{declaration} {{\n"
        f"{validation}\n"
        f"  DLTensor *inputs[] = {{{inputs}}};\n"
        f"  DLTensor *outputs[] = {{{outputs}}};\n"
        f"  ane_token_launch(token, inputs, {sig.input_count}, outputs, {sig.output_count});\n}}\n"
        f"TVM_FFI_STATIC_INIT_BLOCK() {{\n"
        f'  ane_register("{entry_name}", &{symbol}_entry,\n'
        f'    tvm::ffi::Function::FromTyped({symbol}, "{entry_name}"));\n}}\n'
    )
    return codegen.LinkableFunction(fn.name, declaration + ";", definition)


@target.bind(ane_target.Target, codegen.LinkableModule)
class AneLinkableModule(codegen.LinkableModule):
    """The C++ translation unit for an ANE target group."""

    @classmethod
    def create(cls, tgt, owner, functions, ctx) -> "AneLinkableModule":
        """Emit all function images and launcher entry points in group order."""
        if ctx.codegen_context is not None and ctx.codegen_context.options.emit != "full":
            raise ValueError("ANE codegen requires full emission of lowered TIR")
        entries = []
        for fn in functions:
            if not isinstance(fn, core.PrimFunction) or fn.target != tgt:
                raise ValueError(f"{fn.name}: expected a lowered ANE function")
            sig = ctx.signature_of(fn)
            if sig.leading or sig.trailing:
                raise ValueError(f"{fn.name}: ANE launch geometry is not decoded yet")
            if ctx.codegen_context is not None:
                entry_name = ctx.codegen_context.symbols.by_function[id(fn)].export_name
            else:
                entry_name = runtime.entry_name(owner, fn)
            entries.append(emit_function(fn, sig, entry_name))
        if not entries:
            raise ValueError("ANE codegen requires at least one function")
        return cls(target="ane", language="cpp", preamble=PREAMBLE, functions=tuple(entries))

    def link(self, project: "CMakeProject") -> None:
        """Add the source, launcher headers, and Darwin link options."""
        if shutil.which("clang++") is None:
            raise RuntimeError("ANE link: 'clang++' not on PATH")
        super().link(project)
        project.include(files(__package__).joinpath("include"))
        if LAUNCHER not in project.sources:
            project.add_source(LAUNCHER, files(runtime).joinpath("launcher.cpp").read_text())
        project.append(
            'if(NOT APPLE OR NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")\n'
            '  message(FATAL_ERROR "ANE linking requires clang++ on macOS")\n'
            "endif()\n"
            'set_target_properties(${PROJECT_NAME} PROPERTIES SUFFIX ".so")\n'
            'target_link_libraries(${PROJECT_NAME} PRIVATE "-framework CoreFoundation"\n'
            '  "-framework IOSurface" "-framework Security" objc)\n'
            f"target_link_libraries(${{PROJECT_NAME}} PRIVATE {json.dumps(tvm_ffi.libinfo.find_libtvm_ffi())})\n"
        )


@target.bind(ane_target.Target, codegen.LinkedModule)
class AneLinkedModule(codegen.LinkedModule):
    """A linked ANE artifact produced by the shared CMake project."""

    @classmethod
    def create(cls, tgt, project, functions) -> "AneLinkedModule":
        """Let the shared project build the target contributions."""
        linked = project.build(functions)
        return cls(linked.library_path, linked.source, linked.functions)


__all__ = ["AneLinkableModule", "AneLinkedModule", "function_image"]
