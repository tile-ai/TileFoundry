"""What one ANE entry accumulates while its statements are emitted.

An emitter turns one ``T.ane.*`` call into the hardware primitives of a single
task: read the sources, run the arithmetic, keep the result in L2 or write it
out. A ``T.ane.store`` has no task of its own; the task that produces its source
writes it out. The context keeps the tasks in schedule order and answers what an
emitter cannot read from its own call: where a bound view starts, which engine
produced an L2 source and whether a result is written out.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from tilefoundry import codegen, dispatch
from tilefoundry.ir import expr, types
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.ir import tir

from . import hwx

FULL_PLANE_PATCH = (4, 4)
PATCH_COLUMNS = 16
NEURAL = (tir.Conv, tir.Bypass)
SOURCE = isa.TileDMASrc.tile_dma_src_base_addr_lo.addr
RESULT = isa.TileDMADst.tile_dma_dst_base_addr_lo.addr


@dataclass(frozen=True)
class Window:
    """A constant parameter, or the window of its leading axis that an operand views."""

    constant: expr.Var
    offset: int
    shape: tuple[int, ...]


CoefficientKey = tuple[Window, Window | None, bytes, bool, int]


class UnboundSparseWeightsError(ValueError):
    """This entry needs weight values before its descriptors can be finalized."""


class Context:
    """The tasks of one entry, the GMEM tensors their DMA moves and its bound view addresses."""

    def __init__(self, constants: Mapping[str, bytes] | None = None, *, defer_sparse: bool = False) -> None:
        self.passes: list[list[Mapping[int, int]]] = []
        self.estimated_cycles: dict[int, int] = {}
        self.live_out: dict[int, tuple] = {}
        self.kernel_reuse: dict[int, tuple] = {}
        self.l2_aliases: dict[int, tuple] = {}
        self.transfers: list[Mapping[int, expr.Expr]] = []
        self.addresses: dict[expr.Expr, int] = {}
        self.symbols: dict[expr.Expr, expr.Expr] = {}
        self.coefficients: dict[CoefficientKey, hwx.CoefficientLayout] = {}
        self.weight_uses: list[tuple[CoefficientKey, int]] = []
        self.producers: dict[expr.Expr, list[expr.Call]] = {}
        self.windows: dict[expr.Expr, list[tuple[int, int]]] = {}
        self.stores: dict[expr.Expr, expr.Expr] = {}
        self.views: dict[expr.Expr, tuple[int, ...]] = {}
        self.constants = constants
        self.defer_sparse = defer_sparse

    def window(self, operand: expr.Expr) -> Window:
        """The constant parameter that *operand* is or views, with the view's byte offset."""
        constant = self.symbols.get(operand, operand)
        if not getattr(constant, "is_const", False):
            raise ValueError(
                "convolution weights and biases must be constant parameters or windows of them"
            )
        shape = tuple(expr.static_dim_value(n) for n in operand.type.shape)
        return Window(constant, self.address_of(operand), shape)

    def coefficient_use(
        self,
        weight: expr.Expr,
        lut: bytes = b"",
        bias: expr.Expr | None = None,
        depthwise: bool = False,
        *,
        sparse_height: int = 0,
    ) -> hwx.CoefficientLayout:
        """Plan a constant window's first use, its lanes led by *lut* and *bias*; retain its passes.

        Reuse a block when the window, bias, LUT and group form all agree.
        Split sparse convolutions share their original tensor's palette.
        """
        window = self.window(weight)
        biased = None if bias is None else self.window(bias)
        key = (window, biased, lut, depthwise, sparse_height)
        layout = self.coefficients.get(key)
        if layout is None:
            dtype = weight.type.dtype
            palette_bits = dtype.bit_width if isinstance(dtype, expr.PaletteDType) else 0
            base = sum(item.size for item in self.coefficients.values())
            layout = hwx.CoefficientLayout(
                window.shape, base, lut, bias is not None, depthwise, palette_bits,
                sparse_stride_height=sparse_height,
            )
            _, inputs, kh, kw = layout.shape
            expected = (inputs * kh * kw, kh * kw, kw, 1)
            if not tir.layout.strided(weight.type, expected):
                raise ValueError("convolution coefficients require contiguous OIHW weights")
            if bias is not None and not tir.layout.strided(bias.type, (1,)):
                raise ValueError("convolution biases require contiguous vectors")
            if sparse_height:
                layout = self.size_sparse_lanes(layout, window, biased)
            self.coefficients[key] = layout
        self.weight_uses.append((key, len(self.passes)))
        return layout

    def size_sparse_lanes(self, layout, window, bias):
        """Assign placeholder sizes for SDK emission or pack the bound reference lanes."""
        if self.defer_sparse:
            return replace(layout, sparse_lanes=(layout.empty_sparse_lane_size(),) * layout.lanes)
        if self.constants is None:
            raise UnboundSparseWeightsError("sparse stride needs bound weights to size its DMA lanes")
        weights = self.constant_bytes(window, layout.lanes * layout.lane_bytes)
        biases = b"" if bias is None else self.constant_bytes(bias, layout.lanes * layout.bias_bytes)
        if layout.palette_bits and window.shape != tuple(window.constant.type.shape):
            layout = replace(layout, sparse_codebook=hwx.coefficients.palette_data(
                self.constants[window.constant.name], layout.palette_bits
            ))
        lanes = hwx.Coefficient(layout, weights, biases).pack_sparse()
        return replace(layout, sparse_lanes=tuple(map(len, lanes)))

    def constant_bytes(self, window: Window, size: int) -> bytes:
        if self.constants is None:
            return bytes(size)
        name = window.constant.name
        if name not in self.constants:
            raise ValueError(f"no bytes supplied for constant {name}")
        return self.constants[name][window.offset : window.offset + size]

    def bind(self, var: expr.Expr, source: expr.Expr, address: int) -> None:
        """Record the root tensor and accumulate the parent view's byte displacement.

        An SMEM allocation keeps the byte offset the framework assigned it as its L2 base.
        """
        if var.type.storage is expr.StorageKind.SMEM and isinstance(source, expr.Call):
            desc = tensor_desc_of(var.type, var.name)
            if address < 0 or address % isa.L2_ROW_ALIGN:
                raise ValueError(f"{var.name}: SMEM offset {address} must be a nonnegative "
                                 f"multiple of {isa.L2_ROW_ALIGN}")
            if desc.storage_bytes != desc.l2_extent:
                raise ValueError(f"{var.name}: SMEM storage {desc.storage_bytes} bytes must equal "
                                 f"its L2 extent {desc.l2_extent}")
            self.addresses[var] = address
            self.symbols[var] = var
            return
        self.addresses[var] = address + self.address_of(source)
        self.symbols[var] = self.symbols.get(source, source)

    def plan(self, calls: list[expr.Call]) -> None:
        """Record each SMEM tensor's producers, the store that writes it out and each task's DMA.

        A load moves a GMEM source into its destination; any other task that produces a
        stored tensor writes it out to the store's GMEM destination, so that tensor has
        no other reader. A tensor is produced whole by one task, or in disjoint channel
        windows by several, every window written before it is read and none written out.
        """
        read = set()
        produced = []
        direct_windows = {}
        for call in calls:
            sources, destination = operands(call)
            roots = tuple(self.symbols.get(operand, operand) for operand in sources)
            for operand, root in zip(sources, roots):
                if root not in self.producers:
                    raise ValueError("L2 source requires a preceding producer")
                if root.type != operand.type:
                    raise ValueError("L2 source must match producer geometry and layout")
                if root in self.windows and sum(end - start for start, end in self.windows[root]) != (
                    tensor_desc_of(root.type, root.name).l2_extent
                ):
                    raise ValueError("an L2 source written in channel windows is read before every window")
            if isinstance(call.target, tir.Store):
                (root,) = roots
                if isinstance(self.producers[root][0].target, tir.Load):
                    raise ValueError("T.ane.store: its source must be the result of a computation; "
                                     "write T.ane.unary() between them")
                if root in self.windows:
                    raise ValueError("an L2 tensor written in channel windows is not written out")
                if root in self.stores:
                    raise ValueError("an L2 tensor is written out once")
                self.stores[root] = destination
                continue
            read.update(roots)
            root = self.symbols.get(destination, destination)
            if direct_transfer(call) and destination.type.storage is expr.StorageKind.GMEM:
                window, whole = (tensor_desc_of(item.type, item.name, strided=True)
                                 for item in (destination, root))
                start = self.address_of(destination)
                channel_start, remainder = divmod(start, whole.channel)
                end = channel_start + window.channels
                intervals = direct_windows.setdefault(root, [])
                if (remainder or end > whole.channels or window.height != whole.height
                        or window.width != whole.width or window.channel != whole.channel
                        or any(channel_start < high and low < end for low, high in intervals)):
                    raise ValueError("direct convolution results must be disjoint full-row channel windows")
                intervals.append((channel_start, end))
                produced.append((root, call))
                continue
            if root in self.producers and (destination is root or root in read or root not in self.windows):
                raise ValueError("L2 tensor must have exactly one producer")
            if destination is not root:
                window, whole = (tensor_desc_of(item.type, item.name) for item in (destination, root))
                start = self.address_of(destination)
                first, rest = divmod(start - self.address_of(root), whole.l2_channel)
                if (whole.height != 1 or window.width != whole.width or rest
                        or first + window.channels > whole.channels):
                    raise ValueError(f"{destination.name}: an L2 result other than a channel window "
                                     "of a one-row map is not decoded yet")
                end = start + window.l2_extent
                if any(start < high and low < end for low, high in self.windows.get(root, ())):
                    raise ValueError("channel windows of an L2 tensor must be disjoint")
                self.windows.setdefault(root, []).append((start, end))
            self.producers.setdefault(root, []).append(call)
            produced.append((root, call))
        for root, windows in direct_windows.items():
            if sum(end - start for start, end in windows) != tensor_desc_of(
                root.type, root.name, strided=True
            ).channels:
                raise ValueError("direct convolution windows must cover the entire output surface")
        if direct_windows.keys() & {self.symbols.get(dst, dst) for dst in self.stores.values()}:
            raise ValueError("direct convolution results cannot also be written by a store")
        if read & self.stores.keys():
            raise ValueError("T.ane.store: its source is read again after being written out; "
                             "store a copy made by T.ane.unary()")
        for root, call in produced:
            loaded = isinstance(call.target, tir.Load)
            if direct_transfer(call):
                dma = {}
                if isinstance(call.target, tir.Conv) and call.target.source_dma:
                    source = call.args[0]
                    binding = self.symbols.get(source, source)
                    if self.address_of(source) or source.type != binding.type:
                        raise ValueError("direct convolution DMA requires a complete source surface")
                    producer = call.target.raw_producer
                    if producer is not None and (type(producer) is not int or not 0 <= producer < len(self.transfers)
                                                 or self.transfers[producer].get(RESULT) is not binding):
                        raise ValueError("convolution RAW requires an earlier writer to its complete source")
                    if binding in direct_windows and producer is None:
                        raise ValueError("reading a program output by DMA requires an explicit RAW producer")
                    dma[SOURCE] = binding
                if root in direct_windows:
                    dma[RESULT] = root
                self.transfers.append(dma)
                continue
            moved = call.args[0] if loaded else self.stores.get(root)
            register = SOURCE if loaded else RESULT
            if moved is not None:
                self.views[self.symbols.get(moved, moved)] = tuple(
                    root.type.shape
                )
            self.transfers.append({} if moved is None else {register: self.symbols.get(moved, moved)})

    def writers(self, operand: expr.Expr) -> list[expr.Call]:
        return self.producers[self.symbols.get(operand, operand)]

    def source(self, operand: expr.Expr) -> tuple[int, isa.Engine]:
        """The L2 base of an SMEM source and the engine that produced it."""
        engines = {
            isa.Engine.NEURAL if isinstance(producer.target, NEURAL) else isa.Engine.PLANAR
            for producer in self.writers(operand)
        }
        if len(engines) != 1:
            raise ValueError("an L2 source written in channel windows by both engines is not decoded yet")
        return self.address_of(operand), engines.pop()

    def result(self, operand: expr.Expr) -> tuple[int, expr.Expr | None]:
        """The L2 base of an SMEM result and the GMEM tensor its store writes, if any."""
        return self.address_of(operand), self.stores.get(self.symbols.get(operand, operand))

    def address_of(self, operand: expr.Expr) -> int:
        """Return the allocated L2 byte base or a view's DRAM-relative byte offset."""
        return self.addresses.get(operand, 0)

    def binding_desc(self, param: expr.Var) -> isa.TensorDesc:
        """Describe an entry buffer using the feature view issued by its transfer."""
        return tensor_desc_of(param.type, param.name, strided=True, view=self.views.get(param))

    def emit(
        self, *parts: Mapping[int, int], estimated_cycles: int | None = None,
        live_out: tuple | None = None, kernel_reuse: tuple | None = None,
        l2_aliases: tuple | None = None,
    ) -> None:
        """Append one pass made of the register maps of its primitives."""
        index = len(self.passes)
        if estimated_cycles is not None:
            self.estimated_cycles[index] = estimated_cycles
        if live_out is not None:
            self.live_out[index] = live_out
        if kernel_reuse is not None:
            self.kernel_reuse[index] = kernel_reuse
        if l2_aliases is not None:
            self.l2_aliases[index] = l2_aliases
        self.passes.append(list(parts))

    def emit_call(self, call: expr.Call, label: str) -> None:
        """Emit the pass of one ``T.ane.*`` call through its registered handler."""
        key = (target.Target, codegen.Role.EMIT, type(call.target))
        handler = codegen.registry.get(key, None)
        if handler is None:
            name = expr.get_registered_name(type(call.target))
            raise dispatch.MissingHandlerError(f"{label}: no ANE emitter for {name}")
        handler(call, self)


def direct_conv(call: expr.Call) -> bool:
    return isinstance(call.target, tir.Conv) and (call.target.source_dma or call.target.l2_views is not None)


def direct_transfer(call: expr.Call) -> bool:
    return direct_conv(call) or isinstance(call.target, tir.Reduce) and call.target.l2_views is not None


def feature_view(
    type_: types.TensorType, view: tuple[int, ...] | None, name: str
) -> types.TensorType:
    """The feature map *view* of the [R, C] matrix *type_*: row m is row m % H of channel m // H."""
    if view is None or len(view) != 4:
        raise ValueError(f"{name} is a matrix; only a load or store of a feature map reads it")
    shape = tuple(expr.static_dim_value(extent) for extent in view)
    rows, columns = (expr.static_dim_value(extent) for extent in type_.shape)
    if shape[0] != 1 or shape[1] * shape[2] != rows or shape[3] != columns:
        raise ValueError(f"{name} shape [{rows}, {columns}] is not the matrix of feature map {shape}")
    if not isinstance(type_.layout, types.Layout):
        raise ValueError(f"{name}: ANE I/O needs a flat tensor layout")
    step, unit = (expr.static_dim_value(stride) for stride in type_.layout.strides)
    strides = (rows * step, shape[2] * step, step, unit)
    return replace(type_, shape=shape, layout=types.Layout(shape, strides))


def tensor_desc_of(
    type_: types.TensorType, name: str, *, strided: bool = False, view: tuple[int, ...] | None = None
) -> isa.TensorDesc:
    """Read the memory layout of one static fp16 feature map.

    *strided* keeps the strides the type declares; otherwise the type must
    declare the canonical feature map of its shape. A matrix is read as the
    feature map *view*.
    """
    if not isinstance(type_, types.TensorType):
        raise ValueError(f"{name} must be an fp16 tensor")
    if len(type_.shape) == 2:
        type_ = feature_view(type_, view, name)
    shape = tuple(expr.static_dim_value(extent) for extent in type_.shape)
    if len(shape) != 4 or any(extent is None for extent in shape):
        raise ValueError(f"{name} must have static shape [1, C, H, W]")
    _, channels, height, width = shape
    for axis, extent, limit in (
        ("C", channels, tir.layout.MAX_CHANNELS),
        ("H", height, tir.layout.MAX_HEIGHT),
        ("W", width, tir.layout.MAX_WIDTH),
    ):
        if not 1 <= extent <= limit:
            raise ValueError(f"{name} {axis} extent {extent} outside [1, {limit}]")
    if type_.storage not in (expr.StorageKind.GMEM, expr.StorageKind.SMEM):
        raise ValueError(f"{name} must be in gmem or smem")
    if width > 1 and expr.static_dim_value(type_.layout.strides[3]) != 1:
        raise ValueError(f"{name} W stride must be one")
    if not isinstance(type_.layout, types.Layout):
        raise ValueError(f"{name}: ANE I/O needs a flat tensor layout")
    strides = tuple(expr.static_dim_value(step) for step in type_.layout.strides)
    desc = isa.TensorDesc(type_.dtype.name, shape, strides)
    try:
        desc.validate_feature()
        desc.validate("declared" if strided or type_.storage is expr.StorageKind.SMEM else "canonical")
        tir.layout.feature_dma_strides(type_)
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error
    return desc


def operands(call: expr.Call) -> tuple[tuple[expr.Expr, ...], expr.Expr]:
    """The SMEM tensors *call* reads and the tensor it writes."""
    params = (param for param in expr.signature_of(type(call.target)) if param.kind == "input")
    bound = tuple(zip(params, call.args))
    (written,) = (arg for param, arg in bound if param.effect & expr.MemoryEffect.WRITE)
    read = tuple(
        arg for param, arg in bound
        if not param.effect & expr.MemoryEffect.WRITE and arg.type.storage is expr.StorageKind.SMEM
    )
    return read, written


def written(desc: isa.TensorDesc, stored: expr.Expr | None) -> isa.TensorDesc:
    """The feature map a task writes: *desc* in L2, or the GMEM tensor a store writes it to."""
    return desc if stored is None else tensor_desc_of(stored.type, "dst", strided=True, view=desc.shape)


def raster_patch(
    desc: isa.TensorDesc, patch: tuple | None = None, *, reduction: bool = False
) -> tuple[int, int]:
    """The rasterization patch of a whole feature map; a stated *patch* must equal it.

    A feature map wider than the 16 columns of the base patch needs the horizontal
    field ``ceil(log2(width))``. A *reduction*'s patch covers the rows of its source,
    ``min(ceil(log2(height)), 4)``, as Apple's reductions program it.
    """
    rows = isa.rules.ceil_log2(desc.height) if reduction else FULL_PLANE_PATCH[1]
    expected = (
        isa.rules.ceil_log2(max(desc.width, PATCH_COLUMNS)), min(rows, FULL_PLANE_PATCH[1])
    )
    if patch is not None:
        patch = tuple(patch)
        if len(patch) != 2 or any(type(n) is not int or not 0 <= n <= 15 for n in patch):
            raise ValueError(f"patch {patch!r} must contain two integers within [0, 15]")
        if patch != expected:
            raise ValueError(f"patch {patch} is not decoded yet")
    return expected


__all__ = [
    "RESULT", "SOURCE", "Context", "UnboundSparseWeightsError", "Window", "direct_conv", "operands",
    "raster_patch", "tensor_desc_of", "written",
]
