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
from tilefoundry_apple.ane.isa import row_rules, window_rules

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


CoefficientKey = tuple[Window, Window | None, bytes, bool, int, bool]


class UnboundSparseWeights(ValueError):
    """This entry needs weight values before its descriptors can be finalized."""


class Context:
    """The tasks of one entry, the GMEM tensors their DMA moves and its bound view addresses."""

    def __init__(self, constants: Mapping[str, bytes] | None = None) -> None:
        self.passes: list[list[Mapping[int, int]]] = []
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
        self.sparse_profile: str | None = None
        self.text_constants = bytearray()
        self.packed_spatial: window_rules.PackedSpatial | None = None
        self.task_headers: dict[int, dict[int, int]] = {}
        self.interleaved_sources: set[int] = set()
        self.section_slots: dict[int, dict[int, int]] = {}
        self.whole_row = False
        self.scratch_planes: dict[expr.Expr, int] = {}
        self.scratch_producers: dict[int, expr.Expr] = {}
        self.merged_source_masks: set[int] = set()

    @property
    def fresh(self) -> bool:
        """Whether no pass ran yet, so the next one programs every register it reads."""
        return not self.passes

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
        whole_row: bool = False,
    ) -> hwx.CoefficientLayout:
        """Plan a constant window's first use, its lanes led by *lut* and *bias*; retain its passes.

        Reuse a block when the window, bias, LUT and group form all agree.
        """
        window = self.window(weight)
        biased = None if bias is None else self.window(bias)
        key = (window, biased, lut, depthwise, sparse_height, whole_row)
        layout = self.coefficients.get(key)
        if layout is None:
            dtype = weight.type.dtype
            palette_bits = dtype.bit_width if isinstance(dtype, expr.PaletteDType) else 0
            base = sum(item.size for item in self.coefficients.values())
            layout = hwx.CoefficientLayout(window.shape, base, lut, bias is not None, depthwise, palette_bits,
                                           whole_row=whole_row)
            _, inputs, kh, kw = layout.shape
            expected = (inputs * kh * kw, kh * kw, kw, 1)
            if not tir.layout.strided(weight.type, expected):
                raise ValueError("convolution coefficients require contiguous OIHW weights")
            if bias is not None and not tir.layout.strided(bias.type, (1,)):
                raise ValueError("convolution biases require contiguous vectors")
            if sparse_height:
                if self.constants is None:
                    raise UnboundSparseWeights("sparse stride needs bound weights to size its DMA lanes")
                weights = self.constant_bytes(window, layout.lanes * layout.lane_bytes)
                biases = b"" if biased is None else self.constant_bytes(biased, layout.lanes * layout.bias_bytes)
                codebook = b""
                if palette_bits and window.shape != tuple(window.constant.type.shape):
                    # Split convolutions share the original tensor's palette, including
                    # values unused by this output-channel window.
                    codebook = hwx.coefficients.palette_data(self.constants[window.constant.name], palette_bits)
                layout = replace(layout, sparse_stride_height=sparse_height, sparse_codebook=codebook)
                lanes = hwx.Coefficient(layout, weights, biases).pack_sparse()
                layout = replace(layout, sparse_lanes=tuple(map(len, lanes)))
            self.coefficients[key] = layout
        self.weight_uses.append((key, len(self.passes)))
        return layout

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
            if address < 0 or address % isa.intrinsic.L2_UNIT:
                raise ValueError(f"{var.name}: SMEM offset {address} must be a nonnegative "
                                 f"multiple of {isa.intrinsic.L2_UNIT}")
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
        for call in calls:
            sources, destination = operands(call)
            roots = tuple(self.symbols.get(operand, operand) for operand in sources)
            for operand, root in zip(sources, roots):
                if root not in self.producers:
                    raise ValueError("L2 source requires a preceding producer")
                if root.type != operand.type and not (
                    isinstance(call.target, tir.Reduce) and call.target.row_group is not None
                ):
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
            if root.type.storage is expr.StorageKind.GMEM and getattr(call.target, "row_stage", None) is not None:
                # Hidden and external addresses are determined by the issuing op.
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
        if read & self.stores.keys():
            raise ValueError("T.ane.store: its source is read again after being written out; "
                             "store a copy made by T.ane.unary()")
        for root, call in produced:
            if getattr(call.target, "row_stage", None) is not None or getattr(call.target, "row_group", None) is not None:
                self.transfers.append({})
                continue
            loaded = isinstance(call.target, tir.Load)
            if isinstance(call.target, tir.Conv) and call.target.source_dma:
                source = call.args[0]
                if call.target.window is None and (
                    self.address_of(source) or self.address_of(root) and root.type.storage is expr.StorageKind.GMEM
                ):
                    raise ValueError("convolution source DMA requires complete source and result surfaces")
                if root.type.storage is expr.StorageKind.GMEM:
                    if self.sparse_profile is not None:
                        raise ValueError("direct sparse convolution requires its own descriptor stream")
                    self.sparse_profile = "direct"
                    self.transfers.append({SOURCE: self.symbols.get(source, source), RESULT: root})
                    continue
                if call.target.window is None:
                    if self.sparse_profile is not None or call.target.source_profile not in window_rules.SPARSE_PRODUCERS:
                        raise ValueError("dense source DMA needs an explicit sparse continuation profile")
                    self.sparse_profile = call.target.source_profile
                loaded = True
            moved = call.args[0] if loaded else self.stores.get(root)
            register = SOURCE if loaded else RESULT
            if moved is not None:
                self.views[self.symbols.get(moved, moved)] = tuple(
                    moved.type.shape if loaded and isinstance(call.target, tir.Conv) else root.type.shape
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
        """Describe an entry buffer and validate any lowered GMEM scratch views."""
        if self.whole_row:
            return isa.TensorDesc.from_shape(param.type.dtype.name, tuple(param.type.shape))
        if len(param.type.shape) != 1:
            return tensor_desc_of(param.type, param.name, strided=True, view=self.views.get(param))
        count = expr.static_dim_value(param.type.shape[0])
        desc = isa.TensorDesc.from_shape(param.type.dtype.name, (1, 1, 1, count))
        for operand, source in self.symbols.items():
            if source is param:
                view = tensor_desc_of(operand.type, operand.name)
                if self.address_of(operand) + view.storage_bytes > count * desc.element_bytes:
                    raise ValueError("scratch view leaves its entry buffer")
        return desc

    def row_task(self, expected):
        index = len(self.passes)
        if (len(self.transfers) != row_rules.ROW.descriptors or index != expected
                or not 0 <= index < len(row_rules.HEADERS) or self.packed_spatial is not None):
            raise ValueError("whole-row instruction is outside its verified stage")
        self.whole_row = True
        self.task_headers[index] = dict(zip(row_rules.HEADER_FIELDS, row_rules.HEADERS[index], strict=True))
        return index

    def row_surface(self, operand, register, *, plane=None, write=False):
        """Bind a DMA operand to its entry surface or to a produced hidden slab."""
        idx = len(self.passes)
        root = self.symbols.get(operand, operand)
        address = self.address_of(operand)
        if plane is None:
            if len(root.type.shape) != 4:
                raise ValueError("whole-row signature DMA requires a feature surface")
            self.transfers[idx][register] = root
            return address
        span = row_rules.row_desc().storage_bytes
        shape = tuple(expr.static_dim_value(d) for d in root.type.shape)
        if shape != (span // 2,) or not 0 <= plane < row_rules.ROW.scratch_planes:
            raise ValueError("whole-row DMA needs a row-sized hidden allocation")
        if write:
            if address or root in self.scratch_planes:
                raise ValueError("whole-row hidden DMA must fill a new scratch value")
            self.scratch_planes[root] = plane
            self.scratch_producers[plane] = root
        elif self.scratch_producers.get(plane) is not root:
            raise ValueError("whole-row hidden source requires a preceding DMA producer")
        self.section_slot(register, row_rules.SCRATCH_RELOCATION)
        return plane * span + address

    def section_slot(self, register: int, flags: int) -> None:
        self.section_slots.setdefault(len(self.passes), {})[register] = flags

    def position(self, placement, stage):
        index = len(self.passes)
        profile, window, groups, ordinal, padded, local = window_rules.position(placement, stage, index, len(self.transfers))
        if self.packed_spatial not in (None, profile):
            raise ValueError("cannot mix packed window profiles")
        self.packed_spatial = profile
        command = window.producer_code if local == 0 else window.sparse_code if local % 2 else 1 if padded else 2
        dependency = window_rules.packed_dependency(window, ordinal, placement[1] == 0, padded, local, groups)
        self.task_headers[index] = {0x04: command, 0x18: dependency}
        return profile, window, groups, ordinal, padded

    def emit(self, *parts: Mapping[int, int]) -> None:
        """Append one pass made of the register maps of its primitives."""
        self.passes.append(list(parts))

    def emit_call(self, call: expr.Call, label: str) -> None:
        """Emit the pass of one ``T.ane.*`` call through its registered handler."""
        key = (target.Target, codegen.Role.EMIT, type(call.target))
        handler = codegen.registry.get(key, None)
        if handler is None:
            name = expr.get_registered_name(type(call.target))
            raise dispatch.MissingHandlerError(f"{label}: no ANE emitter for {name}")
        handler(call, self)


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
    "RESULT", "SOURCE", "Context", "Window", "operands", "raster_patch", "tensor_desc_of", "written",
]
