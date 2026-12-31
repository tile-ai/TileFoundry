"""``ShardTensor`` -- one global type and its data, in a global or a local view.

A global view is one global logical tensor; a ``Partial`` value holds its
reduced value, which is exact because type inference admits a ``Partial`` only
into consumers that commute with its reduction. A local view is one piece per
``Placement``, for a value that differs from placement to placement. Each piece
has ``local_type(type)``. The two names are OneFlow's.

See [runtime §1.10](docs/spec/runtime.md#110-shardtensor).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from math import prod, sumprod
from types import MappingProxyType

from tilefoundry import utils
from tilefoundry.ir import dim, expr, types
from tilefoundry.ir import utils as ir_utils

__all__ = ["TORCH_DTYPE", "ShardTensor", "as_arguments", "from_torch_dtype", "local_type"]

COMBINE_METHODS = MappingProxyType({"sum": "sum", "max": "amax", "min": "amin"})

TORCH_DTYPE = MappingProxyType({
    expr.DType.f64: "float64",
    expr.DType.f32: "float32",
    expr.DType.f16: "float16",
    expr.DType.bf16: "bfloat16",
    expr.DType.fp8e4m3: "float8_e4m3fn",
    expr.DType.f8e8m0: "float8_e8m0fnu",
    expr.DType.i8: "int8",
    expr.DType.u8: "uint8",
    expr.DType.i16: "int16",
    expr.DType.u16: "uint16",
    expr.DType.i32: "int32",
    expr.DType.u32: "uint32",
    expr.DType.i64: "int64",
    expr.DType.bool: "bool",
})


def from_torch_dtype(dtype: "utils.torch.dtype") -> expr.DType:
    """The direct representation of a torch dtype, independent of any storage declaration."""
    for declared, name in TORCH_DTYPE.items():
        if getattr(utils.torch, name) == dtype:
            return declared
    raise ValueError(f"no declared dtype for {dtype}")


def local_type(type: types.TensorType) -> types.TensorType:
    """The type of the piece one placement holds: the Local projection of *type*."""
    shard = types.shard_layout_of(getattr(type, "layout", None))
    if shard is None:
        return type
    layout = types.local_readback(types.local_layout(shard, type.shape, (0,) * len(shard.attrs))[0])
    return replace(type, shape=layout.shape, layout=layout)


@dataclass(frozen=True)
class ShardTensor:
    """A global ``TensorType`` and its data, in a global view or one piece per ``Placement``."""

    type: types.TensorType
    tensor: "utils.torch.Tensor | tuple[tuple[types.Placement, utils.torch.Tensor], ...]"

    @classmethod
    def from_dtensor(cls, value, *, strides: tuple[int, ...]) -> "ShardTensor":
        """A local view of the piece of the ``DTensor`` *value* that this process holds.

        ``strides[i]`` is the element distance of one step along mesh dimension ``i``, in
        the order of ``value.placements``; zero for ``Replicate``.
        """
        if len(strides) != len(value.placements):
            raise ValueError(f"from_dtensor: {len(strides)} strides for {len(value.placements)} placements")
        attrs = []
        for placement, stride in zip(value.placements, strides, strict=True):
            if not placement.is_shard() and not placement.is_replicate():
                raise ValueError(f"from_dtensor: {placement} is neither Shard nor Replicate")
            if placement.is_replicate() and stride != 0:
                raise ValueError(f"from_dtensor: stride {stride} for {placement}; its stride is 0")
            attrs.append(types.Split(placement.dim) if placement.is_shard() else types.Broadcast())
        mesh = card_mesh(value.device_mesh)
        shape = tuple(value.shape)
        modes = types.ShardLayout.from_logical(shape, mesh, tuple(attrs), storage="gmem", owners=None)
        steps = {attr.axis: stride for attr, stride in zip(modes.attrs, strides) if isinstance(attr, types.Split)}
        held = types.Layout(tuple(1 if mode in steps else size for mode, size in enumerate(modes.shape)))
        layout = types.Layout(
            modes.shape, tuple(steps.get(mode, stride) for mode, stride in enumerate(held.strides))
        )
        type = types.TensorType(
            shape, from_torch_dtype(value.dtype), replace(modes, layout=layout), expr.StorageKind.GMEM
        )
        local = value.to_local()
        if tuple(local.shape) != local_type(type).shape or not local.is_contiguous():
            raise ValueError(
                f"from_dtensor: this process holds {tuple(local.shape)} with strides {local.stride()}, "
                f"not a contiguous {local_type(type).shape}"
            )
        return cls(type, ((types.Placement({"gpu": value.device_mesh.get_rank()}), local),))

    @property
    def is_global(self) -> bool:
        """Whether the data is one global logical tensor."""
        return not isinstance(self.tensor, tuple)

    @property
    def placements(self) -> tuple[types.Placement, ...]:
        """The placements a local view holds a piece for; empty in a global view."""
        return () if self.is_global else tuple(placement for placement, _ in self.tensor)

    def to_local(self, placement: "types.Placement | None") -> "utils.torch.Tensor":
        """The data *placement* holds; the whole tensor when nothing divides it.

        The host side of the CUDA runtime's ``local_tensor``.
        """
        if not self.is_global:
            for held, data in self.tensor:
                if held == placement:
                    return data
            raise ValueError(f"ShardTensor: no piece is held by {placement}")
        shard = types.shard_layout_of(self.type.layout)
        if shard is None:
            return self.tensor
        if placement is None:
            axes = ir_utils.topology_names(shard.mesh)
            raise ValueError(
                f"ShardTensor: {tuple(self.type.shape)} is sharded over {axes}, and "
                f"no Placement says which unit this is; pass placement= to load()"
            )
        if any(types.partial_reductions_by_axis(shard)):
            raise ValueError(
                "ShardTensor: a global Partial value holds its reduced value; "
                "no placement's own part exists"
            )
        return self.window(self.tensor.contiguous(), shard, placement)

    def to_global(self) -> "ShardTensor":
        """One global tensor, by the meaning of ``type``.

        ``Split`` pieces are placed side by side, ``Broadcast`` pieces (and a
        plain type's) are one value so any of them serves, and ``Partial``
        pieces combine by their reduction.
        """
        if self.is_global:
            return self
        shard = types.shard_layout_of(self.type.layout)
        if shard is None:
            return ShardTensor(self.type, self.tensor[0][1])
        by_axis = types.partial_reductions_by_axis(shard)
        partial = [axis for axis, kind in enumerate(by_axis) if kind is not None]
        reductions = {kind for kind in by_axis if kind is not None}
        if len(reductions) > 1 or reductions - COMBINE_METHODS.keys():
            raise ValueError(f"ShardTensor: cannot combine Partial reductions {sorted(reductions)}")
        first = self.tensor[0][1]
        parts: dict[tuple, utils.torch.Tensor] = {}
        for placement, data in self.tensor:
            coord = placement.coords(shard.mesh)
            key = tuple(coord[axis] for axis in partial)
            if key not in parts:
                parts[key] = utils.torch.empty(
                    tuple(self.type.shape), dtype=first.dtype, device=first.device
                )
            window_at(parts[key], shard, tuple(self.type.shape), coord).copy_(data)
        values = list(parts.values())
        if len(values) == 1:
            return ShardTensor(self.type, values[0])
        combine = getattr(utils.torch.stack(values), COMBINE_METHODS[reductions.pop()])
        return ShardTensor(self.type, combine(dim=0))

    def reshard(self, type: types.TensorType) -> "ShardTensor":
        """The same value under *type*: a global view only changes type.

        A local view is assembled first, unless each placement keeps its own
        value: neither type has a ShardLayout, or both have the same attrs on
        the same mesh and none is a Split, so only the address layout changes.
        """
        held, wanted = types.shard_layout_of(self.type.layout), types.shard_layout_of(type.layout)
        if not self.is_global and (
            held is wanted is None
            or (
                held is not None
                and wanted is not None
                and (held.attrs, held.mesh) == (wanted.attrs, wanted.mesh)
                and not any(isinstance(attr, types.Split) for attr in held.attrs)
            )
        ):
            return ShardTensor(type, self.tensor)
        return ShardTensor(type, self.to_global().tensor)

    def window(self, whole, shard: types.ShardLayout, placement: types.Placement):
        """The part of row-major *whole* that *placement* holds.

        Host data is the logical tensor, so the cut keeps the shard's modes and
        reads them with row-major strides; the address strides may not say where
        a placement's part is, since a private Split has stride zero.
        """
        return window_at(whole, shard, tuple(self.type.shape), placement.coords(shard.mesh))


def as_arguments(params, values, placement: "types.Placement | None") -> tuple:
    """What an entry with *params* takes for *values*.

    A ShardTensor becomes the piece that *placement* holds. After each Tensor come the
    dynamic strides of its parameter, which the type of the ShardTensor states.
    """
    placement = placement or types.Placement({})
    bound: dict[expr.DimVar, int] = {}
    arguments = []
    for param, value in zip(params, values):
        dynamic = tuple(ir_utils.dynamic_strides(param.type).values())
        if not isinstance(value, ShardTensor):
            if dynamic:
                raise ValueError(f"parameter {param.name!r} must be a ShardTensor: its type leaves a stride open")
            arguments.append(value)
            continue
        differs = f"parameter {param.name!r} is {param.type}, got {value.type}"
        if value.is_global:
            raise ValueError(f"parameter {param.name!r} takes a local view of a ShardTensor, got a global view")
        shape = value.type.shape
        if distribution(param.type, shape, placement) != distribution(value.type, shape, placement):
            raise ValueError(differs)
        steps = divided_strides(value.type, placement)
        for declared, step in zip(divided_strides(param.type, placement), steps, strict=True):
            if isinstance(declared, expr.DimVar):
                dim.substitute_shape_entry(declared, {declared.name: step})
                declared = bound.setdefault(declared, step)
            if declared != step:
                raise ValueError(f"{differs}: the distance between two pieces is {step}, not {declared}")
        if not bound.keys() >= set(dynamic):
            raise ValueError(f"{differs}, which does not state every stride that the parameter leaves open")
        arguments += (value.to_local(placement), *(bound[stride] for stride in dynamic))
    return tuple(arguments)


def divided_strides(type: types.TensorType, placement: types.Placement) -> tuple:
    """The distance between two pieces on each mesh axis where *placement* divides *type*."""
    shard = types.shard_layout_of(type.layout)
    coords = placement.coords(shard.mesh) if shard is not None else ()
    return tuple(stride for axis, stride in ir_utils.split_strides(type).items() if coords[axis] is not None)


def distribution(type: types.TensorType, shape: tuple, placement: types.Placement) -> tuple:
    """How *placement* divides *type*, whose variable extents are those of *shape*.

    It gives the dtype, the shape, the layout of one piece, and for each mesh axis that divides
    the type, the tensor axis and the own coord. An axis that is divided keeps its variable.
    """
    shard = types.shard_layout_of(type.layout)
    coords = placement.coords(shard.mesh) if shard is not None else ()
    split = types.split_target_axes(shard, type.shape) if shard is not None else ()
    divided = tuple((axis, coord) for axis, coord in zip(split, coords) if axis is not None and coord is not None)
    extents = {
        declared.name: extent
        for axis, (declared, extent) in enumerate(zip(type.shape, shape))
        if isinstance(declared, expr.DimVar) and axis not in dict(divided)
    }
    bound = dim.substitute_dims(type, extents)
    layout = bound.layout
    if shard is not None:
        layout = types.local_readback(types.local_layout(types.shard_layout_of(layout), bound.shape, coords)[0])
    return bound.dtype, bound.shape, types.normalize_layout(layout), divided


def card_mesh(cards) -> types.Mesh:
    """The mesh of a torch ``DeviceMesh`` whose ranks are ``0`` to ``n - 1`` at constant steps."""
    ranks = cards.mesh.flatten().tolist()
    shape = tuple(cards.mesh.shape)
    steps = tuple(
        ranks[prod(shape[axis + 1 :])] - ranks[0] if extent > 1 else 0 for axis, extent in enumerate(shape)
    )
    stepped = [sumprod(coord, steps) for coord in product(*map(range, shape))]
    if stepped != ranks or sorted(ranks) != list(range(len(ranks))):
        raise ValueError(
            f"from_dtensor: device mesh {cards.mesh.tolist()} is not ranks 0 to {len(ranks) - 1} at constant steps"
        )
    return types.Mesh(
        (types.Topology("gpu", len(ranks)),), types.Layout(shape, steps), tuple(cards.mesh_dim_names or ())
    )


def window_at(whole, shard: types.ShardLayout, shape: tuple, coord: tuple):
    """The part of row-major *whole* that the unit at mesh *coord* holds, as ``window`` reads it."""
    host = replace(shard, layout=types.Layout(types.plain_layout(shard.layout).shape))
    layout, offset = types.local_layout_and_offset(host, shape, coord)
    return whole.as_strided(layout.shape, layout.strides, whole.storage_offset() + offset)
