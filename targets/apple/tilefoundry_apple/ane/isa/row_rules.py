"""Verified H14 whole-row geometry and container binding controls."""

from dataclasses import dataclass

from .tensor_desc import TensorDesc


@dataclass(frozen=True)
class WholeRowAttentionFacts:
    """Verified H14 tile profile for channel LayerNorm and three 6-bit projections."""

    channels: int = 1280
    width: int = 1536
    epsilon: float = float.fromhex("0x1.5p-17")
    reduction_tokens: int = 192
    projection_windows: tuple[int, ...] = (256, 1024)
    scratch_planes: int = 3
    affine_channel_stride_bytes: int = 64
    descriptors: int = 29

    @property
    def reduction_groups(self):
        return self.width // self.reduction_tokens


ROW = WholeRowAttentionFacts()
RECORD_COUNT = 360
SCRATCH_RELOCATION = 0x10C


def row_desc():
    return TensorDesc.from_shape("f16", (1, ROW.channels, 1, ROW.width))


def norm_statistics():
    return ((ROW.width + 16) // 16) * 64

# Command, log, debug, DMA dependencies and engine enable. These controls
# describe the verified H14 pipeline phases independently of register packing.
REDUCE = (7, 0, 0xFFF800, 1, 1)
AFFINE_LOAD = (4, 0, 0, 1, 0x50001)
AFFINE_PE = (0x73, 0, 0xFFF800, 1, 1)
PROJECTION_FIRST = (0x49, 0, 0xFFF800, 0, 0x50001)
PROJECTION_NEXT = (0xEA, 0, 0xFFF800, 0, 0x50001)
HEADERS = (
    (0x73, 8, 0x68, 0, 0x50001),
    *((REDUCE,) * (2 * ROW.reduction_groups)),
    (0x39, 0, 0xFFF800, 0, 0),
    (0, 0, 0, 0x7F, 0x50001),
    AFFINE_LOAD, AFFINE_PE, AFFINE_LOAD, AFFINE_PE,
    PROJECTION_FIRST, PROJECTION_NEXT, PROJECTION_FIRST, PROJECTION_NEXT,
    PROJECTION_FIRST, (0xEA, 0x22, 0xFFF868, 0, 0x50001),
)
HEADER_FIELDS = (0x04, 0x08, 0x10, 0x18, 0x1C)
