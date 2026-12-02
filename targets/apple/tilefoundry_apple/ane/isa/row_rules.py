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


ROW = WholeRowAttentionFacts()
RECORD_COUNT = 360
SCRATCH_RELOCATION = 0x10C


def row_desc():
    return TensorDesc.from_shape("f16", (1, ROW.channels, 1, ROW.width))


def norm_statistics():
    return ((ROW.width + 16) // 16) * 64
