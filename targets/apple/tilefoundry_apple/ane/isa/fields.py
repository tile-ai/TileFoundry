"""Bit fields and configuration blocks for the H14 ANE.

Canonical handlers may inherit words listed in COMPILER_ELIDABLE_WORDS from
the compiler initializer. Control, relocation and operation writes stay explicit.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType
from typing import ClassVar


def check_word(value: int) -> None:
    """Reject values that cannot be written as an unsigned 32-bit word."""
    if not isinstance(value, int) or not 0 <= value <= 0xFFFFFFFF:
        raise ValueError(f"{value!r} is not an unsigned 32-bit word")


@dataclass(frozen=True)
class BitField:
    """An inclusive bit range in a word at a byte address."""

    addr: int
    hi: int
    lo: int
    allowed: range | frozenset[int] | type[IntEnum] | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.lo <= self.hi < 32:
            raise ValueError(f"invalid bit range [{self.hi}:{self.lo}]")

    @property
    def mask(self) -> int:
        """Return the field mask at its position in the word."""
        return ((1 << (self.hi - self.lo + 1)) - 1) << self.lo

    def get(self, word: int) -> int:
        """Read the field as unshifted bits."""
        return (word & self.mask) >> self.lo

    def put(self, word: int, val: int) -> int:
        """Replace the field without changing other bits of the word."""
        check_word(word)
        if not isinstance(val, int) or not 0 <= val <= self.mask >> self.lo:
            raise ValueError(f"{val!r} does not fit bits [{self.hi}:{self.lo}] at {self.addr:#06x}")
        if self.allowed is not None and val not in self.allowed:
            raise ValueError(
                f"{val} is not allowed in bits [{self.hi}:{self.lo}] at {self.addr:#06x}"
            )
        return (word & ~self.mask) | (val << self.lo)


class Writes(dict[int, int]):
    """Configuration words with the bit ranges explicitly written by their owner."""

    def __init__(self) -> None:
        super().__init__()
        self.masks: dict[int, int] = {}

    def put(self, field: BitField, value: int) -> None:
        """Write a named field and retain its mask, including explicit zero values."""
        self[field.addr] = field.put(self.get(field.addr, 0), value)
        self.masks[field.addr] = self.masks.get(field.addr, 0) | field.mask

    def merge(self, part: Mapping[int, int]) -> None:
        """Combine disjoint or equal writes and reject contradictory field values."""
        for addr, word in part.items():
            mask = part.masks[addr] if isinstance(part, Writes) else 0xFFFFFFFF
            overlap = self.masks.get(addr, 0) & mask
            if (self.get(addr, 0) ^ word) & overlap:
                raise ValueError(f"conflicting primitive writes at {addr:#06x}, mask {overlap:#010x}")
            self[addr] = self.get(addr, 0) | word
            self.masks[addr] = self.masks.get(addr, 0) | mask


class Block:
    """A contiguous range of configuration words with named fields."""

    base: ClassVar[int]
    end: ClassVar[int]


    pipeline_rank: ClassVar[int]
    fields: ClassVar[dict[str, BitField]]

    def __init_subclass__(cls, *, base: int, end: int, pipeline_rank: int) -> None:
        super().__init_subclass__()
        if not 0 <= base < end or base % 4 or end % 4:
            raise ValueError(f"{cls.__name__}: invalid block bounds {base:#x}..{end:#x}")
        cls.base, cls.end, cls.pipeline_rank = base, end, pipeline_rank
        fields: dict[str, BitField] = {}
        masks: dict[int, int] = {}
        for name, declaration in vars(cls).items():
            if isinstance(declaration, BitField):
                entries: Iterable[tuple[str, BitField]] = ((name, declaration),)
            elif isinstance(declaration, tuple) and all(
                isinstance(field, BitField) for field in declaration
            ):
                entries = ((f"{name}[{i}]", field) for i, field in enumerate(declaration))
            else:
                continue
            for field_name, field in entries:
                if field.addr % 4 or not base <= field.addr < end:
                    raise ValueError(f"{cls.__name__}.{field_name}: field outside the block")
                mask = masks.get(field.addr, 0)
                if mask & field.mask:
                    raise ValueError(f"{cls.__name__}.{field_name}: overlapping fields")
                masks[field.addr] = mask | field.mask
                fields[field_name] = field
        cls.fields = fields

    def pack(self, **name_val: int) -> Writes:
        """Combine named field values into words starting from zero."""
        image = Writes()
        for name, val in name_val.items():
            image.put(self.fields[name], val)
        return image


class TaskType(IntEnum):
    """Select the engine and task mode."""

    NE = 0
    PE_POOL_UNARY = 1
    PE_EW_UNARY = 2
    PE_EW_BINARY = 3
    PE_GOC = 4
    PE_EW_REDUCE_UNARY = 5
    PE_EW_REDUCE_BINARY = 6
    L2_SPILL_FILL = 7


class NEOp(IntEnum):
    """Select the neural engine operation."""

    CONV = 0
    EW_SQUARE = 1
    EW_MUL = 2
    POOL = 3
    BYPASS = 4


class PEOp(IntEnum):
    """Select the planar engine arithmetic operation."""

    ADD = 0
    MUL = 1
    MAX = 2
    MIN = 3
    SUM_SQUARE = 4


class PoolMode(IntEnum):
    """Select the pooling or reduction mode."""

    NONE_OR_SUM = 0
    AVG = 1
    MAX = 2
    MIN = 3


class PENonlinear(IntEnum):
    """Select the function applied after reduction."""

    NONE = 0
    INVERSE = 1
    RSQRT = 2
    SQRT = 3


class NENonlinear(IntEnum):
    """Select the neural engine activation."""

    NONE = 0
    RELU = 1
    LUT = 2


class KernelFormat(IntEnum):
    """Select the weight element format."""

    UINT8 = 0
    INT8 = 1
    FP16 = 2


class L2Access(IntEnum):
    """How a surface reaches the L2 buffer."""

    L2_READ = 0
    DMA_READ2 = 1
    DMA_READ = 2
    L2_CHAIN_READ = 3


class TensorFormatMode(IntEnum):
    """Format mode of a transferred surface."""

    NONE = 0
    ELEMENT_16 = 1
    CODE_2 = 2
    CODE_3 = 3


class TensorMemoryFormat(IntEnum):
    """Memory layout of a transferred surface."""

    A = 0
    B = 1
    TILED = 2
    C = 3


SPATIAL_EXTENTS = range(1, 16385)
CHANNEL_EXTENTS = range(1, 65537)
KERNEL_EXTENTS = range(1, 33)
CONV_STRIDES = range(1, 3)


class Common(Block, base=0x0000, end=0x004C, pipeline_rank=1):
    """Tensor geometry, convolution window and task selection."""

    win = BitField(0x0000, 14, 0, SPATIAL_EXTENTS)
    hin = BitField(0x0000, 30, 16, SPATIAL_EXTENTS)
    din = BitField(0x0004, 14, 0, SPATIAL_EXTENTS)
    common_in_fmt = BitField(0x0008, 1, 0)
    common_src2_in_fmt = BitField(0x0008, 3, 2)
    common_out_fmt = BitField(0x0008, 5, 4)
    cin = BitField(0x000C, 16, 0, CHANNEL_EXTENTS)
    cout = BitField(0x0010, 16, 0, CHANNEL_EXTENTS)
    wout = BitField(0x0014, 14, 0, SPATIAL_EXTENTS)
    hout = BitField(0x0014, 30, 16, SPATIAL_EXTENTS)
    dout = BitField(0x0018, 14, 0, SPATIAL_EXTENTS)
    kw = BitField(0x0020, 5, 0, KERNEL_EXTENTS)
    kh = BitField(0x0020, 11, 6, KERNEL_EXTENTS)
    sx = BitField(0x0020, 14, 13, CONV_STRIDES)
    sy = BitField(0x0020, 16, 15, CONV_STRIDES)
    pad_left = BitField(0x0020, 21, 17)
    pad_top = BitField(0x0020, 26, 22)
    out_offset_x = BitField(0x0020, 29, 28)
    out_offset_y = BitField(0x0020, 31, 30)
    ne_ocg_size = BitField(0x001C, 2, 0)
    num_groups = BitField(0x0028, 12, 0)
    unicast_en = BitField(0x0028, 14, 14)
    unicast_cin = BitField(0x0028, 31, 16)
    tile_height = BitField(0x002C, 14, 0)
    patch_width = BitField(0x0030, 3, 0)
    patch_height = BitField(0x0030, 7, 4)
    pe_src2_broadcast = BitField(0x0034, 7, 7)
    pe_src1_transpose = BitField(0x0034, 8, 8)
    pe_src2_transpose = BitField(0x0034, 9, 9)
    pe_output_cto_w = BitField(0x0034, 10, 10)
    source_routing = BitField(0x0038, 1, 0)
    small_source_mode = BitField(0x0038, 3, 2)
    task_type = BitField(0x0038, 6, 4, TaskType)
    shift_preferred = BitField(0x0038, 10, 8)
    shift_minimum = BitField(0x0038, 14, 12)
    shift_maximum = BitField(0x0038, 18, 16)
    active_nodes = BitField(0x0038, 21, 19)
    l2_barrier = BitField(0x0038, 23, 23)
    output_transpose = BitField(0x0038, 28, 28)
    fill_lower_nodes_first = BitField(0x0038, 29, 29)
    l2_forward_barrier = BitField(0x0038, 30, 30)
    node_id = BitField(0x003C, 27, 20)


class L2(Block, base=0x0500, end=0x0564, pipeline_rank=3):
    """On-chip buffer addresses, strides and formats."""

    pe_src1_re_lu = BitField(0x0500, 0, 0)
    l2_reduce_compare = BitField(0x0500, 3, 2)
    pe_src2_re_lu = BitField(0x0500, 4, 4)

    l2_src_type = BitField(0x0504, 1, 0, L2Access)
    l2_src_dependent = BitField(0x0504, 3, 2)
    l2_src_alias_conv_src = BitField(0x0504, 4, 4)
    l2_src_alias_conv_rslt = BitField(0x0504, 5, 5)
    l2_src_dma_format = BitField(0x0504, 7, 6)
    l2_src_interleave = BitField(0x0504, 11, 8)
    l2_src_alias_planar_src = BitField(0x0504, 20, 20)
    l2_src_alias_planar_rslt = BitField(0x0504, 22, 22)
    l2_src2_type = BitField(0x0504, 24, 23, L2Access)
    l2_src_compression = BitField(0x0504, 28, 27)
    l2_src_base_address = BitField(0x0508, 20, 4)
    l2_src_channel_stride = BitField(0x050C, 20, 4)
    l2_src_row_stride = BitField(0x0510, 20, 4)
    l2_src_depth_stride = BitField(0x0514, 20, 4)
    l2_src_group_stride = BitField(0x0518, 20, 4)
    l2_src2_base_address = BitField(0x051C, 20, 4)
    l2_src2_channel_stride = BitField(0x0520, 20, 4)
    l2_src2_row_stride = BitField(0x0524, 20, 4)
    l2_src2_depth_stride = BitField(0x0528, 20, 4)
    l2_src2_group_stride = BitField(0x052C, 20, 4)

    l2_result_type = BitField(0x0530, 1, 0, L2Access)
    l2_result_buffer_mode = BitField(0x0530, 3, 3)
    l2_result_alias_conv_src = BitField(0x0530, 4, 4)
    l2_result_alias_conv_rslt = BitField(0x0530, 5, 5)
    l2_result_dma_format = BitField(0x0530, 7, 6)
    l2_result_interleave = BitField(0x0530, 11, 8)
    l2_result_alias_planar_src = BitField(0x0530, 20, 20)
    l2_result_alias_planar_rslt = BitField(0x0530, 22, 22)
    l2_result_compression = BitField(0x0530, 26, 25)
    l2_result_address = BitField(0x0534, 20, 4)
    l2_result_channel_stride = BitField(0x0538, 20, 4)
    l2_result_row_stride = BitField(0x053C, 20, 4)
    l2_result_depth_stride = BitField(0x0540, 20, 4)
    l2_result_group_stride = BitField(0x0544, 20, 4)


class PE(Block, base=0x0900, end=0x0914, pipeline_rank=4):
    """Planar engine element-wise, pooling and reduction fields."""

    pool_mode = BitField(0x0900, 1, 0, PoolMode)
    op = BitField(0x0900, 4, 2, PEOp)
    clamp_enable = BitField(0x0900, 5, 5)
    abs_enable = BitField(0x0900, 6, 6)
    nl_mode = BitField(0x0900, 13, 12, PENonlinear)
    first_source = BitField(0x0900, 16, 16)
    second_source = BitField(0x0900, 19, 18)
    bias = BitField(0x0904, 15, 0)
    scale = BitField(0x0904, 31, 16)
    reduction_epsilon = BitField(0x0908, 15, 0)
    pre_scale = BitField(0x0908, 31, 16)
    final_scale = BitField(0x090C, 31, 0)
    clamp_low = BitField(0x0910, 15, 0)
    clamp_high = BitField(0x0910, 31, 16)


class NE(Block, base=0x0D00, end=0x0D14, pipeline_rank=5):
    """Neural engine operation, kernel format and activation fields."""

    kernel_format = BitField(0x0D00, 1, 0, KernelFormat)
    kernel_palettized = BitField(0x0D00, 2, 2)
    kernel_palette_bits = BitField(0x0D00, 7, 4)
    kernel_sparse_fmt = BitField(0x0D00, 8, 8)
    ne_lut_mode = BitField(0x0D00, 16, 16)
    op = BitField(0x0D04, 2, 0, NEOp)
    kernel_mode = BitField(0x0D04, 3, 3)
    ne_bias = BitField(0x0D04, 4, 4)
    ne_binary_point = BitField(0x0D04, 12, 8)
    arg_output_select = BitField(0x0D04, 23, 20)
    post_scale = BitField(0x0D10, 15, 0)
    ne_post_scale = BitField(0x0D04, 14, 14)
    nonlinear_mode = BitField(0x0D04, 17, 16, NENonlinear)
    min_pool_flag = BitField(0x0D04, 19, 19)


class TileDMASrc(Block, base=0x1100, end=0x11D4, pipeline_rank=2):
    """Tile DMA reads from unified memory."""

    tile_dma_src_hint = BitField(0x1100, 7, 0)
    tile_dma_src_data_set_id = BitField(0x1100, 15, 8)
    tile_dma_src_user_tag = BitField(0x1100, 23, 16)
    tile_dma_src_raw_distance = BitField(0x1100, 27, 24)
    tile_dma_src_raw_mode = BitField(0x1100, 29, 28)
    tile_dma_src_cache_hint = BitField(0x1108, 7, 0)
    tile_dma_src_base_addr_lo = BitField(0x1110, 31, 0)
    tile_dma_src_base_addr_hi = BitField(0x1114, 31, 0)
    tile_dma_src_row_stride = BitField(0x1118, 31, 6)
    tile_dma_src_channel_stride = BitField(0x111C, 31, 6)
    tile_dma_src_depth_stride = BitField(0x1120, 31, 6)
    tile_dma_src_group_stride = BitField(0x1124, 31, 6)
    tile_dma_src2_hint = BitField(0x1104, 7, 0)
    tile_dma_src2_data_set_id = BitField(0x1104, 15, 8)
    tile_dma_src2_user_tag = BitField(0x1104, 23, 16)
    tile_dma_src2_cache_hint = BitField(0x110C, 7, 0)
    tile_dma_src2_base_addr_lo = BitField(0x1128, 31, 0)
    tile_dma_src2_base_addr_hi = BitField(0x112C, 31, 0)
    tile_dma_src2_row_stride = BitField(0x1130, 31, 6)
    tile_dma_src2_channel_stride = BitField(0x1134, 31, 6)
    tile_dma_src2_format_mode = BitField(0x1154, 1, 0)
    tile_dma_src2_trunc = BitField(0x1154, 6, 4)
    tile_dma_src2_shift = BitField(0x1154, 11, 8)
    tile_dma_src2_memory_format = BitField(0x1154, 13, 12)
    tile_dma_src2_offset_ch = BitField(0x1154, 18, 16)
    tile_dma_src2_interleave = BitField(0x1154, 27, 24)
    tile_dma_src2_cmp_vec = BitField(0x1154, 31, 28)
    tile_dma_src_format_mode = BitField(0x1150, 1, 0)
    tile_dma_src_trunc = BitField(0x1150, 6, 4)
    tile_dma_src_shift = BitField(0x1150, 11, 8)
    tile_dma_src_memory_format = BitField(0x1150, 13, 12)
    tile_dma_src_offset_ch = BitField(0x1150, 18, 16)
    tile_dma_src_interleave = BitField(0x1150, 27, 24)
    tile_dma_src_cmp_vec = BitField(0x1150, 31, 28)


class TileDMADst(Block, base=0x1500, end=0x1528, pipeline_rank=6):
    """Tile DMA writes to unified memory."""

    tile_dma_dst_enable = BitField(0x1500, 0, 0)
    tile_dma_dst_hint = BitField(0x1500, 7, 4)
    tile_dma_dst_data_set_id = BitField(0x1500, 15, 8)
    tile_dma_dst_user_tag = BitField(0x1500, 23, 16)
    tile_dma_dst_fifo_mode = BitField(0x1500, 24, 24)
    tile_dma_dst_war_reader = BitField(0x1500, 27, 26)
    tile_dma_dst_war_distance = BitField(0x1500, 31, 28)
    tile_dma_dst_base_addr_lo = BitField(0x1508, 31, 0)
    tile_dma_dst_base_addr_hi = BitField(0x150C, 31, 0)
    tile_dma_dst_row_stride = BitField(0x1510, 31, 6)
    tile_dma_dst_channel_stride = BitField(0x1514, 31, 6)
    tile_dma_dst_depth_stride = BitField(0x1518, 31, 6)
    tile_dma_dst_group_stride = BitField(0x151C, 31, 6)
    tile_dma_dst_format_mode = BitField(0x1520, 1, 0)
    tile_dma_dst_trunc = BitField(0x1520, 6, 4)
    tile_dma_dst_shift = BitField(0x1520, 11, 8)
    tile_dma_dst_memory_format = BitField(0x1520, 13, 12)
    tile_dma_dst_offset_ch = BitField(0x1520, 18, 16)
    tile_dma_dst_zero_pad_first = BitField(0x1520, 20, 20)
    tile_dma_dst_zero_pad_last = BitField(0x1520, 21, 21)
    tile_dma_dst_interleave = BitField(0x1520, 27, 24)
    tile_dma_dst_cmp_vec = BitField(0x1520, 31, 28)
    tile_dma_dst_marker = BitField(0x1524, 15, 0)


class KernelDMA(Block, base=0x1900, end=0x1A18, pipeline_rank=0):
    """Kernel DMA coefficient streams and auxiliary tables."""

    kernel_sparse_fmt = BitField(0x1900, 5, 5)
    kernel_dma_src_enable = BitField(0x1900, 6, 6)
    kernel_dma_end_of_network = BitField(0x1900, 7, 7)
    kernel_dma_src_no_reuse_hint = BitField(0x1900, 9, 9)
    kernel_dma_id = BitField(0x1900, 31, 16)
    kernel_dma_src_base_lo = BitField(0x1908, 31, 0)
    kernel_dma_src_base_hi = BitField(0x190C, 31, 0)
    kernel_dma_table_base = BitField(0x19E8, 31, 0)
    kernel_dma_palette_base = BitField(0x19EC, 31, 0)
    kernel_dma_table_base_lo = BitField(0x19F8, 31, 0)
    kernel_dma_table_base_hi = BitField(0x19FC, 31, 0)
    kernel_stride_registers = (BitField(0x1910, 31, 6), BitField(0x1914, 31, 6))
    kernel_dma_src_coeff_dma_en = tuple(BitField(addr, 0, 0) for addr in range(0x1918, 0x1958, 4))
    kernel_dma_src_coeff_cache = tuple(BitField(addr, 7, 5) for addr in range(0x1918, 0x1958, 4))
    kernel_dma_src_coeff_user_tag = tuple(BitField(addr, 23, 16) for addr in range(0x1918, 0x1958, 4))
    kernel_dma_src_coeff_base_offset = tuple(
        BitField(addr, 31, 6) for addr in range(0x1958, 0x1998, 4)
    )
    kernel_dma_src_coeff_mem_buffer_size = tuple(
        BitField(addr, 31, 6) for addr in range(0x1998, 0x19D8, 4)
    )
    nonlinear_lut_enable = BitField(0x19E4, 0, 0)
    nonlinear_lut_cache = BitField(0x19E4, 7, 5)
    nonlinear_lut_size = BitField(0x1A14, 31, 6)


    kernel_dma_lut_base = BitField(0x19F4, 31, 0)
    kernel_dma_aux_base_lo = BitField(0x1A00, 31, 0)
    kernel_dma_aux_base_hi = BitField(0x1A04, 31, 0)


COEFFICIENT_RELOCATIONS = MappingProxyType({
    KernelDMA.kernel_dma_src_base_lo.addr: 8,
    KernelDMA.kernel_dma_table_base_lo.addr: 8,
    KernelDMA.kernel_dma_aux_base_lo.addr: 8,
    KernelDMA.kernel_dma_table_base.addr: 4,
    KernelDMA.kernel_dma_palette_base.addr: 4,
    KernelDMA.kernel_dma_lut_base.addr: 4,
})

CONFIG_BLOCKS = (Common, L2, PE, NE, TileDMASrc, TileDMADst, KernelDMA)


def block_at(addr: int) -> type[Block] | None:
    """Find the block containing an aligned configuration word address."""
    if not isinstance(addr, int) or addr % 4:
        return None
    return next((block for block in CONFIG_BLOCKS if block.base <= addr < block.end), None)


def check_configuration_word(addr: int, word: int) -> None:
    """Check a raw configuration word against its declared fields and reserved bits."""
    block = block_at(addr)
    if block is None:
        raise ValueError(f"{addr!r} is not a configuration word address")
    check_word(word)
    mask = 0
    for field in block.fields.values():
        if field.addr == addr:
            field.put(word, field.get(word))
            mask |= field.mask
    if word & ~mask:
        raise ValueError(f"configuration reserved bits at {addr:#x} are not decoded yet")


RESET_IMAGE: Mapping[int, int] = MappingProxyType(
    {
        Common.din.addr: 0x00000001,
        Common.common_in_fmt.addr: 0x0000002A,
        Common.cin.addr: 0x00000010,
        Common.cout.addr: 0x00000010,
        Common.dout.addr: 0x00000001,
        Common.ne_ocg_size.addr: 0x00000003,
        L2.pe_src1_re_lu.addr: 0x00000000,
        L2.l2_src_base_address.addr: 0x00000000,
        PE.op.addr: 0x00000000,
        PE.scale.addr: 0x3C000000,
        PE.pre_scale.addr: 0x3C000000,
        PE.clamp_low.addr: 0x7C000000,
        NE.op.addr: 0x00000000,
    }
)

COMPILER_ELIDABLE_WORDS = MappingProxyType({
    Common.din.addr: 1,
    Common.common_in_fmt.addr: 0x2A,
    Common.cin.addr: 16,
    Common.cout.addr: 16,
    Common.dout.addr: 1,
    Common.ne_ocg_size.addr: 3,
    L2.pe_src1_re_lu.addr: 0,
    L2.l2_src_base_address.addr: 0,
    PE.scale.addr: 0x3C000000,
    PE.pre_scale.addr: 0x3C000000,
    PE.clamp_low.addr: 0x7C000000,
})

TID = BitField(0, 15, 0)
TASK_SIZE = BitField(0, 26, 16)
FLAGS = BitField(0, 31, 27)
DEPENDENCY_ENABLE = BitField(0x1C, 1, 1)
DEPENDENCY_ID = BitField(0x20, 15, 0)


__all__ = [
    "BitField",
    "Block",
    "CONFIG_BLOCKS",
    "COEFFICIENT_RELOCATIONS",
    "COMPILER_ELIDABLE_WORDS",
    "Common",
    "DEPENDENCY_ENABLE",
    "DEPENDENCY_ID",
    "FLAGS",
    "KernelDMA",
    "KernelFormat",
    "L2",
    "L2Access",
    "NE",
    "NENonlinear",
    "NEOp",
    "PE",
    "RESET_IMAGE",
    "PENonlinear",
    "PEOp",
    "PoolMode",
    "TASK_SIZE",
    "TID",
    "TaskType",
    "TensorFormatMode",
    "TensorMemoryFormat",
    "TileDMADst",
    "TileDMASrc",
    "Writes",
    "block_at",
    "check_word",
    "check_configuration_word",
]
