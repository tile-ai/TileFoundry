"""Bundle intrinsic register maps into immutable descriptors using the reset image."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace

from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.isa import fields as F, intrinsic as I, position
from tilefoundry_apple.ane.isa.serialize import serialize

from . import header

DEFAULT_IMAGE = isa.RESET_IMAGE


class State:
    """The configuration image the next descriptor starts from."""

    def __init__(self, defaults_image: Mapping[int, int] | None = None) -> None:
        self.defaults = dict(DEFAULT_IMAGE if defaults_image is None else defaults_image)
        self.tds: list[isa.TD] = []

    def emit(
        self, image: Mapping[int, int], relocations: Mapping[int, int] = isa.RELOCATION_SLOTS
    ) -> isa.TD:
        """Append one descriptor, eliding words that hold their reset value.

        Each descriptor is encoded from the reset image alone: a later descriptor
        repeats whatever its own handlers set, even when the previous descriptor
        already carried the same value.  Carrying values forward would emit fewer
        words than the compiler does, so no state is inherited across descriptors.
        """
        base = dict(self.defaults)
        td = isa.TD.from_values(dict(image), base=base, tid=len(self.tds), relocations=relocations)
        if td.size_words() > isa.MAX_TASK_WORDS:
            raise ValueError(f"ANE task_size {td.size_words()} exceeds {isa.MAX_TASK_WORDS} words")
        self.tds.append(td)
        return td


def tiled_source(index, pitch, lanes, *, hint=I.SOURCE_HINT, cache=I.SOURCE_CACHE_HINT,
                 offset=0, phase=None, row=0):
    """Read a compressed stream, optionally using the scratch DMA hint phase."""
    words = I.SRC_DMA.pack(tile_dma_src_hint=hint, tile_dma_src_data_set_id=I.DATA_SET_ID,
                          tile_dma_src_user_tag=index, tile_dma_src_cache_hint=cache,
                          tile_dma_src_base_addr_lo=offset, tile_dma_src_base_addr_hi=0,
                          tile_dma_src_format_mode=F.TensorFormatMode.COMPRESSED,
                          tile_dma_src_trunc=I.F16_TRUNC,
                          tile_dma_src_memory_format=F.TensorMemoryFormat.TILED,
                          tile_dma_src_interleave=lanes)
    if pitch:
        words.put(F.TileDMASrc.tile_dma_src_channel_stride, I.dram_units(pitch))
    if row:
        words.put(F.TileDMASrc.tile_dma_src_row_stride, I.dram_units(row))
    if phase is not None:
        words[F.TileDMASrc.tile_dma_src_hint.addr] |= (16 + phase) << 24
    return words


def tiled_destination(index, pitch, lanes, *, offset=0, scratch=False, phase=0):
    """Write a compressed stream to a signature surface or a hidden scratch slab."""
    words = I.DST_DMA.pack(tile_dma_dst_enable=1, tile_dma_dst_hint=15 if scratch else I.DEST_HINT,
                          tile_dma_dst_data_set_id=I.DATA_SET_ID, tile_dma_dst_user_tag=index,
                          tile_dma_dst_fifo_mode=1, tile_dma_dst_base_addr_lo=offset,
                          tile_dma_dst_base_addr_hi=0,
                          tile_dma_dst_channel_stride=I.dram_units(pitch),
                          tile_dma_dst_format_mode=F.TensorFormatMode.COMPRESSED,
                          tile_dma_dst_trunc=I.F16_TRUNC, tile_dma_dst_memory_format=F.TensorMemoryFormat.TILED,
                          tile_dma_dst_zero_pad_first=1, tile_dma_dst_zero_pad_last=1,
                          tile_dma_dst_interleave=lanes)
    words[F.TileDMADst.tile_dma_dst_enable.addr] |= phase
    return words


def to_program(
    passes: Iterable[Iterable[Mapping[int, int]]],
    relocations: Sequence[Mapping[int, int]] | None = None,
    *,
    spatial_window: position.SpatialWindow | None = None,
) -> isa.Program:
    """Bundle one descriptor per pass, in schedule order.

    ``relocations`` gives each pass the flags of its base pairs over the defaults.
    """
    state = State()
    todo = [isa.splice(*parts) for parts in passes]
    if not todo:
        raise ValueError("the schedule emits no passes")
    if spatial_window is not None:
        tasks = []
        for index, image in enumerate(todo):
            flags = isa.RELOCATION_SLOTS | (relocations[index] if relocations else {})
            packets = position.packets(image, flags) if index and index % 2 == 0 else tuple(serialize(image, flags))
            tasks.append(isa.TD(packets, tid=index))
        stream = header.apply(isa.Program(tuple(tasks)))
        return isa.Program(tuple(replace(
            td, header=td.header | position.header_fields(index, len(tasks), spatial_window)
        ) for index, td in enumerate(stream.tds)))
    sparse = isa.KernelDMA.kernel_sparse_fmt
    if len(todo) in (1, 2, 9) and sparse.get(todo[-1].get(sparse.addr, 0)):
        # These sparse programs close through the last task's armed kernel DMA.
        tasks = []
        for index, image in enumerate(todo):
            flags = isa.RELOCATION_SLOTS | (relocations[index] if relocations else {})
            td = isa.TD(tuple(serialize(image, flags)), tid=index)
            td.validate()
            tasks.append(td)
        stream = header.apply(isa.Program(tuple(tasks)))
        if len(todo) > 1 and isa.dma.wide_sparse_producer(todo[0]):
            # This exact W641 profile uses Apple's long-row TD headers.
            stream = isa.Program(tuple(replace(td, header={
                **td.header, 0x04: 0x2B if index == 0 else 0x1B,
                0x18: 0 if index + 1 == len(todo) else 0x03FFFFFF,
            }) for index, td in enumerate(stream.tds)))
        elif len(todo) == 2:
            first, last = stream.tds
            stream = isa.Program((replace(first, header={**first.header, 0x18: 1}), last))
        return stream
    todo[-1] = isa.splice(todo[-1], isa.end_of_network())
    for index, image in enumerate(todo):
        state.emit(image, isa.RELOCATION_SLOTS | (relocations[index] if relocations else {}))
    return header.apply(isa.Program(tuple(state.tds)))


__all__ = ["DEFAULT_IMAGE", "State", "to_program"]
