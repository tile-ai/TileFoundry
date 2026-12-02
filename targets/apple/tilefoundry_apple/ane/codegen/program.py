"""Resolve schedule-dependent fields and bundle intrinsic writes into descriptors."""

from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType

from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.isa import fields

from . import header

SRC_ALIAS = MappingProxyType({
    (isa.Engine.NEURAL, False): isa.L2.l2_src_alias_conv_src,
    (isa.Engine.NEURAL, True): isa.L2.l2_src_alias_conv_rslt,
    (isa.Engine.PLANAR, False): isa.L2.l2_src_alias_planar_src,
    (isa.Engine.PLANAR, True): isa.L2.l2_src_alias_planar_rslt,
})
RESULT_ALIAS = MappingProxyType({
    (isa.Engine.NEURAL, False): isa.L2.l2_result_alias_conv_src,
    (isa.Engine.NEURAL, True): isa.L2.l2_result_alias_conv_rslt,
    (isa.Engine.PLANAR, False): isa.L2.l2_result_alias_planar_src,
    (isa.Engine.PLANAR, True): isa.L2.l2_result_alias_planar_rslt,
})


def to_program(
    passes: Iterable[Iterable[Mapping[int, int]]],
    relocations: Sequence[Mapping[int, int]] | None = None,
    *,
    estimated_cycles: Mapping[int, int] | None = None,
    live_out: Mapping[int, tuple] | None = None,
    kernel_reuse: Mapping[int, tuple] | None = None,
    l2_aliases: Mapping[int, tuple] | None = None,
) -> isa.Program:
    """Bundle one descriptor per pass, with the relocations of its DMA base pairs."""
    todo = [isa.splice(*parts) for parts in passes]
    if not todo:
        raise ValueError("the schedule emits no passes")
    tasks = []
    accesses = []
    reuse = {} if kernel_reuse is None else kernel_reuse
    aliases = {} if l2_aliases is None else l2_aliases
    if live_out is not None and live_out.get(len(todo) - 1):
        raise ValueError("a terminating task cannot leave L2 intervals live")
    running = None
    for index, words in enumerate(todo):
        program_aliases(words, accesses, first=index == 0, scheduled=aliases.get(index))
        for start, span, circular in (live_out or {}).get(index, ()):
            require_live_interval(accesses, start, span, circular)
        running = program_dma(words, index, last=index == len(todo) - 1,
                              reuse=reuse.get(index), running=running)
        flags = isa.RELOCATION_SLOTS | (relocations[index] if relocations is not None else {})
        image = {addr: word for addr, word in words.items() if fields.COMPILER_ELIDABLE_WORDS.get(addr) != word}
        td = isa.TD.from_values(image, tid=index, relocations=flags)
        if td.size_words() > isa.MAX_TASK_WORDS:
            raise ValueError(f"ANE task_size {td.size_words()} exceeds {isa.MAX_TASK_WORDS} words")
        tasks.append(td)
    return header.apply(isa.Program(tuple(tasks)), estimated_cycles, live_out)


def require_live_interval(accesses, start: int, span: int, circular: bool) -> None:
    """A live-out declaration must refer to bytes used by the schedule to this point."""
    header.live_bank_mask(((start, span, circular),))
    capacity = isa.dma.L2_CAPACITY
    end = start + span
    pieces = ((start, min(end, capacity)),)
    if end > capacity:
        pieces += ((0, end - capacity),)
    allocated = sorted((low, high) for low, high, _, _ in accesses)
    for cursor, stop in pieces:
        for low, high in allocated:
            if low > cursor:
                break
            cursor = max(cursor, high)
            if cursor >= stop:
                break
        if cursor < stop:
            raise ValueError("L2 live-out interval extends outside the schedule's accessed bytes")


def program_aliases(words, accesses, *, first: bool, scheduled: tuple | None = None) -> None:
    """Write one queue's alias bits from overlapping earlier L2 accesses.

    A result or a DMA staging write replaces prior contents over its covered range.
    """
    image = isa.RESET_IMAGE | words
    transfers = isa.dma.geometry(image)
    intervals = isa.dma.check_l2(image, transfers)
    engine = isa.Engine.NEURAL if isa.dma.value(image, isa.Common.task_type) == isa.TaskType.NE else isa.Engine.PLANAR
    asserted = set()
    if first:
        asserted.update((*SRC_ALIAS.values(), *RESULT_ALIAS.values()))
    for span in intervals:
        aliases = RESULT_ALIAS if span.name == "result" else SRC_ALIAS
        for start, stop, peer_engine, peer_write in accesses:
            if span.start < stop and start < span.end:
                asserted.add(aliases[peer_engine, peer_write])
    if scheduled is not None:
        if len(scheduled) != 2 or any(len(roles) != 4 or any(type(flag) is not bool for flag in roles)
                                     for roles in scheduled):
            raise ValueError("L2 aliases require four NE/PE read/write booleans per source and result")
        asserted = {field for alias_fields, roles in zip((SRC_ALIAS, RESULT_ALIAS), scheduled, strict=True)
                    for field, flag in zip(alias_fields.values(), roles, strict=True) if flag}
    for field in asserted:
        words.put(field, 1)

    for transfer, span in zip(transfers, intervals, strict=True):
        if span.name == "result" or transfer.register:
            remaining = []
            for start, stop, peer_engine, peer_write in accesses:
                if start < span.start:
                    remaining.append((start, min(stop, span.start), peer_engine, peer_write))
                if span.end < stop:
                    remaining.append((max(start, span.end), stop, peer_engine, peer_write))
            accesses[:] = remaining
    for span in intervals:
        access = (span.start, span.end, engine, span.name == "result")
        if access not in accesses:
            accesses.append(access)


def program_dma(words, index: int, *, last: bool, reuse: tuple | None, running):
    """Tag enabled transfers using this task's ordinal and terminate the queue.

    A scheduled reuse group must be consecutive and keep the same static coefficient view.
    """
    tag = index & 0xFF
    src, dst, kernel = isa.TileDMASrc, isa.TileDMADst, isa.KernelDMA
    for base, user_tag in (
        (src.tile_dma_src_base_addr_lo, src.tile_dma_src_user_tag),
        (src.tile_dma_src2_base_addr_lo, src.tile_dma_src2_user_tag),
        (dst.tile_dma_dst_base_addr_lo, dst.tile_dma_dst_user_tag),
    ):
        if base.addr in words:
            words.put(user_tag, tag)
    enabled = kernel.kernel_dma_src_enable.get(words.get(kernel.kernel_dma_src_enable.addr, 0))
    following = None
    if enabled:
        kid, release = (index + 1, True) if reuse is None else reuse
        if type(kid) is not int or not 1 <= kid < 2**16 or type(release) is not bool:
            raise ValueError("kernel reuse needs a nonzero 16-bit ID and a boolean release choice")
        identity = (kid, tuple((addr, word) for addr, word in sorted(words.items())
                              if kernel.base < addr < kernel.end),
                    words.get(isa.NE.kernel_format.addr, 0))
        if running is not None and (reuse is None or identity != running):
            raise ValueError("the next kernel task must use the same live coefficient view and ID")
        if not release:
            following = identity
        words.put(kernel.kernel_dma_id, kid)
        words.put(kernel.kernel_dma_src_no_reuse_hint, release)
        for enabled, user_tag in zip(kernel.kernel_dma_src_coeff_dma_en, kernel.kernel_dma_src_coeff_user_tag, strict=True):
            if enabled.get(words.get(enabled.addr, 0)):
                words.put(user_tag, tag)
    elif reuse is not None or running is not None:
        raise ValueError("kernel reuse requires consecutive coefficient DMA consumers")
    if last:
        if following is not None:
            raise ValueError("a terminating task must release a live kernel reuse group")
        words.put(kernel.kernel_dma_end_of_network, 1)
    return following


__all__ = ["to_program"]
