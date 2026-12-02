"""Bundle intrinsic register maps into immutable descriptors using the reset image."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace

from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.isa import window_rules
from tilefoundry_apple.ane.isa.serialize import Packet, serialize, serialize_interleaved_source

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


def to_program(
    passes: Iterable[Iterable[Mapping[int, int]]],
    relocations: Sequence[Mapping[int, int]] | None = None,
    *,
    spatial_window: window_rules.SpatialWindow | None = None,
    headers: Mapping[int, Mapping[int, int]] | None = None,
    interleaved: set[int] | None = None,
    merged_source_masks: set[int] | None = None,
) -> isa.Program:
    """Bundle one descriptor per pass, in schedule order.

    ``relocations`` gives each pass the flags of its base pairs over the defaults.
    """
    state = State()
    todo = [isa.splice(*parts) for parts in passes]
    if not todo:
        raise ValueError("the schedule emits no passes")
    if headers or spatial_window is not None:
        tasks = []
        for index, image in enumerate(todo):
            flags = isa.RELOCATION_SLOTS | (relocations[index] if relocations else {})
            mixed = index in interleaved if interleaved is not None and headers else bool(index and index % 2 == 0)
            packets = serialize_interleaved_source(image, flags) if mixed else tuple(serialize(image, flags))
            if merged_source_masks and index in merged_source_masks:
                first, second = packets[1:3]
                packets = (packets[0], Packet("mask", first.writes + second.writes), *packets[3:])
            tasks.append(isa.TD(packets, tid=index))
        stream = header.apply(isa.Program(tuple(tasks)))
        controls = headers if headers else {
            index: window_rules.header_fields(index, len(tasks), spatial_window)
            for index in range(len(tasks))
        }
        return isa.Program(tuple(replace(td, header=td.header | controls[td.tid]) for td in stream.tds))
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
