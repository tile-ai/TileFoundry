"""Pack the HWX text-section constants used by interleaved DMA."""

from array import array

from tilefoundry_apple.ane.isa import TensorDesc


def interleave(data: bytes, desc: TensorDesc, lanes: int) -> bytes:
    """Pack an fp16 position plane with *lanes* channels per spatial lane."""
    if lanes <= 0 or desc.channels % lanes or len(data) != desc.channels * desc.width * desc.element_bytes:
        raise ValueError("position bytes must fill one channel window")
    width = desc.width
    words = memoryview(data).cast("H")
    packed = array("H", [0]) * len(words)
    for group in range(0, len(words), width * lanes):
        for lane in range(lanes):
            source = group + lane * width
            packed[group + lane:group + width * lanes:lanes] = array("H", words[source:source + width])
    return packed.tobytes()
