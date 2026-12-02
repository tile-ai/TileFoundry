"""Packing of static position operands used by H14's eight-lane TileDMA source."""

from dataclasses import dataclass

import numpy as np

POSITION_LANES = 8


@dataclass(frozen=True)
class PositionSlice:
    """A scheduled rectangular slice of a channel-major fp16 position table."""

    channel_start: int
    token_start: int
    channels: int
    width: int

    def pack(self, table: np.ndarray) -> bytes:
        """Interleave eight adjacent channels for each token, preserving fp16 bits."""
        c, t, channels, width = self.channel_start, self.token_start, self.channels, self.width
        if table.ndim != 2 or table.dtype != np.dtype("<f2"):
            raise ValueError("position constants require a channel-major little-endian fp16 table")
        if (any(type(value) is not int for value in (c, t, channels, width))
                or c < 0 or t < 0 or channels < POSITION_LANES or channels % POSITION_LANES
                or width <= 0 or c + channels > table.shape[0] or t + width > table.shape[1]):
            raise ValueError("position slice is outside the table or has an incomplete eight-channel group")
        piece = table[c:c + channels, t:t + width]
        return piece.reshape(channels // POSITION_LANES, POSITION_LANES, width).transpose(0, 2, 1).tobytes()


__all__ = ["PositionSlice"]
