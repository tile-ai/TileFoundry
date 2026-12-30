#pragma once

#include "ring.cuh"
#include "sync.cuh"

/// Swap a block with the other card four times in one kernel, and add one to
/// each block that comes in. Mesh axis 0 is the cards.
///
/// ``buf`` holds two rounds. A card writes round ``k + 2`` after it got round
/// ``k + 1``, which the other card sends when it has read round ``k``.
template <class X, class Buf, class Flag, class Out>
CUTE_DEVICE void exchange(X const &x, Buf const &buf, Flag const &flag,
                          Out const &out) {
    auto const other = cute::make_tuple(cute::Int<0>{}, peer());
    auto const own_part = tilefoundry::local_tensor(x);
    auto const inbox = tilefoundry::local_tensor(buf);
    auto const outbox = tilefoundry::local_tensor(buf.remote(other));
    auto const own_flag = tilefoundry::local_tensor(flag);
    auto const peer_flag = tilefoundry::local_tensor(flag.remote(other));
    constexpr int width = 4;
    constexpr int round_size = 256;
    float block[width];
    for (int i = 0; i < width; ++i)
        block[i] = own_part.data()[i];
    for (int k = 0; k < 4; ++k) {
        int const at = k % 2 * round_size;
        for (int i = 0; i < width; ++i)
            outbox.data()[at + i] = block[i];
        signal(peer_flag, k + 1);
        wait(own_flag, k + 1);
        for (int i = 0; i < width; ++i)
            block[i] = inbox.data()[at + i] + 1;
    }
    auto const result = tilefoundry::local_tensor(out);
    for (int i = 0; i < width; ++i)
        result.data()[i] = block[i];
}
