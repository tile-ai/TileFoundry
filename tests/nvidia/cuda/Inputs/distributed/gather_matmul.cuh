#pragma once

#include "matmul.cuh"
#include "ring.cuh"
#include "sync.cuh"

/// All rows of ``c = a @ b`` on both cards, where each card holds half of the
/// rows of ``a``. Mesh axis 0 is the cards. ``buf`` has the size of the part of
/// the other card, and mode 0 of ``c`` is the two halves.
///
/// A CTA sends its rows in blocks with one signal for each, computes its own
/// rows, then waits for a block and computes it.
template <class A, class B, class Buf, class Flag, class C>
CUTE_DEVICE void gather_matmul(A const &a, B const &b, Buf const &buf,
                               Flag const &flag, C const &c) {
    constexpr int blocks = 2;
    auto const other = cute::make_tuple(cute::Int<0>{}, peer());
    auto const own_part = tilefoundry::local_tensor(a);
    auto const inbox = tilefoundry::local_tensor(buf);
    auto const outbox = tilefoundry::local_tensor(buf.remote(other));
    auto const own_flag = tilefoundry::local_tensor(flag);
    auto const peer_flag = tilefoundry::local_tensor(flag.remote(other));
    auto const result = tilefoundry::local_tensor(c);
    int const depth = int(cute::size<0>(b));
    int const columns = int(cute::size<1>(b));
    int const block_size = int(cute::size(own_part)) / blocks;
    int const block_rows = block_size / depth;
    int const threads =
        tilefoundry::topology_size<tilefoundry::TopologyLevel::thread>();
    int const first =
        tilefoundry::unit_id<tilefoundry::TopologyLevel::thread>();
    for (int block = 0; block < blocks; ++block) {
        for (int i = first; i < block_size; i += threads)
            outbox.data()[block * block_size + i] =
                own_part.data()[block * block_size + i];
        signal(peer_flag, block + 1);
    }
    matmul(blocks * block_rows, depth, columns, own_part.data().get(),
           b.data().get(), &result(1 - peer(), 0, 0, 0));
    for (int block = 0; block < blocks; ++block) {
        wait(own_flag, block + 1);
        matmul(block_rows, depth, columns,
               inbox.data().get() + block * block_size, b.data().get(),
               &result(peer(), 0, block * block_rows, 0));
    }
}
