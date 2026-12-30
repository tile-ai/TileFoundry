#pragma once

#include "ring.cuh"
#include "sync.cuh"

/// Add ``x`` of the two cards into ``out`` on both. Each CTA adds its own block
/// of ``size`` elements. Card ``u`` adds half ``u`` of the block and sends the
/// result back, so a card sends as many elements as the block has. ``inbox``
/// and
/// ``outbox`` are the blocks of ``buf`` on this card and on the other one. Half
/// ``u`` of a block of ``buf`` is written once, so no read is late.
template <class X, class In, class Out, class Own, class Peer>
CUTE_DEVICE void add_block(int size, X const *x, In const *inbox, In *outbox,
                           Out *out, Own const &own_flag,
                           Peer const &peer_flag) {
    int const half = size / 2;
    int const mine = (1 - peer()) * half;
    int const theirs = peer() * half;
    int const threads =
        tilefoundry::topology_size<tilefoundry::TopologyLevel::thread>();
    int const first =
        tilefoundry::unit_id<tilefoundry::TopologyLevel::thread>();
    for (int i = first; i < half; i += threads)
        outbox[theirs + i] = x[theirs + i];
    signal(peer_flag, 1);
    wait(own_flag, 1);
    for (int i = first; i < half; i += threads) {
        out[mine + i] = x[mine + i] + inbox[mine + i];
        outbox[mine + i] = out[mine + i];
    }
    signal(peer_flag, 2);
    wait(own_flag, 2);
    for (int i = first; i < half; i += threads)
        out[theirs + i] = inbox[theirs + i];
}

/// ``add_block`` on the operands of a kernel. Mesh axis 0 is the cards.
template <class X, class Buf, class Flag, class Out>
CUTE_DEVICE void all_reduce(X const &x, Buf const &buf, Flag const &flag,
                            Out const &out) {
    auto const other = cute::make_tuple(cute::Int<0>{}, peer());
    auto const own_part = tilefoundry::local_tensor(x);
    add_block(int(cute::size(own_part)), own_part.data().get(),
              tilefoundry::local_tensor(buf).data().get(),
              tilefoundry::local_tensor(buf.remote(other)).data().get(),
              tilefoundry::local_tensor(out).data().get(),
              tilefoundry::local_tensor(flag),
              tilefoundry::local_tensor(flag.remote(other)));
}
