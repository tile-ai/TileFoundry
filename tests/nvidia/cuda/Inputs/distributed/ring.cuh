#pragma once

/// The coord of the card that is not this one, of two.
CUTE_DEVICE int peer() {
    return 1 - int(tilefoundry::unit_id<tilefoundry::TopologyLevel::gpu>());
}

/// Read the part of ``a`` that the other card holds. Mesh axis 0 is the cards.
template <class A, class Out>
CUTE_DEVICE void pull(A const &a, Out const &out) {
    tilefoundry::ops::copy(a.remote(cute::make_tuple(cute::Int<0>{}, peer())),
                           out);
}

/// Write the part of ``out`` that the other card holds.
template <class A, class Out>
CUTE_DEVICE void push(A const &a, Out const &out) {
    auto there = out.remote(cute::make_tuple(cute::Int<0>{}, peer()));
    tilefoundry::ops::copy(a, there);
}

/// Read the columns of ``a`` that the other card holds. The cards are a (1, 2)
/// mesh, and its axis 1 splits the columns. The axis is a run-time value here.
template <class A, class Out>
CUTE_DEVICE void pull_columns(A const &a, Out const &out) {
    int const columns =
        cute::size(cute::get<0>(a.shard_layout.mesh_value.layout)) - 1;
    tilefoundry::ops::copy(a.remote(cute::make_tuple(columns, peer())), out);
}

/// Write the address of the part of each card to ``starts``.
template <class A, class Starts>
CUTE_DEVICE void addresses(A const &a, Starts const &starts) {
    for (int u = 0; u < 2; ++u)
        starts(u) = reinterpret_cast<long long>(
            a.remote(cute::make_tuple(cute::Int<0>{}, u)).data().get());
}

/// Write the distance from the own part to the part of the next card, in
/// elements. It is negative on the last card.
template <class A, class Distance>
CUTE_DEVICE void distance_to_next(A const &a, Distance &s) {
    auto next = a.remote(cute::make_tuple(cute::Int<0>{}, peer()));
    *s.data() = next.data().get() - a.data().get();
}
