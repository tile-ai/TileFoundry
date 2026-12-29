#pragma once

/// The coord of the card that is not this one, of two.
CUTE_DEVICE int peer() {
    return 1 - int(tilefoundry::unit_id<tilefoundry::TopologyLevel::gpu>());
}

/// Read the part of ``a`` that the other card holds.
template <class A, class Out>
CUTE_DEVICE void pull(A const &a, Out const &out) {
    tilefoundry::ops::copy(
        a.remote(cute::make_coord(peer(), cute::_, cute::_, cute::_)), out);
}

/// Write the part of ``out`` that the other card holds.
template <class A, class Out>
CUTE_DEVICE void push(A const &a, Out const &out) {
    auto there =
        out.remote(cute::make_coord(peer(), cute::_, cute::_, cute::_));
    tilefoundry::ops::copy(a, there);
}

/// Read the columns of ``a`` that the other card of a (1, 2) mesh holds.
template <class A, class Out>
CUTE_DEVICE void pull_columns(A const &a, Out const &out) {
    tilefoundry::ops::copy(
        a.remote(cute::make_coord(cute::_, cute::_, cute::_, peer(), cute::_)),
        out);
}
