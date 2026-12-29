#pragma once

/// ``c = a @ b`` for ``rows`` rows of ``a``. The threads of the CTA share the
/// elements of ``c``.
template <class Factor, class C>
CUTE_DEVICE void matmul(int rows, int depth, int columns, Factor const *a,
                        Factor const *b, C *c) {
    int const threads =
        tilefoundry::topology_size<tilefoundry::TopologyLevel::thread>();
    int const first =
        tilefoundry::unit_id<tilefoundry::TopologyLevel::thread>();
    for (int at = first; at < rows * columns; at += threads) {
        C sum = 0;
        for (int k = 0; k < depth; ++k)
            sum += a[at / columns * depth + k] * b[k * columns + at % columns];
        c[at] = sum;
    }
}
