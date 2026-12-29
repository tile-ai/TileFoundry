#pragma once

#include "all_reduce.cuh"
#include "matmul.cuh"

/// ``c = a @ b`` on both cards, where each card holds half of the columns of
/// ``a`` and half of the rows of ``b``. Mesh axis 0 is the cards.
///
/// A CTA keeps its sum over the own half in shared memory, and ``add_block``
/// adds the sum of the other card.
template <class A, class B, class Buf, class Flag, class C>
CUTE_DEVICE void matmul_reduce(A const &a, B const &b, Buf const &buf,
                               Flag const &flag, C const &c) {
    auto const other = cute::make_tuple(cute::Int<0>{}, peer());
    auto const own_part = tilefoundry::local_tensor(a);
    auto const factor = tilefoundry::local_tensor(b);
    auto const result = tilefoundry::local_tensor(c);
    using element = typename decltype(result)::value_type;
    constexpr int size = decltype(cute::size(result))::value;
    constexpr int columns = decltype(cute::size<2>(result))::value;
    __shared__ element part[size];
    matmul(size / columns, int(cute::size(factor)) / columns, columns,
           own_part.data().get(), factor.data().get(), part);
    __syncthreads();
    add_block(size, part, tilefoundry::local_tensor(buf).data().get(),
              tilefoundry::local_tensor(buf.remote(other)).data().get(),
              result.data().get(), tilefoundry::local_tensor(flag),
              tilefoundry::local_tensor(flag.remote(other)));
}
