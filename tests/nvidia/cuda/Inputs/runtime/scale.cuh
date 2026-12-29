#pragma once

/// Twice each element of ``a``. Each thread stages its own part in shared
/// memory.
template <class A, class Out>
CUTE_DEVICE void scale(A const &a, Out const &out) {
    auto staged = tilefoundry::make_shard_tensor(
        cute::make_tensor(cute::make_smem_ptr(
                              reinterpret_cast<float *>(tilefoundry_smem_base)),
                          a.engine.layout()),
        typename A::global_layout_type{}, a.shard_layout);
    tilefoundry::ops::copy(a, staged);
    auto mine = tilefoundry::local_tensor(staged);
    for (int i = 0; i < int(cute::size(mine)); ++i)
        mine(i) *= 2;
    tilefoundry::ops::copy(staged, out);
}
