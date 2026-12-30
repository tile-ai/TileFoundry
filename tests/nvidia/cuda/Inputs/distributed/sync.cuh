#pragma once

#include <cuda/atomic>
#include <cuda/std/chrono>

/// Tell the other card that this CTA wrote the data of ``step``. ``peer`` is
/// the counter that a CTA of the other card waits on. Each thread of the CTA
/// calls it. All that the CTA wrote before is visible after that ``wait``.
template <class Flag> CUTE_DEVICE void signal(Flag const &peer, int step) {
    __syncthreads();
    if (tilefoundry::unit_id<tilefoundry::TopologyLevel::thread>() == 0)
        cuda::atomic_ref<long long, cuda::thread_scope_system>(*peer.data())
            .store(step, cuda::memory_order_release);
}

/// Wait until the counter ``own`` reaches ``step``. Each thread of the CTA
/// calls it. A signal that does not come stops the kernel after two seconds.
template <class Flag> CUTE_DEVICE void wait(Flag const &own, int step) {
    using clock = cuda::std::chrono::system_clock;
    if (tilefoundry::unit_id<tilefoundry::TopologyLevel::thread>() == 0) {
        cuda::atomic_ref<long long, cuda::thread_scope_system> const count(
            *own.data());
        auto const limit = clock::now() + cuda::std::chrono::seconds(2);
        while (count.load(cuda::memory_order_acquire) < step)
            if (clock::now() > limit)
                __trap();
    }
    __syncthreads();
}
