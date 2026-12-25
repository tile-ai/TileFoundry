/// Explicit tensor-map transfers. Lowering establishes their operand contracts.
#pragma once

namespace detail::tensor_map {

template <class Tensor> __device__ auto shared_pointer(Tensor const &tensor) {
    auto local = tilefoundry::local_tensor(tensor);
    auto pointer = local.data();
    if constexpr (cute::is_composed_layout<
                      cute::remove_cvref_t<decltype(local.layout())>>::value)
        return cute::raw_pointer_cast(pointer + local.layout().offset());
    else
        return cute::raw_pointer_cast(pointer);
}

template <size_t... Is>
__device__ void load(CUtensorMap const &map, int start, void *shared,
                     uint64_t *bar, std::index_sequence<Is...>) {
    cute::SM90_TMA_LOAD::copy(&map, bar, 0, shared, start, (int(Is) * 0)...);
}

template <class Op, size_t... Is>
__device__ void store(CUtensorMap const &map, int start, void const *shared,
                      std::index_sequence<Is...>) {
    Op::copy(&map, shared, start, (int(Is) * 0)...);
}

template <class ExecutionMesh, int Rank, class Op, class Shared>
__device__ void complete_store(CUtensorMap const &map, int start,
                               Shared const &shared) {
    if (copy_async_bulk_impl::first_thread<ExecutionMesh>()) {
        store<Op>(map, start, shared_pointer(shared),
                  std::make_index_sequence<Rank - 1>{});
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
    ops::sync(ExecutionMesh{});
}

}

/// Load one box and finish its transaction on the first thread's warp word.
template <class ExecutionMesh, int Rank, class Shared>
__device__ void copy_async_tensor_tx(CUtensorMap const &map, int start,
                                     Shared const &shared, uint64_t *words) {
    if (copy_async_bulk_impl::first_thread<ExecutionMesh>()) {
        auto *bar =
            words + int(tilefoundry::unit_id<TopologyLevel::thread>()) / 32;
        auto address = copy_async_bulk_impl::smem_addr(bar);
        auto local = tilefoundry::local_tensor(shared);
        using Element = cute::remove_cvref_t<decltype(local(0))>;
        unsigned bytes = unsigned(cute::size(local)) * sizeof(Element);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(address)
                     : "memory");
        asm volatile(
            "{ .reg .b64 state; mbarrier.arrive.expect_tx.shared::cta.b64 "
            "state, [%0], %1; }" ::"r"(address),
            "r"(bytes)
            : "memory");
        detail::tensor_map::load(map, start,
                                 detail::tensor_map::shared_pointer(shared),
                                 bar, std::make_index_sequence<Rank - 1>{});
        int complete;
        do {
            asm volatile(
                "{ .reg .pred done; mbarrier.try_wait.parity.shared::cta.b64 "
                "done, [%1], 0; "
                "selp.b32 %0, 1, 0, done; }"
                : "=r"(complete)
                : "r"(address)
                : "memory");
        } while (!complete);
        asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(address)
                     : "memory");
    }
    ops::sync(ExecutionMesh{});
}

/// Finish the global store before the executing mesh proceeds.
template <class ExecutionMesh, int Rank, class Shared>
__device__ void copy_async_tensor_store(CUtensorMap const &map, int start,
                                        Shared const &shared) {
    detail::tensor_map::complete_store<ExecutionMesh, Rank,
                                       cute::SM90_TMA_STORE>(map, start,
                                                             shared);
}

/// Finish the global reduction before the executing mesh proceeds.
template <class ExecutionMesh, int Rank, class Shared>
__device__ void copy_reduce_async_tensor_store(CUtensorMap const &map,
                                               int start,
                                               Shared const &shared) {
    detail::tensor_map::complete_store<ExecutionMesh, Rank,
                                       cute::SM90_TMA_REDUCE_ADD>(map, start,
                                                                  shared);
}
