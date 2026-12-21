/// CUDA bulk asynchronous copy internals.
#pragma once

namespace copy_async_bulk_impl {

__device__ inline uint32_t smem_addr(void const *ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

template <class T>
inline constexpr bool one_run_v = [] {
    using L = typename cute::remove_cvref_t<T>::layout_type;
    return cute::is_static<L>::value && decltype(cute::cosize(L{}))::value ==
                                            decltype(cute::size(L{}))::value;
}();

template <class T>
using elem_t = cute::remove_cvref_t<decltype(tilefoundry::local_tensor(
    std::declval<T const &>())(0))>;

/// Two coalesced plain layouts compare by value, so a static integer of
/// another type that holds the same number matches. Any other pair, such as
/// a swizzled layout, matches only a layout of its own type.
template <class SA, class DA, class SB, class DB>
CUTE_HOST_DEVICE constexpr bool same_offsets(cute::Layout<SA, DA> const &a,
                                             cute::Layout<SB, DB> const &b) {
    return a == b;
}

template <class A, class B>
CUTE_HOST_DEVICE constexpr bool same_offsets(A const &, B const &) {
    return std::is_same_v<A, B>;
}

/// Whether two static runs of one length put each coordinate at the same
/// offset. The bulk tier copies bytes in memory order and the element path
/// pairs coordinates, so only then do the two agree. Views that are not such
/// runs answer true and are refused by their own check.
template <class S, class D>
inline constexpr bool same_order_v = [] {
    if constexpr (one_run_v<S> && one_run_v<D> &&
                  copy_impl::same_slice_size<S, D>())
        return same_offsets(
            cute::coalesce(typename cute::remove_cvref_t<S>::layout_type{}),
            cute::coalesce(typename cute::remove_cvref_t<D>::layout_type{}));
    else
        return true;
}();

template <class T> CUTE_HOST_DEVICE constexpr bool leaves_tile_whole() {
    if constexpr (tilefoundry::ShardTensorLike<T>)
        return detail::shard_layout_is_full_broadcast<
            typename cute::remove_cvref_t<T>::shard_layout_type>();
    else
        return true;
}

template <class Src, class Dst>
CUTE_HOST_DEVICE constexpr void check_operands() {
    using s_view = tilefoundry::local_view_t<Src>;
    using d_view = tilefoundry::local_view_t<Dst>;
    static_assert(leaves_tile_whole<Src>() && leaves_tile_whole<Dst>(),
                  "ops::copy_async_bulk: both operands must leave the tile "
                  "whole on every "
                  "unit");
    static_assert(one_run_v<s_view> && one_run_v<d_view>,
                  "ops::copy_async_bulk: both projected views must be one "
                  "static unbroken run");
    static_assert(same_order_v<s_view, d_view>,
                  "ops::copy_async_bulk: both projected views must put each "
                  "coordinate at the same offset");
    static_assert(
        std::is_same_v<elem_t<Src>, elem_t<Dst>>,
        "ops::copy_async_bulk: both operands need the same element type");
    static_assert(copy_impl::same_slice_size<s_view, d_view>(),
                  "ops::copy_async_bulk: the two projected views must hold the "
                  "same number of "
                  "elements");
}

/// Whether the calling thread is the thread of ``ExecutionMesh``'s first unit.
/// Every CTA of the mesh holds one, so the copy is issued and ``bar`` is
/// arrived on once per CTA, by a thread that runs this op.
template <class ExecutionMesh> __device__ inline bool first_thread() {
    return int(tilefoundry::unit_id<tilefoundry::TopologyLevel::thread>()) ==
           tilefoundry::detail::first_id<tilefoundry::TopologyLevel::thread>(
               ExecutionMesh{});
}

/// Each thread of ``ExecutionMesh`` copies every ``units``-th element, then
/// the mesh syncs and its first thread arrives on ``bar``.
template <class ExecutionMesh> struct Strided {
    template <class Src, class Dst>
    __device__ void operator()(Src const &src, Dst &dst, uint64_t *bar) const {
        auto s = tilefoundry::local_tensor(src);
        auto &&d = tilefoundry::local_tensor(dst);
        constexpr int units = int(
            cute::size(tilefoundry::detail::topology_mode<
                       tilefoundry::TopologyLevel::thread>(ExecutionMesh{})));
        const int n = int(cute::size(d));
        const int lane =
            int(tilefoundry::unit_id<tilefoundry::TopologyLevel::thread>()) -
            tilefoundry::detail::first_id<tilefoundry::TopologyLevel::thread>(
                ExecutionMesh{});
        for (int i = lane; i < n; i += units)
            d(i) = static_cast<cute::remove_cvref_t<decltype(d(0))>>(s(i));
        __threadfence_block();
        ops::sync(ExecutionMesh{});
        if (first_thread<ExecutionMesh>())
            asm volatile("{\n"
                         "  .reg .b64 state;\n"
                         "  mbarrier.arrive.shared::cta.b64 state, [%0];\n"
                         "}\n" ::"r"(smem_addr(bar)));
    }
};

template <class ExecutionMesh> struct Bulk {
    template <class Src, class Dst>
    __device__ void operator()(Src const &src, Dst &dst, uint64_t *bar) const {
        auto s = tilefoundry::local_tensor(src);
        auto &&d = tilefoundry::local_tensor(dst);
        using elem = cute::remove_cvref_t<decltype(d(0))>;
        constexpr bool static_layout = cute::is_static<
            typename cute::remove_cvref_t<decltype(cute::layout(s))>>::value;
        const unsigned bytes =
            unsigned(int(cute::size(s))) * unsigned(sizeof(elem));
        constexpr unsigned static_bytes =
            static_layout
                ? unsigned(int(cute::size(typename cute::remove_cvref_t<
                                          decltype(cute::layout(s))>{}))) *
                      unsigned(sizeof(elem))
                : 0u;
        if constexpr (static_layout && ((static_bytes & 15u) != 0u)) {
            Strided<ExecutionMesh>{}(src, dst, bar);
            return;
        } else if constexpr (!static_layout) {
            if ((bytes & 15u) != 0u) {
                Strided<ExecutionMesh>{}(src, dst, bar);
                return;
            }
        }
        if (first_thread<ExecutionMesh>()) {
            asm volatile(
                "{\n"
                "  .reg .b64 state;\n"
                "  mbarrier.arrive.expect_tx.shared::cta.b64 state, [%0], %1;\n"
                "}\n" ::"r"(smem_addr(bar)),
                "r"(bytes));
            asm volatile(
                "cp.async.bulk.shared::cluster.global"
                ".mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                    smem_addr(&d(0))),
                "l"(&s(0)), "r"(bytes), "r"(smem_addr(bar))
                : "memory");
        }
    }
};

}
