/// CUDA elementwise implementation included in tilefoundry::ops.
#pragma once

namespace elementwise_impl {

/// Whether ``Layout`` numbers one run of adjacent elements, last mode fastest.
/// Use a static extent of two to check a dynamic outermost mode, since CuTe
/// cannot coalesce that mode when its extent is dynamic.
template <class Layout> CUTE_HOST_DEVICE constexpr bool is_one_run() {
    if constexpr (cute::is_composed_layout<Layout>::value) {
        return false;
    } else {
        using Flat = decltype(reverse(cute::flatten(std::declval<Layout>())));
        constexpr int outer = Flat::rank - 1;
        using Outer = decltype(cute::shape<outer>(std::declval<Flat>()));
        using Extent = cute::conditional_t<cute::is_static<Outer>::value, Outer,
                                           cute::Int<2>>;
        using Run = decltype(cute::coalesce(cute::make_layout(
            cute::replace<outer>(cute::wrap(cute::shape(std::declval<Flat>())),
                                 Extent{}),
            cute::wrap(cute::stride(std::declval<Flat>())))));
        return Run::rank == 1 &&
               cute::is_constant<1, decltype(cute::stride<0>(
                                        std::declval<Run>()))>::value;
    }
}

/// Apply one callable over the destination's local domain.
struct Elementwise {
    template <class Fn, class TOut, class... TIn>
    __device__ void operator()(TOut &dst, Fn fn, TIn const &...src) const {
        auto &&d = tilefoundry::local_tensor(dst);
        using D = cute::remove_cvref_t<decltype(d)>;
        if constexpr (sizeof...(TIn) == 0 &&
                      is_one_run<typename D::layout_type>()) {
            for (int i = 0; i < int(cute::size(d)); ++i)
                d.data()[i] = fn();
        } else {
            for (int i = 0; i < int(cute::size(d)); ++i)
                d(i) = fn(tilefoundry::local_tensor(src)(i)...);
        }
    }
};

}
