/// CuTe WGMMA instructions and descriptors in the IR's element units.
#pragma once

namespace detail::wgmma {

template <class T> CUTE_HOST_DEVICE constexpr auto reverse_mode(T const &mode) {
    if constexpr (cute::is_tuple<T>::value)
        return cute::transform(cute::reverse(mode), [](auto const &part) {
            return reverse_mode(part);
        });
    else
        return mode;
}

template <class Shape, class Stride>
CUTE_HOST_DEVICE constexpr auto
plain(cute::Layout<Shape, Stride> const &layout) {
    return layout;
}

template <class Swizzle, class Offset, class Layout>
CUTE_HOST_DEVICE constexpr auto
plain(cute::ComposedLayout<Swizzle, Offset, Layout> const &layout) {
    return layout.layout_b();
}

template <int Bytes, class Layout>
CUTE_HOST_DEVICE constexpr auto byte_swizzle(Layout const &) {
    return cute::Swizzle<0, 4, 3>{};
}

template <int Bytes, class Swizzle, class Offset, class Layout>
CUTE_HOST_DEVICE constexpr auto
byte_swizzle(cute::ComposedLayout<Swizzle, Offset, Layout> const &layout) {
    return cute::downcast<Bytes>(layout.layout_a());
}

template <cute::SM90::GMMA::Major Major, bool B, class Tensor>
__device__ __forceinline__ uint64_t descriptor(Tensor const &tensor) {
    auto local = tilefoundry::local_tensor(tensor);
    using Element = typename cute::remove_cvref_t<decltype(local)>::value_type;
    auto layout = plain(local.layout());
    auto shapes = cute::transform(
        layout.shape(), [](auto const &mode) { return reverse_mode(mode); });
    auto strides = cute::transform(
        layout.stride(), [](auto const &mode) { return reverse_mode(mode); });
    auto ordered = [&] {
        if constexpr (B)
            return cute::make_layout(cute::reverse(shapes),
                                     cute::reverse(strides));
        else
            return cute::make_layout(shapes, strides);
    }();
    auto pointer =
        cute::make_smem_ptr(detail::shared_pointer(tensor),
                            byte_swizzle<sizeof(Element)>(local.layout()));
    auto view = cute::make_tensor(pointer, ordered);
    return cute::SM90::GMMA::make_gmma_desc<Major>(view);
}

/// The accumulator's two fastest register modes exchange places in CuTe.
CUTE_HOST_DEVICE constexpr int accumulator_index(int index) {
    return (index & ~3) | ((index & 1) << 1) | ((index & 2) >> 1);
}

template <int Register, class Tensor>
__device__ __forceinline__ uint32_t a_register(Tensor const &tensor) {
    auto local = tilefoundry::local_tensor(tensor);
    using Element = typename cute::remove_cvref_t<decltype(local)>::value_type;
    constexpr int per_register = 4 / sizeof(Element);
    uint32_t result = 0;
    CUTE_UNROLL
    for (int part = 0; part < per_register; ++part) {
        int index = Register % 2 + 2 * part + (Register / 2) * 2 * per_register;
        uint32_t bits = 0;
        __builtin_memcpy(&bits, &local.data()[index], sizeof(Element));
        result |= bits << (8 * sizeof(Element) * part);
    }
    return result;
}

template <class Op, class A, class C, size_t... Is>
__device__ __forceinline__ void issue(A const &a, uint64_t b, C &c,
                                      std::index_sequence<Is...>) {
    auto data = tilefoundry::local_tensor(c).data();
    if constexpr (std::extent_v<typename Op::ARegisters> == 1)
        Op::fma(a, b, data[accumulator_index(Is)]...);
    else
        Op::fma(a_register<0>(a), a_register<1>(a), a_register<2>(a),
                a_register<3>(a), b, data[accumulator_index(Is)]...);
}

}

/// Issue one asynchronous ``c += a @ b``; the surrounding TIR supplies group
/// steps.
template <class Op, cute::SM90::GMMA::Major AMajor,
          cute::SM90::GMMA::Major BMajor, class A, class B, class C>
__device__ __forceinline__ void wgmma(A const &a, B const &b, C &c) {
    auto rhs = detail::wgmma::descriptor<BMajor, true>(b);
    constexpr auto count = std::extent_v<typename Op::CRegisters>;
    if constexpr (std::extent_v<typename Op::ARegisters> == 1) {
        auto lhs = detail::wgmma::descriptor<AMajor, false>(a);
        detail::wgmma::issue<Op>(lhs, rhs, c,
                                 std::make_index_sequence<count>{});
    } else {
        detail::wgmma::issue<Op>(a, rhs, c, std::make_index_sequence<count>{});
    }
}
