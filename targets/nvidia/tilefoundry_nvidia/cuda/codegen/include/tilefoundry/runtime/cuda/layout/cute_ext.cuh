/// What CuTe leaves out. Included in-context from runtime.cuh inside
/// namespace tilefoundry.
#pragma once

/// A layout with its modes in the other order; ``cute::reverse`` takes a
/// tuple and a layout is two of them.
///
/// A mesh is row-major, last mesh axis fastest, and CuTe's algebra reads mode
/// zero as the fastest, so every CuTe function meaning "next to" reads a mesh
/// backwards: ``coalesce`` leaves ``(2,32):(32,1)``, 64 consecutive threads,
/// unfolded. Reverse first and CuTe is right again. Only the top-level modes
/// turn, so a nested layout is flattened first.
template <class Shape, class Stride>
CUTE_HOST_DEVICE constexpr auto reverse(cute::Layout<Shape, Stride> const &l) {
    return cute::make_layout(cute::reverse(cute::shape(l)),
                             cute::reverse(cute::stride(l)));
}

/// A swizzled layout turns the same way, the swizzle kept in front of the
/// modes it acts on.
template <class A, class O, class B>
CUTE_HOST_DEVICE constexpr auto
reverse(cute::ComposedLayout<A, O, B> const &l) {
    return cute::make_composed_layout(l.layout_a(), l.offset(),
                                      reverse(cute::flatten(l.layout_b())));
}

/// Whether ``t`` starts on a boundary of ``V`` of its elements. A layout
/// cannot say where a shard's offset or a parameter's storage offset lands,
/// so the pointer is asked.
template <int V, class View> __device__ bool starts_aligned(View const &t) {
    using value = typename cute::remove_cvref_t<View>::value_type;
    auto const *at = cute::raw_pointer_cast(t.data());
    if constexpr (cute::is_smem<cute::remove_cvref_t<View>>::value)
        return size_t(__cvta_generic_to_shared(at)) % (V * sizeof(value)) == 0;
    else
        return reinterpret_cast<uintptr_t>(at) % (V * sizeof(value)) == 0;
}
