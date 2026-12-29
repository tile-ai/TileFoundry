/// CUDA copy op implementation. Included in-context from ops/copy.cuh inside
/// namespace tilefoundry::ops.
#pragma once

namespace copy_impl {

/// The widest single CUDA copy word.
inline constexpr int max_copy_bits = 128;

/// The narrowest element supported by the block copy path.
inline constexpr int min_block_element_bits = 8;

/// The slice of a plain operand that pairs with one shard operand.
///
/// An operand with no shard layout of its own is not therefore whole for
/// every unit: when the other operand is sharded, the plain side moves
/// exactly the slice that unit owns, projected through the shard side's
/// layout, whose shape refines the shared logical domain. The projection's
/// window and origin are row-major logical steps, and the plain layout is
/// reversed before they index it, so CuTe's first-mode-fastest decode reads
/// them as the row-major index they are.
template <class T, class L, class A, class M>
CUTE_HOST_DEVICE auto local_as(T &&t,
                               tilefoundry::ShardLayout<L, A, M> const &sl) {
    auto logical =
        cute::make_layout(cute::shape(sl.layout_value), cute::GenRowMajor{});
    tilefoundry::ShardLayout<decltype(logical), A, M> as_logical{logical,
                                                                 sl.mesh_value};
    auto const plain = reverse(cute::flatten(t.layout()));
    using Plain = cute::remove_cvref_t<decltype(plain)>;
    using Index = std::conditional_t<cute::is_composed_layout<Plain>::value,
                                     unsigned, int>;
    auto const [window, origin] = tilefoundry::detail::local_layout_and_offset(
        as_logical, tilefoundry::detail::mesh_coords_as<Index>(
                        sl.mesh_value, tilefoundry::unit_ids()));
    if constexpr (cute::is_composed_layout<Plain>::value) {
        auto const &affine = plain.layout_b();
        return cute::make_tensor(
            t.data(), cute::make_composed_layout(
                          plain.layout_a(), plain.offset() + affine(origin),
                          cute::composition(affine, window)));
    } else {
        return cute::make_tensor(t.data() + plain(origin),
                                 cute::composition(plain, window));
    }
}

/// The widest of ``V`` elements, or a power of two below it, that a recast
/// splits every mode of static ``Layout`` into. CuTe recasts each mode as it
/// stands, so each stride must be a multiple or a divisor of the width. The
/// run and alignments that offer ``V`` read the layout coalesced: rows of 3
/// floats laid end to end offer 2 floats, which no mode holds.
template <int V, class Layout> CUTE_HOST_DEVICE constexpr int split_width() {
    auto strides = cute::flatten(cute::make_tuple(
        cute::stride(tilefoundry::detail::plain_layout(Layout{}))));
    return [&]<size_t... I>(std::index_sequence<I...>) {
        int w = V;
        auto fit = [&](int s) {
            s = s < 0 ? -s : s;
            while (s != 0 && w > 1 && s % w != 0 && w % s != 0)
                w /= 2;
        };
        (fit(int(cute::get<I>(strides))), ...);
        return w;
    }(std::make_index_sequence<cute::tuple_size<decltype(strides)>::value>{});
}

/// Cover one unit-stride mode with whole words. Every other mode keeps its
/// extent and starts at a word boundary.
template <int V, class Layout>
CUTE_HOST_DEVICE constexpr int exact_split_width() {
    auto strides = cute::flatten(cute::make_tuple(cute::stride(Layout{})));
    auto shapes = cute::flatten(cute::make_tuple(cute::shape(Layout{})));
    return [&]<size_t... I>(std::index_sequence<I...>) {
        int width = V;
        int contiguous_modes = 0;
        auto fit = [&](int stride, int extent) {
            if (stride < 0 ||
                (stride == 1 && extent > 1 && ++contiguous_modes > 1)) {
                width = 1;
                return;
            }
            for (; stride > 0 && width > 1; width /= 2) {
                if (stride % width == 0)
                    break;
                if (width % stride == 0 && (stride == 1 || extent <= 1) &&
                    extent % (width / stride) == 0)
                    break;
            }
        };
        (fit(int(cute::get<I>(strides)), int(cute::get<I>(shapes))), ...);
        return width;
    }(std::make_index_sequence<cute::tuple_size<decltype(strides)>::value>{});
}

/// Bits in the widest move CuTe can make for two static views: their common
/// run and both alignments, up to 16 bytes, narrowed to what every mode of
/// both splits into. One element when there is none.
template <class SView, class DView> CUTE_HOST_DEVICE constexpr int move_bits() {
    using S = cute::remove_cvref_t<SView>;
    using D = cute::remove_cvref_t<DView>;
    constexpr int element = int(cute::sizeof_bits_v<typename D::value_type>);
    constexpr int run = int(decltype(cute::max_common_vector(
        std::declval<S const &>(), std::declval<D const &>()))::value);
    if constexpr (run <= 1) {
        return element;
    } else {
        constexpr int bits = int(
            decltype(cute::gcd(cute::Int<run * element>{},
                               cute::max_alignment(std::declval<S const &>()),
                               cute::max_alignment(std::declval<D const &>()),
                               cute::Int<max_copy_bits>{}))::value);
        return element *
               split_width<
                   split_width<bits / element, typename S::layout_type>(),
                   typename D::layout_type>();
    }
}

/// The greatest common divisor of a static layout's strides, which divides
/// every offset it gives; 0 when it gives offset 0 alone.
template <class Layout>
CUTE_HOST_DEVICE constexpr int stride_gcd(Layout const &layout) {
    auto strides =
        cute::flatten(cute::make_tuple(cute::stride(cute::filter(layout))));
    return [&]<size_t... I>(std::index_sequence<I...>) {
        int g = 0;
        ((g = int(cute::gcd(g, int(cute::get<I>(strides)) < 0
                                   ? -int(cute::get<I>(strides))
                                   : int(cute::get<I>(strides))))),
         ...);
        return g;
    }(std::make_index_sequence<cute::tuple_size<decltype(strides)>::value>{});
}

/// What divides, in elements, where each unit's slice of ``T`` begins in its
/// whole tensor: 0 when every slice begins at its start, -1 when nothing
/// static says. A swizzled shard keeps its offset inside the layout.
template <class T> CUTE_HOST_DEVICE constexpr int slice_step() {
    using t_t = cute::remove_cvref_t<T>;
    if constexpr (!tilefoundry::detail::is_shard_tensor<t_t>::value) {
        return 0;
    } else {
        using SL = typename t_t::shard_layout_type;
        using O = decltype(tilefoundry::detail::origin_layout(
            std::declval<SL const &>()));
        if constexpr (tilefoundry::shard_layout_is_composed_v<SL> ||
                      !cute::is_static<O>::value)
            return -1;
        else if constexpr (tilefoundry::detail::shard_layout_is_full_broadcast<
                               SL>())
            return 0;
        else
            return stride_gcd(O{});
    }
}

/// The same for the slice ``local_as`` cuts from plain ``T`` through ``SL``.
/// ``plain`` need not add up along the mesh axes, so each distinct origin
/// is counted; -1 past 4096 of them.
template <class T, class SL> CUTE_HOST_DEVICE constexpr int projected_step() {
    using t_t = cute::remove_cvref_t<T>;
    using Plain =
        decltype(reverse(cute::flatten(std::declval<t_t const &>().layout())));
    using Logical = decltype(cute::make_layout(
        cute::shape(typename SL::layout{}), cute::GenRowMajor{}));
    using AsLogical = tilefoundry::ShardLayout<Logical, typename SL::attrs,
                                               typename SL::mesh>;
    using O = decltype(tilefoundry::detail::origin_layout(
        std::declval<AsLogical const &>()));
    if constexpr (cute::is_composed_layout<Plain>::value ||
                  !cute::is_static<Plain>::value ||
                  !cute::is_static<O>::value) {
        return -1;
    } else {
        constexpr auto origins = cute::filter(O{});
        constexpr int n = int(cute::size(origins));
        if constexpr (n > 4096) {
            return -1;
        } else {
            int g = 0;
            for (int i = 0; i < n; ++i) {
                int const at = int(Plain{}(origins(i)));
                g = int(cute::gcd(g, at < 0 ? -at : at));
            }
            return g;
        }
    }
}

/// The widest power of two up to ``V`` that divides every known step.
template <int V, int SrcStep, int DstStep>
CUTE_HOST_DEVICE constexpr int stepped_width() {
    int w = V;
    for (int step : {SrcStep, DstStep})
        while (step > 0 && w > 1 && step % w != 0)
            w /= 2;
    return w;
}

/// A divisible offset preserves the whole tensor's alignment at the slice.
template <int Width, int Step, class Base, class View>
__device__ bool slice_aligned(Base const &base, View const &view) {
    if constexpr (Step >= 0)
        return starts_aligned<Width>(base);
    else
        return starts_aligned<Width>(view);
}

/// Filtered views moved as wide as the slices' steps and both starts allow.
template <int SrcStep, int DstStep, class SBase, class DBase, class SView,
          class DView>
__device__ void move_vectors(SBase const &sb, DBase const &db, SView const &s,
                             DView &&d) {
    using S = cute::remove_cvref_t<SView>;
    using D = cute::remove_cvref_t<DView>;
    constexpr int element = int(cute::sizeof_bits_v<typename D::value_type>);
    constexpr int width =
        stepped_width<move_bits<S, D>() / element, SrcStep, DstStep>();
    if constexpr (width > 1) {
        if (slice_aligned<width, SrcStep>(sb, s) &&
            slice_aligned<width, DstStep>(db, d)) {
            using Wide =
                cute::AutoVectorizingCopyWithAssumedAlignment<width * element>;
            cute::copy(Wide{}, s, d);
            return;
        }
    }
    cute::copy(cute::AutoVectorizingCopyWithAssumedAlignment<8>{}, s, d);
}

/// CuTe's slice decay assumes the offset is clear in both swizzle bands.
template <class L> CUTE_HOST_DEVICE constexpr bool needs_block_copy() {
    if constexpr (!cute::is_composed_layout<L>::value) {
        return false;
    } else {
        using A = cute::remove_cvref_t<decltype(L{}.layout_a())>;
        using O = cute::remove_cvref_t<decltype(L{}.offset())>;
        if constexpr (requires { A::swizzle_code; } &&
                      cute::is_static<O>::value)
            return (int(O{}) & A::swizzle_code) != 0;
        else
            return true;
    }
}

/// A swizzle preserves its low bits. A whole aligned block within those
/// bits maps to one contiguous block, even when its higher bits move.
/// The word's bit count bounds its element count even for one-bit elements.
template <class L> CUTE_HOST_DEVICE constexpr int block_limit() {
    constexpr int max_copy_elements = max_copy_bits;
    if constexpr (!cute::is_composed_layout<L>::value) {
        return max_copy_elements;
    } else {
        using A = cute::remove_cvref_t<decltype(L{}.layout_a())>;
        using O = cute::remove_cvref_t<decltype(L{}.offset())>;
        if constexpr (requires { A::num_base; }) {
            constexpr int max_low_bits =
                cute::bit_width(unsigned(max_copy_elements)) - 1;
            constexpr int low = 1 << cute::min(A::num_base, max_low_bits);
            if constexpr (cute::is_static<O>::value)
                return int(cute::gcd(low, int(O{})));
            else
                return low;
        } else {
            return 1;
        }
    }
}

/// Word-scaled swizzles require alignment of both the base and the offset.
template <int Width, int Step, class Base, class View>
__device__ bool block_aligned(Base const &base, View const &view) {
    using L = typename View::layout_type;
    if constexpr (cute::is_composed_layout<L>::value)
        return int(view.layout().offset()) % Width == 0 &&
               starts_aligned<Width>(view);
    else
        return slice_aligned<Width, Step>(base, view);
}

/// Scale the affine layout and swizzle to units of one aligned word.
template <int Width, class Word, class View>
CUTE_HOST_DEVICE auto block_view(View const &view) {
    using L = typename View::layout_type;
    if constexpr (cute::is_composed_layout<L>::value) {
        auto const &l = view.layout();
        using Element = cute::copy_cv_t<typename View::element_type, Word>;
        return cute::make_tensor(
            cute::recast_ptr<Element>(view.data()),
            cute::make_composed_layout(cute::upcast<Width>(l.layout_a()),
                                       int(l.offset()) / Width,
                                       cute::upcast<Width>(l.layout_b())));
    } else {
        return cute::recast<Word>(view);
    }
}

/// Copy whole aligned words through the scaled layouts, or individual
/// elements when a common word cannot be formed.
template <int SrcStep, int DstStep, class SBase, class DBase, class SView,
          class DView>
__device__ void move_blocks(SBase const &sb, DBase const &db, SView const &s,
                            DView &d) {
    using SL = typename SView::layout_type;
    using DL = typename DView::layout_type;
    using SA = decltype(tilefoundry::detail::plain_layout(SL{}));
    using DA = decltype(tilefoundry::detail::plain_layout(DL{}));
    using Value = typename DView::value_type;
    constexpr int bits = int(cute::sizeof_bits_v<Value>);
    if constexpr (cute::is_same_v<typename SView::value_type, Value> &&
                  cute::is_static<SA>::value && cute::is_static<DA>::value &&
                  bits >= min_block_element_bits && bits < max_copy_bits &&
                  block_limit<SL>() > 1 && block_limit<DL>() > 1) {
        constexpr int run =
            int(decltype(cute::max_common_vector(SA{}, DA{}))::value);
        constexpr int limit = int(cute::gcd(
            run, max_copy_bits / bits, block_limit<SL>(), block_limit<DL>()));
        constexpr int width = stepped_width<
            exact_split_width<exact_split_width<limit, SA>(), DA>(), SrcStep,
            DstStep>();
        if constexpr (width > 1) {
            if (block_aligned<width, SrcStep>(sb, s) &&
                block_aligned<width, DstStep>(db, d)) {
                using Word = cute::uint_bit_t<width * bits>;
                auto source = block_view<width, Word>(s);
                auto destination = block_view<width, Word>(d);
                cute::copy_if(cute::constant_fn<cute::true_type>{}, source,
                              destination);
                return;
            }
        }
    }
    cute::copy_if(cute::constant_fn<cute::true_type>{}, s, d);
}

/// Copy only as wide as the slice layout and its pointer alignment permit.
template <int SrcStep, int DstStep, class SBase, class DBase, class SView,
          class DView>
__device__ void move_slice(SBase const &sb, DBase const &db, SView const &s,
                           DView &d) {
    using S = cute::remove_cvref_t<SView>;
    using D = cute::remove_cvref_t<DView>;
    if constexpr (needs_block_copy<typename S::layout_type>() ||
                  needs_block_copy<typename D::layout_type>()) {
        move_blocks<SrcStep, DstStep>(sb, db, s, d);
    } else if constexpr (!cute::is_static<typename S::layout_type>::value ||
                         !cute::is_static<typename D::layout_type>::value ||
                         cute::sizeof_bits_v<typename D::value_type> < 8) {
        cute::copy(s, d);
    } else if constexpr (cute::is_constant<true,
                                           decltype(cute::size(s) ==
                                                    cute::size(d))>::value) {
        auto const null = cute::nullspace(d.layout());
        auto dn = cute::zipped_divide(d, null);
        auto sn = cute::zipped_divide(s, null);
        CUTE_STATIC_ASSERT_V(
            cute::cosize<0>(sn.layout()) == cute::Int<1>{},
            "ops::copy: ambiguous race on a broadcast destination");
        move_vectors<SrcStep, DstStep>(sb, db, sn(cute::Int<0>{}, cute::_),
                                       dn(cute::Int<0>{}, cute::_));
    } else {
        move_vectors<SrcStep, DstStep>(sb, db, s, d);
    }
}

/// The tensor over the whole of ``t``'s storage, before a unit's offset.
template <class T> __device__ auto const &whole(T const &t) {
    if constexpr (tilefoundry::ShardTensorLike<T>)
        return t.engine;
    else
        return t;
}

/// Whether a mesh names the thread topology.
template <class L, TopologyLevel... Topos>
CUTE_HOST_DEVICE constexpr bool names_threads(Mesh<L, Topos...> const &) {
    return (false || ... || (Topos == TopologyLevel::thread));
}

/// Whether every thread of a CTA holds the whole of ``T``, as its mesh names no
/// threads and splits nothing: a thread then reads ``T`` as a plain tensor.
template <class T> CUTE_HOST_DEVICE constexpr bool threads_share_whole() {
    if constexpr (tilefoundry::ShardTensorLike<T>) {
        using SL = typename cute::remove_cvref_t<T>::shard_layout_type;
        return tilefoundry::detail::shard_layout_is_full_broadcast<SL>() &&
               !names_threads(typename SL::mesh{});
    } else {
        return false;
    }
}

/// ``copy`` is ``move_slice`` with the operands resolved to this slice first.
struct Copy {
    template <class TSrc, class TDst>
    __device__ void operator()(TSrc const &src, TDst &dst) const {
        if constexpr (threads_share_whole<TSrc>()) {
            (*this)(src.engine, dst);
        } else if constexpr (threads_share_whole<TDst>()) {
            (*this)(src, dst.engine);
        } else if constexpr (tilefoundry::ShardTensorLike<TSrc> &&
                             !tilefoundry::ShardTensorLike<TDst>) {
            auto &&s = tilefoundry::local_tensor(src);
            auto d = local_as(dst, src.shard_layout);
            using SL = typename cute::remove_cvref_t<TSrc>::shard_layout_type;
            move_slice<slice_step<TSrc>(), projected_step<TDst, SL>()>(
                whole(src), whole(dst), s, d);
        } else if constexpr (!tilefoundry::ShardTensorLike<TSrc> &&
                             tilefoundry::ShardTensorLike<TDst>) {
            auto s = local_as(src, dst.shard_layout);
            auto &&d = tilefoundry::local_tensor(dst);
            using SL = typename cute::remove_cvref_t<TDst>::shard_layout_type;
            move_slice<projected_step<TSrc, SL>(), slice_step<TDst>()>(
                whole(src), whole(dst), s, d);
        } else if constexpr (!tilefoundry::ShardTensorLike<TSrc> &&
                             !tilefoundry::ShardTensorLike<TDst>) {
            auto s = cute::make_tensor(src.data(),
                                       reverse(cute::flatten(src.layout())));
            auto d = cute::make_tensor(dst.data(),
                                       reverse(cute::flatten(dst.layout())));
            move_slice<slice_step<TSrc>(), slice_step<TDst>()>(
                whole(src), whole(dst), s, d);
        } else {
            auto &&s = tilefoundry::local_tensor(src);
            auto &&d = tilefoundry::local_tensor(dst);
            move_slice<slice_step<TSrc>(), slice_step<TDst>()>(
                whole(src), whole(dst), s, d);
        }
    }
};

/// Whether two projected views hold the same number of elements.
template <class SView, class DView>
CUTE_HOST_DEVICE constexpr bool same_slice_size() {
    using SL = typename cute::remove_cvref_t<SView>::layout_type;
    using DL = typename cute::remove_cvref_t<DView>::layout_type;
    if constexpr (!cute::is_static<SL>::value || !cute::is_static<DL>::value)
        return true;
    else
        return int(decltype(cute::size(SL{}))::value) ==
               int(decltype(cute::size(DL{}))::value);
}

/// Bytes in the largest common asynchronous move: a power of two up to 16
/// that divides the common run and that every mode of both views splits
/// into, so the moves cover the two slices exactly.
template <class SView, class DView>
CUTE_HOST_DEVICE constexpr int async_bytes() {
    using SL = typename cute::remove_cvref_t<SView>::layout_type;
    using DL = typename cute::remove_cvref_t<DView>::layout_type;
    using elem = typename cute::remove_cvref_t<DView>::value_type;
    if constexpr (!cute::is_static<SL>::value || !cute::is_static<DL>::value) {
        return int(sizeof(elem));
    } else {
        constexpr int run = int(
            decltype(cute::gcd(cute::max_common_vector(SL{}, DL{}),
                               cute::gcd(cute::max_alignment(SL{}),
                                         cute::max_alignment(DL{}))))::value);
        constexpr int size = int(sizeof(elem));
        constexpr int whole = int(decltype(cute::gcd(cute::Int<run * size>{},
                                                     cute::Int<16>{}))::value);
        return size * split_width<split_width<whole / size, SL>(), DL>();
    }
}

/// The same move, issued asynchronously.
struct CopyAsync {
    template <class TSrc, class TDst>
    __device__ void operator()(TSrc const &src, TDst &dst) const {
        auto &&source = tilefoundry::local_tensor(src);
        auto &&destination = tilefoundry::local_tensor(dst);
        auto s = cute::make_tensor(source.data(),
                                   reverse(cute::flatten(source.layout())));
        auto d = cute::make_tensor(
            destination.data(), reverse(cute::flatten(destination.layout())));
        using value_type =
            typename cute::remove_cvref_t<decltype(d)>::value_type;
        constexpr int bytes = async_bytes<decltype(s), decltype(d)>();
        static_assert(bytes > int(sizeof(value_type)) && bytes >= 4,
                      "ops::copy_async: these two views share no run wide "
                      "enough for cp.async");
        static_assert(
            same_slice_size<decltype(s), decltype(d)>(),
            "ops::copy_async: the two projected slices must hold the same "
            "number of elements");
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
        auto s_v = cute::recast<cute::uint_bit_t<bytes * 8>>(s);
        auto d_v = cute::recast<cute::uint_bit_t<bytes * 8>>(d);
        const int nv = int(cute::size(s_v));
        for (int i = 0; i < nv; ++i)
            __pipeline_memcpy_async(&d_v(i), &s_v(i), bytes);
#else
        static_assert(dependent_false_v<TSrc>,
                      "ops::copy_async: cp.async requires sm_80 or newer");
#endif
    }
};

/// Gather complete rows, distributing destination vectors over the issuer mesh.
template <class ExecutionMesh, bool HasFill, int bytes>
struct CopyIndexedAsync {
    template <class TSrc, class TDst, class TIndex, class TFill>
    __device__ void operator()(TSrc const &src, TDst &dst, TIndex const &index,
                               TFill fill) const {
        auto &&s = tilefoundry::local_tensor(src);
        auto &&d = tilefoundry::local_tensor(dst);
        auto &&idx = tilefoundry::local_tensor(index);
        constexpr int srank = decltype(cute::rank(s))::value;
        constexpr int drank = decltype(cute::rank(d))::value;
        static_assert(srank >= 2 && drank == srank,
                      "indexed copy_async requires a row with inner modes");
        auto rows_s = cute::group_modes<1, srank>(s);
        auto rows_d = cute::group_modes<1, drank>(d);
        auto row_s = rows_s(0, cute::_);
        auto row_d = rows_d(0, cute::_);
        using value_type =
            typename cute::remove_cvref_t<decltype(d)>::value_type;
        static_assert(
            bytes == 4 || bytes == 8 || bytes == 16,
            "indexed copy_async needs an aligned 4, 8, or 16 byte row vector");
        constexpr int V = bytes / int(sizeof(value_type));
        constexpr auto threads = tilefoundry::detail::topology_mode<
            tilefoundry::TopologyLevel::thread>(ExecutionMesh{});
        constexpr int units = int(cute::size(threads));
        const int lane =
            int(threadIdx.x) -
            tilefoundry::detail::first_id<tilefoundry::TopologyLevel::thread>(
                ExecutionMesh{});
        auto row_vectors = cute::recast<cute::uint_bit_t<bytes * 8>>(row_d);
        const int vectors_per_row = int(cute::size(row_vectors));
        const int vectors = int(cute::size<0>(rows_d)) * vectors_per_row;
        for (int vector = lane; vector < vectors; vector += units) {
            const int row = vector / vectors_per_row;
            const int column = vector % vectors_per_row;
            const auto at = idx(row);
            const bool valid = at >= 0 && at < cute::size<0>(rows_s);
            auto destination = rows_d(row, cute::_);
            auto destination_vectors =
                cute::recast<cute::uint_bit_t<bytes * 8>>(destination);
            auto *target = &destination_vectors(column);
            if (!HasFill || valid || fill == TFill(0)) {
                auto selected = rows_s(valid ? at : 0, cute::_);
                auto selected_vectors =
                    cute::recast<cute::uint_bit_t<bytes * 8>>(selected);
                const auto *source = &selected_vectors(column);
                const int source_bytes = !HasFill || valid ? bytes : 0;
                const uint32_t shared =
                    uint32_t(__cvta_generic_to_shared(target));
                if constexpr (bytes == 16) {
                    asm volatile(
                        "cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
                            shared),
                        "l"(source), "r"(source_bytes)
                        : "memory");
                } else {
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], %2, %3;" ::"r"(
                            shared),
                        "l"(source), "n"(bytes), "r"(source_bytes)
                        : "memory");
                }
            } else {
                alignas(16) value_type pattern[V];
                CUTE_UNROLL
                for (int element = 0; element < V; ++element)
                    pattern[element] = value_type(fill);
                const auto *words = reinterpret_cast<uint32_t const *>(pattern);
                const uint32_t shared =
                    uint32_t(__cvta_generic_to_shared(target));
                if constexpr (bytes == 16) {
                    asm volatile(
                        "st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(
                            shared),
                        "r"(words[0]), "r"(words[1]), "r"(words[2]),
                        "r"(words[3])
                        : "memory");
                } else if constexpr (bytes == 8) {
                    asm volatile(
                        "st.shared.v2.b32 [%0], {%1, %2};" ::"r"(shared),
                        "r"(words[0]), "r"(words[1])
                        : "memory");
                } else {
                    asm volatile("st.shared.b32 [%0], %1;" ::"r"(shared),
                                 "r"(words[0])
                                 : "memory");
                }
            }
        }
    }
};

}
