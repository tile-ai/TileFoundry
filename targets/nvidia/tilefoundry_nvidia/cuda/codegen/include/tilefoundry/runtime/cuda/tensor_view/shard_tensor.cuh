/// CUDA ShardTensor tensor-view helpers. Included in-context from runtime.cuh
/// inside namespace tilefoundry.
#pragma once

/// A tensor, the global layout it came from, and how a mesh spreads it.
template <class TEngine, class TGlobalLayout, class TShardLayout>
struct ShardTensor {
    using engine_type = TEngine;
    using global_layout_type = TGlobalLayout;
    using shard_layout_type = TShardLayout;
    TEngine engine;
    TShardLayout shard_layout;

    /// As ``cute::Tensor`` has it: the engine's own pointer, before any
    /// unit's slice is projected out of it.
    CUTE_HOST_DEVICE auto data() { return engine.data(); }
    CUTE_HOST_DEVICE auto data() const { return engine.data(); }

    /// The part that the units at ``coord`` hold, still distributed on the
    /// other mesh axes. ``coord`` has one entry per layout mode: a mesh coord
    /// selects the mode its mesh axis splits, ``cute::_`` keeps a mode.
    template <class Coord>
    CUTE_HOST_DEVICE auto remote(Coord const &coord) const;
};

template <class T, class GL, class SL>
CUTE_HOST_DEVICE auto make_shard_tensor(T const &tensor, GL, SL shard_layout) {
    using engine_t = cute::remove_cvref_t<T>;
    static_assert(
        !std::is_pointer_v<engine_t>,
        "ShardTensor engine must be a CuTe tensor/view, not a raw pointer");
    return ShardTensor<T, GL, SL>{tensor, shard_layout};
}

namespace detail {

template <class T> struct is_shard_tensor : std::false_type {};
template <class E, class GL, class SL>
struct is_shard_tensor<ShardTensor<E, GL, SL>> : std::true_type {};

/// The topology that owns the storage ``View`` points to: each of its units
/// has its own allocation.
/// [shard §7.7](docs/spec/shard.md#77-address-of-the-part-of-each-unit)
template <class View> CUTE_HOST_DEVICE constexpr TopologyLevel storage_owner() {
    if constexpr (cute::is_gmem<View>::value)
        return TopologyLevel::gpu;
    else if constexpr (cute::is_smem<View>::value || cute::is_tmem<View>::value)
        return TopologyLevel::cta;
    else
        return TopologyLevel::thread;
}

/// Whether the pointer of ``View`` already starts at the own part on an axis
/// of ``Topology``: the topology is the owner or coarser.
template <class View, TopologyLevel Topology>
inline constexpr bool starts_at_own_v =
    int(Topology) <= int(storage_owner<View>());

/// The coord of this unit, zero on each mesh axis where the pointer of
/// ``View`` already starts at the own part.
template <class View, class L, TopologyLevel... Topos>
CUTE_HOST_DEVICE constexpr auto offset_coords(Mesh<L, Topos...> const &mesh) {
    auto const own = tilefoundry::mesh_coords(mesh, tilefoundry::unit_ids());
    auto const zero = [](auto const &) { return cute::Int<0>{}; };
    if constexpr (sizeof...(Topos) == 1) {
        if constexpr ((starts_at_own_v<View, Topos> && ...))
            return cute::transform_leaf(own, zero);
        else
            return own;
    } else {
        return [&]<size_t... Is>(std::index_sequence<Is...>) {
            return cute::make_tuple([&] {
                if constexpr (starts_at_own_v<View, Topos>)
                    return cute::transform_leaf(cute::get<Is>(own), zero);
                else
                    return cute::get<Is>(own);
            }()...);
        }(std::make_index_sequence<sizeof...(Topos)>{});
    }
}

/// Whether ``Coord`` selects layout mode ``K`` instead of keeping it.
template <class Coord, int K>
inline constexpr bool selects_mode_v =
    !cute::is_underscore<cute::remove_cvref_t<decltype(cute::get<K>(
        std::declval<Coord const &>()))>>::value;

/// The entry of ``coord`` for layout mode ``K``, counted from the pointer of
/// ``View`` and wide enough for a distance between allocations.
template <class View, int K, class SL, class Coord>
CUTE_HOST_DEVICE auto coord_from_pointer(SL const &shard, Coord const &coord) {
    if constexpr (!selects_mode_v<Coord, K>) {
        return cute::_;
    } else {
        constexpr int axis = shard_mesh_axis<SL, K>();
        static_assert(
            shard_divisor<SL, K>() == int(cute::size(cute::get<K>(cute::shape(
                                          typename SL::layout{})))) &&
                shard_mesh_axes_over<SL, K>(
                    std::make_index_sequence<
                        cute::tuple_size<shard_mesh_flat_t<SL>>::value>{}) == 1,
            "remote: one mesh axis must hold the whole of each selected mode");
        constexpr TopologyLevel topology =
            SL::mesh::template mesh_axis_topology<axis>();
        if constexpr (starts_at_own_v<View, topology>) {
            static_assert(cute::is_gmem<View>::value,
                          "remote: only global memory is accessible on a mesh "
                          "axis of its owner or of a coarser topology");
            using step_t = cute::remove_cvref_t<decltype(cute::stride<K>(
                affine_portion(shard.layout_value)))>;
            static_assert(!cute::is_constant<0, step_t>::value ||
                              shard_divisor<SL, K>() == 1,
                          "remote: the layout states no distance between the "
                          "parts on this mesh axis");
            auto const own = cute::flatten_to_tuple(tilefoundry::mesh_coords(
                shard.mesh_value, tilefoundry::unit_ids()));
            return static_cast<long long>(cute::get<K>(coord)) -
                   static_cast<long long>(cute::get<axis>(own));
        } else {
            return cute::get<K>(coord);
        }
    }
}

/// The attr of one mesh axis after ``Coord`` selected modes: a selected mode is
/// gone, so its axis no longer divides, and the modes after it move up.
template <class Coord, class A>
CUTE_HOST_DEVICE constexpr auto attr_after_selection() {
    if constexpr (is_split_attr_v<A>) {
        constexpr int k = A::axis;
        if constexpr (selects_mode_v<Coord, k>) {
            return shard::B{};
        } else {
            constexpr int gone = []<size_t... Is>(std::index_sequence<Is...>) {
                return (0 + ... + int(selects_mode_v<Coord, int(Is)>));
            }(std::make_index_sequence<k>{});
            return shard::S<k - gone>{};
        }
    } else {
        return A{};
    }
}

}

template <class TEngine, class TGlobalLayout, class TShardLayout>
template <class Coord>
CUTE_HOST_DEVICE auto ShardTensor<TEngine, TGlobalLayout, TShardLayout>::remote(
    Coord const &coord) const {
    using attrs_t = typename TShardLayout::attrs;
    constexpr int modes =
        cute::tuple_size<cute::remove_cvref_t<decltype(cute::shape(
            typename TShardLayout::layout{}))>>::value;
    static_assert(cute::tuple_size<Coord>::value == modes,
                  "remote: one coord entry per layout mode");
    auto const from_pointer = [&]<size_t... Ks>(std::index_sequence<Ks...>) {
        return cute::make_coord(detail::coord_from_pointer<TEngine, int(Ks)>(
            shard_layout, coord)...);
    }(std::make_index_sequence<modes>{});
    auto const [rest, offset] =
        cute::slice_and_offset(from_pointer, shard_layout.layout_value);
    auto const attrs = [&]<size_t... Ax>(std::index_sequence<Ax...>) {
        return cute::make_tuple(
            detail::attr_after_selection<
                Coord,
                cute::remove_cvref_t<decltype(cute::get<Ax>(attrs_t{}))>>()...);
    }(std::make_index_sequence<cute::tuple_size<attrs_t>::value>{});
    return make_shard_tensor(
        cute::make_tensor(engine.data() + offset, rest),
        cute::make_layout(cute::make_shape(cute::size(rest))),
        make_shard_layout(rest, shard_layout.mesh_value, attrs));
}

/// The one test for "is this operand sharded". Public, because it is the
/// word an op writes its own constraints in; ``detail::is_shard_tensor`` is
/// how the test is made and stays behind the gate.
template <class T>
concept ShardTensorLike =
    detail::is_shard_tensor<cute::remove_cvref_t<T>>::value;

/// Whether a shard layout states a non-affine mapping in front of its layout.
///
/// A swizzle is one: ``cute::ComposedLayout<Swizzle<B,M,S>, Offset, Layout>``
/// permutes the index the layout produces. ``local_tensor`` keeps that
/// function and folds the unit's origin into the composition's offset,
/// because the function runs on the whole tensor's index: advancing the
/// engine pointer would run it on a slice-relative one and hand two
/// units one address. The whole-tensor shortcut is wrong for the same
/// reason -- it returns the backing engine, whose layout states no function.
template <class SL>
inline constexpr bool shard_layout_is_composed_v =
    cute::is_composed_layout<typename SL::layout>::value;

/// ``t`` as the tensor this unit holds, in CuTe's ``local_tile`` /
/// ``local_partition`` sense: a ShardTensor projected to its own slice, and
/// anything the mesh never spread already whole. An op takes both -- an
/// operand with no shard layout is not a case to reject, it is one every
/// unit holds entire -- and its arithmetic is the same either way.
///
/// Public, because every op projects every operand through it: a step none
/// may skip is no implementation detail. The mesh axes of the owner and of
/// coarser topologies add no offset: the pointer starts at the own part.
template <class T> CUTE_HOST_DEVICE decltype(auto) local_tensor(T &&t) {
    using t_t = cute::remove_cvref_t<T>;
    if constexpr (!detail::is_shard_tensor<t_t>::value) {
        return std::forward<T>(t);
    } else if constexpr (detail::shard_layout_is_full_broadcast<
                             typename t_t::shard_layout_type>() &&
                         !shard_layout_is_composed_v<
                             typename t_t::shard_layout_type>) {
        return t.engine;
    } else {
        auto const [loc_layout, off] = detail::local_layout_and_offset(
            t.shard_layout,
            detail::offset_coords<cute::remove_cvref_t<decltype(t.engine)>>(
                t.shard_layout.mesh_value));
        auto &engine_mut = const_cast<typename std::remove_const<
            typename std::remove_reference<decltype(t.engine)>::type>::type &>(
            t.engine);
        if constexpr (shard_layout_is_composed_v<
                          typename t_t::shard_layout_type>) {
            auto const &whole = t.shard_layout.layout_value;
            return cute::make_tensor(
                engine_mut.data(),
                cute::make_composed_layout(whole.layout_a(),
                                           whole.offset() + off, loc_layout));
        } else {
            return cute::make_tensor(engine_mut.data() + off, loc_layout);
        }
    }
}

/// The same answer as a type, for a constraint written before there is a
/// value to project. Public with ``local_tensor``, of which it is the
/// type-level half.
template <class T>
using local_view_t =
    cute::remove_cvref_t<decltype(local_tensor(std::declval<T const &>()))>;

/// How many units the mesh of ``T``'s shard layout spreads it over.
template <class T> CUTE_HOST_DEVICE constexpr int shard_mesh_units() {
    using mesh_t = typename cute::remove_cvref_t<T>::shard_layout_type::mesh;
    return int(cute::size(typename mesh_t::layout_type{}));
}
