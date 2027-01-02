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

    /// The part that a different unit holds. ``units`` is ``((axes),
    /// (coords))``: the mesh axes to set, in the order of the shard attrs, and
    /// the coord of that unit on each. The layout of this tensor states the
    /// distances.
    ///
    /// When each axis is a compile-time constant, the result has no mode for
    /// it. Else the result keeps its type and only the pointer moves.
    template <class Units>
    CUTE_HOST_DEVICE auto remote(Units const &units) const;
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
/// [tir §2.3](docs/spec/tir.md#23-tir-ops)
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
        /// Indexed, so that one expansion expands one pack: nvcc 12.8 and 12.9
        /// abort on or misread a pack of this function expanded together with
        /// the lambda's own.
        constexpr TopologyLevel topologies[] = {Topos...};
        return [&]<size_t... Is>(std::index_sequence<Is...>) {
            return cute::make_tuple([&] {
                if constexpr (starts_at_own_v<View, topologies[Is]>)
                    return cute::transform_leaf(cute::get<Is>(own), zero);
                else
                    return cute::get<Is>(own);
            }()...);
        }(std::make_index_sequence<sizeof...(Topos)>{});
    }
}

/// The layout mode that mesh axis ``Ax`` splits, or -1.
template <class SL, size_t Ax>
inline constexpr int split_mode_v = attr_axis<
    cute::remove_cvref_t<decltype(cute::get<Ax>(typename SL::attrs{}))>>::value;

/// Whether the constants ``Axes`` name a mesh axis that splits mode ``K``.
template <class SL, int K, class... Axes>
inline constexpr bool drops_mode_v =
    (false || ... || (split_mode_v<SL, size_t(Axes::value)> == K));

/// Refuse a mesh axis whose parts one pointer cannot address.
template <class View, class SL, size_t Ax>
CUTE_HOST_DEVICE constexpr void check_remote_axis() {
    constexpr int k = split_mode_v<SL, Ax>;
    static_assert(k >= 0, "remote: the mesh axis does not split the tensor");
    if constexpr (k >= 0) {
        using seq = std::make_index_sequence<
            cute::tuple_size<shard_mesh_flat_t<SL>>::value>;
        constexpr int extent =
            int(cute::size(cute::get<k>(cute::shape(typename SL::layout{}))));
        static_assert(decltype(cute::size(shard_divisor<k>(
                          std::declval<SL const &>())))::value == extent &&
                          shard_mesh_axes_over<SL, k>(seq{}) == 1,
                      "remote: one mesh axis must hold the whole of each "
                      "selected mode");
        if constexpr (starts_at_own_v<
                          View, SL::mesh::template mesh_axis_topology<Ax>()>) {
            using step_t =
                cute::remove_cvref_t<decltype(tilefoundry::stride<Ax>(
                    std::declval<SL const &>()))>;
            static_assert(cute::is_gmem<View>::value,
                          "remote: only global memory is accessible on a mesh "
                          "axis of its owner or of a coarser topology");
            static_assert(!cute::is_constant<0, step_t>::value || extent == 1,
                          "remote: the layout states no distance between the "
                          "parts on this mesh axis");
        }
    }
}

/// How far the pointer moves to the part at ``coord`` on mesh axis ``axis``.
///
/// ``local_tensor`` adds the own offset on an axis that stays in the type, so
/// the distance counts from the own coord there. An axis that is dropped
/// counts from the coord where the pointer starts.
template <class View, bool Dropped, class SL, class Axis, class Coord>
CUTE_HOST_DEVICE long long remote_offset(SL const &shard, Axis const &axis,
                                         Coord const &coord) {
    auto const own = cute::flatten_to_tuple(
        tilefoundry::mesh_coords(shard.mesh_value, tilefoundry::unit_ids()));
    return [&]<size_t... Ax>(std::index_sequence<Ax...>) {
        auto const from = [&]<size_t A>(std::integral_constant<size_t, A>) {
            if constexpr (Dropped &&
                          !starts_at_own_v<
                              View, SL::mesh::template mesh_axis_topology<A>()>)
                return 0LL;
            else
                return static_cast<long long>(cute::get<A>(own));
        };
        return (
            0LL + ... +
            (static_cast<long long>(axis) == static_cast<long long>(Ax)
                 ? (static_cast<long long>(coord) -
                    from(std::integral_constant<size_t, Ax>{})) *
                       static_cast<long long>(tilefoundry::stride<Ax>(shard))
                 : 0LL));
    }(std::make_index_sequence<cute::tuple_size<typename SL::attrs>::value>{});
}

/// ``tensor`` with its pointer at the selected part and without the modes that
/// the constants ``Axes`` split. The modes after a dropped one move up.
template <class Pointer, class SL, class... Axes>
CUTE_HOST_DEVICE auto without_axes(Pointer pointer, SL const &shard,
                                   cute::tuple<Axes...> const &) {
    auto const rest =
        [&]<size_t... Ks>(std::index_sequence<Ks...>) {
            return cute::slice(
                cute::make_coord([] {
                    if constexpr (drops_mode_v<SL, int(Ks), Axes...>)
                        return cute::Int<0>{};
                    else
                        return cute::_;
                }()...),
                shard.layout_value);
        }(std::make_index_sequence<cute::tuple_size<cute::remove_cvref_t<
              decltype(cute::shape(typename SL::layout{}))>>::value>{});
    auto const attrs = [&]<size_t... Ax>(std::index_sequence<Ax...>) {
        return cute::make_tuple([] {
            constexpr int k = split_mode_v<SL, Ax>;
            if constexpr (k < 0)
                return cute::remove_cvref_t<decltype(cute::get<Ax>(
                    typename SL::attrs{}))>{};
            else if constexpr (drops_mode_v<SL, k, Axes...>)
                return shard::B{};
            else
                return []<size_t... Is>(std::index_sequence<Is...>) {
                    return shard::S<
                        k -
                        (0 + ... + int(drops_mode_v<SL, int(Is), Axes...>))>{};
                }(std::make_index_sequence<size_t(k)>{});
        }()...);
    }(std::make_index_sequence<cute::tuple_size<typename SL::attrs>::value>{});
    return make_shard_tensor(
        cute::make_tensor(pointer, rest),
        cute::make_layout(cute::make_shape(cute::size(rest))),
        make_shard_layout(rest, shard.mesh_value, attrs));
}

}

template <class TEngine, class TGlobalLayout, class TShardLayout>
template <class Units>
CUTE_HOST_DEVICE auto ShardTensor<TEngine, TGlobalLayout, TShardLayout>::remote(
    Units const &units) const {
    static_assert(
        !cute::is_composed_layout<typename TShardLayout::layout>::value,
        "remote: the layout must be strided");
    auto const axes = cute::flatten_to_tuple(cute::get<0>(units));
    auto const coords = cute::flatten_to_tuple(cute::get<1>(units));
    constexpr size_t count =
        cute::tuple_size<cute::remove_cvref_t<decltype(axes)>>::value;
    static_assert(
        cute::tuple_size<cute::remove_cvref_t<decltype(coords)>>::value ==
            count,
        "remote: one coord for each mesh axis");
    return [&]<size_t... Js>(std::index_sequence<Js...>) {
        constexpr bool dropped =
            (true && ... &&
             cute::is_static<
                 cute::remove_cvref_t<decltype(cute::get<Js>(axes))>>::value);
        if constexpr (dropped)
            (detail::check_remote_axis<
                 TEngine, TShardLayout,
                 size_t(cute::remove_cvref_t<decltype(cute::get<Js>(
                            axes))>::value)>(),
             ...);
        auto const pointer =
            engine.data() +
            (0LL + ... +
             detail::remote_offset<TEngine, dropped>(
                 shard_layout, cute::get<Js>(axes), cute::get<Js>(coords)));
        if constexpr (dropped)
            return detail::without_axes(pointer, shard_layout, axes);
        else
            return make_shard_tensor(
                cute::make_tensor(pointer, engine.layout()), TGlobalLayout{},
                shard_layout);
    }(std::make_index_sequence<count>{});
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
    return int(decltype(cute::size(typename mesh_t::layout_type{}))::value);
}
