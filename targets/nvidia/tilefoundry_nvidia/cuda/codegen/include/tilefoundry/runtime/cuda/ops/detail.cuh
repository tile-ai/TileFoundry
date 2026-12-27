/// The names ``ops::detail`` answers to. They are defined in
/// ``tilefoundry::detail``; this states which of them an op may reach for.
/// What every op must go through is not here -- ``local_tensor``,
/// ``local_view_t`` and ``ShardTensorLike`` are ``tilefoundry::`` names.
#pragma once

namespace detail {
using tilefoundry::detail::id_axes;
using tilefoundry::detail::is_partial_attr_v;
using tilefoundry::detail::is_shard_tensor;
using tilefoundry::detail::is_split_attr_v;
using tilefoundry::detail::plain_layout;
using tilefoundry::detail::shard_attrs_match_mesh;
using tilefoundry::detail::shard_layout_is_full_broadcast;
template <class Tensor> __device__ auto shared_pointer(Tensor const &tensor) {
    auto local = tilefoundry::local_tensor(tensor);
    auto pointer = local.data();
    if constexpr (cute::is_composed_layout<
                      cute::remove_cvref_t<decltype(local.layout())>>::value)
        return cute::raw_pointer_cast(pointer + local.layout().offset());
    else
        return cute::raw_pointer_cast(pointer);
}

}
