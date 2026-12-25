/// tilefoundry runtime — thin wrapper around CuTe.
///
/// Provides our own `tilefoundry::Mesh` / `tilefoundry::TopologyLevel` /
/// `tilefoundry::ShardLayout` / `tilefoundry::ShardTensor` template surface.
/// Re-exports CuTe primitives (`cute::copy`, `cute::make_tensor`, etc.)
/// so codegen can emit real CuTe calls.

#pragma once

#include <cute/tensor.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm80.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/mma_sm90_gmma_ext.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/arch/mma_sm89.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cuda.h>
#include <cstdint>
#include <cassert>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <cuda_pipeline.h>
#include <type_traits>
#include <utility>

#include <tilefoundry/runtime/cpu/integer.h>

namespace tilefoundry {

/// Hardware warp width.
inline constexpr int kWarpSize = 32;

/// A ``false`` that only the compiler's instantiation of a template can see.
template <class...> inline constexpr bool dependent_false_v = false;

/// Program topologies and sentinel.
enum class TopologyLevel {
    gpu,
    cta,
    thread,
    topology_count,
};

/// How many units the launch gives topology L. One .cu is one launch,
/// so each states its own; a launch-provided grid states it at run time.
template <TopologyLevel L>
CUTE_HOST_DEVICE constexpr auto topology_size() noexcept;

namespace detail {
/// Start and every topology under it, coarsest first, one constant each. A
/// tuple rather than a count, so that how many there are and where one
/// sits are cute::rank and cute::find instead of arithmetic of our own.
template <TopologyLevel Start, size_t... Is>
CUTE_HOST_DEVICE constexpr auto
topologies_from(std::index_sequence<Is...>) noexcept {
    return cute::make_tuple(cute::C<TopologyLevel(int(Start) + int(Is))>{}...);
}

template <TopologyLevel Start>
CUTE_HOST_DEVICE constexpr auto topologies_from() noexcept {
    return topologies_from<Start>(
        std::make_index_sequence<size_t(int(TopologyLevel::topology_count) -
                                        int(Start))>{});
}
}

/// Topology L and every topology under it, one mode each. A mesh naming several
/// topologies is indexed against this shape. Each mode of the mesh's layout
/// belongs to one declared topology, in the order the mesh names them. A
/// stride counts in the index over all of those topologies.
///
/// Each count is a dependent call, so the counts are read where the shape is
/// asked for and not where it is written -- a translation unit states them
/// after this header.
template <TopologyLevel L>
CUTE_HOST_DEVICE constexpr auto topology_shape() noexcept {
    return cute::transform(
        detail::topologies_from<L>(),
        []<TopologyLevel S>(cute::C<S>) { return topology_size<S>(); });
}

/// The coarsest topology this program names. It names a contiguous run of them
/// ending at the finest, so this one end says which: a single-card program
/// says ``cta`` and has no ``gpu`` at all.
///
/// A translation unit states it by defining TILEFOUNDRY_PROGRAM_TOPOLOGY
/// before this header, the way the target macro selects a runtime. A macro
/// rather than a function the .cu defines, because the topologies decide how
/// long a coord is and a length is read while this header is compiled.
#if !defined(TILEFOUNDRY_PROGRAM_TOPOLOGY)
#define TILEFOUNDRY_PROGRAM_TOPOLOGY tilefoundry::TopologyLevel::cta
#endif

CUTE_HOST_DEVICE constexpr TopologyLevel program_topology() noexcept {
    return TILEFOUNDRY_PROGRAM_TOPOLOGY;
}

/// The topologies this program names, coarsest first.
///
/// How many there are is cute::rank of it, and where topology S sits among them
/// is cute::find(program_topologies(), cute::C<S>{}) -- both are questions
/// CuTe already answers about a tuple, so neither has a name of its own.
CUTE_HOST_DEVICE constexpr auto program_topologies() noexcept {
    return detail::topologies_from<program_topology()>();
}

/**
 * @brief What a launch is told that it cannot read for itself.
 *
 * A card has no register naming which of the mesh's cards it is, so the host
 * that placed it says so. Indexed by TopologyLevel, so a slot says which
 * topology it answers for; topologies the device reads for itself leave theirs
 * unused. Only a program that names such a topology is given one.
 */
struct Placement {
    int unit_id[int(TopologyLevel::topology_count)];
};

/**
 * @brief The block's one copy of what the launch was told.
 *
 * Shared rather than global: the name is an offset into whichever block is
 * running, so one name is one copy per block rather than one per device.
 */
CUTE_HOST_DEVICE Placement &placement() {
#if defined(__CUDA_ARCH__)
    __shared__ Placement held;
    return held;
#else
    static Placement held{};
    return held;
#endif
}

/**
 * @brief Hand the block what this launch was told.
 *
 * Called once, before any divergence: one thread writes and the barrier
 * orders that write against every read of it.
 */
CUTE_HOST_DEVICE void placement(Placement const &given) {
#if defined(__CUDA_ARCH__)
    if (threadIdx.x == 0)
        placement() = given;
    __syncthreads();
#else
    placement() = given;
#endif
}

/// The unit id within topology L.
template <TopologyLevel L> CUTE_HOST_DEVICE size_t unit_id() noexcept {
    static_assert(L == TopologyLevel::gpu || L == TopologyLevel::cta ||
                      L == TopologyLevel::thread,
                  "unit_id: only gpu, cta and thread have an id");
#if defined(__CUDA_ARCH__)
    if constexpr (L == TopologyLevel::gpu) {
        return size_t(placement().unit_id[int(TopologyLevel::gpu)]);
    } else if constexpr (L == TopologyLevel::cta) {
        return size_t(blockIdx.x) + size_t(blockIdx.y) * size_t(gridDim.x) +
               size_t(blockIdx.z) * size_t(gridDim.x) * size_t(gridDim.y);
    } else {
        return size_t(threadIdx.x) + size_t(threadIdx.y) * size_t(blockDim.x) +
               size_t(threadIdx.z) * size_t(blockDim.x) * size_t(blockDim.y);
    }
#else
    return 0;
#endif
}

namespace detail {
/// One id per topology this program names, from the coarsest it names inward.
template <TopologyLevel Start, size_t... Is>
CUTE_HOST_DEVICE auto ids_of(std::index_sequence<Is...>) noexcept {
    return cute::make_tuple(unit_id<TopologyLevel(int(Start) + int(Is))>()...);
}
}

/// Every topology's id, indexed the way program_topologies() is.
CUTE_HOST_DEVICE auto unit_ids() noexcept {
    return detail::ids_of<program_topology()>(
        std::make_index_sequence<size_t(cute::rank(program_topologies()))>{});
}

#include "layout/cute_ext.cuh"
#include "layout/mesh.cuh"
#include "layout/shard_layout.cuh"
#include "tensor_view/shard_tensor.cuh"
#include "utility/warp.cuh"

/// Beside ops, not inside them: a primitive is a callable an op is handed,
/// not a layer of the op surface.
namespace primitive {

#include "primitive/unary.h"
#include "primitive/binary.h"
#include "primitive/ternary.h"

}

namespace ops {

#include "ops/detail.cuh"
#include "ops/sync.cuh"
#include "ops/elementwise.cuh"
#include "ops/copy.cuh"

#include "ops/copy_async_bulk.cuh"
#include "ops/copy_async_tensor.cuh"
#include "ops/ldmatrix.cuh"
#include "ops/reduce.cuh"
/// dot after reduce: it reuses reduce's no-workspace tag.
#include "ops/dot.cuh"
#include "ops/mma.cuh"
#include "ops/wgmma.cuh"

}
}
