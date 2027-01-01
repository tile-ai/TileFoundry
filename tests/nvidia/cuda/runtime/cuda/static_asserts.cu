/// The runtime's compile-time refusals, one per CASE; `-DCASE=ALL` compiles
/// every refused case in one translation unit.
#include <tilefoundry/runtime/cuda/runtime.cuh>

namespace tilefoundry {
template <>
CUTE_HOST_DEVICE constexpr auto
topology_size<TopologyLevel::thread>() noexcept {
    return cute::Int<256>{};
}
template <>
CUTE_HOST_DEVICE constexpr auto topology_size<TopologyLevel::cta>() noexcept {
    return cute::Int<8>{};
}
/// A launch-provided size, for the case that puts it inside another topology.
template <>
CUTE_HOST_DEVICE constexpr auto topology_size<TopologyLevel::gpu>() noexcept {
    return 2;
}
}

using namespace tilefoundry;
using namespace tilefoundry::ops;
using namespace tilefoundry::primitive;

/// ALL needs a value of its own: an undefined name reads as 0 in `#if`, which
/// is CASE 0.
#ifndef ALL
#define ALL (-1)
#endif

/// T, named through D. A case whose error the front end would report while it
/// parses the case's body takes its offending type through D instead, so the
/// error waits for the case's instantiation at the end of the unit. The front
/// end does not do those instantiations after an error in the parse.
template <class T, class D> struct dep {
    using type = T;
};
template <class T, class D> using dep_t = typename dep<T, D>::type;

template <int... Es> __device__ auto tmesh() {
    return make_mesh<TopologyLevel::thread>(
        cute::make_shape(cute::Int<Es>{}...));
}

/// One register held by the units of a (Groups, Lanes) mesh, with Folded
template <int Groups, int Lanes, int Folded>
__device__ auto fold_cell(float *reg) {
    auto mesh = tmesh<Groups, Lanes>();
    auto layout = cute::make_layout(
        cute::make_shape(cute::Int<(Folded >= 2 ? 1 : Groups)>{},
                         cute::Int<(Folded >= 1 ? 1 : Lanes)>{}),
        cute::GenRowMajor{});
    auto t = cute::make_tensor(cute::make_rmem_ptr(reg), cute::Int<1>{});
    if constexpr (Folded >= 2)
        return make_shard_tensor(
            t, layout,
            make_shard_layout(layout, mesh,
                              cute::make_tuple(shard::B{}, shard::B{})));
    else if constexpr (Folded == 1)
        return make_shard_tensor(
            t, layout,
            make_shard_layout(layout, mesh,
                              cute::make_tuple(shard::S<0>{}, shard::B{})));
    else
        return make_shard_tensor(
            t, layout,
            make_shard_layout(layout, mesh,
                              cute::make_tuple(shard::S<0>{}, shard::S<1>{})));
}

/// The same over a flat (Threads,) mesh: one axis, split or broadcast.
template <int Threads, bool Split_> __device__ auto flat_cell(float *reg) {
    auto mesh = tmesh<Threads>();
    auto layout = cute::make_layout(
        cute::make_shape(cute::Int<(Split_ ? Threads : 1)>{}));
    auto t = cute::make_tensor(cute::make_rmem_ptr(reg), cute::Int<1>{});
    if constexpr (Split_)
        return make_shard_tensor(
            t, layout,
            make_shard_layout(layout, mesh, cute::make_tuple(shard::S<0>{})));
    else
        return make_shard_tensor(
            t, layout,
            make_shard_layout(layout, mesh, cute::make_tuple(shard::B{})));
}

#if CASE == 0
/// Positive control for item 2: a flat (256,) thread mesh splits into 32 lanes
__global__ void k() {
    using src_sl = cute::remove_cvref_t<decltype(flat_cell<256, true>(
        nullptr))>::shard_layout_type;
    using dst_sl = cute::remove_cvref_t<decltype(flat_cell<256, false>(
        nullptr))>::shard_layout_type;
    constexpr auto p = reduce_impl::reduce_dispatch<src_sl, dst_sl>();
    static_assert(p.mesh_reduced && p.lane_reduced, "(256,) reduces");
    static_assert(p.lanes_reduced == 32, "32 of it is one warp's lanes");
    static_assert(p.warps_per_group == 8, "and the rest is 8 warps");

    /// A (2, 64) mesh: the fast axis straddles the warp boundary too.
    using s2 = cute::remove_cvref_t<decltype(fold_cell<2, 64, 0>(
        nullptr))>::shard_layout_type;
    using d2 = cute::remove_cvref_t<decltype(fold_cell<2, 64, 2>(
        nullptr))>::shard_layout_type;
    constexpr auto q = reduce_impl::reduce_dispatch<s2, d2>();
    static_assert(q.lanes_reduced == 32 && q.warps_per_group == 4, "(2,64)");

    /// And the shapes the kernel actually uses stay intra-warp.
    using s3 = cute::remove_cvref_t<decltype(fold_cell<1, 32, 0>(
        nullptr))>::shard_layout_type;
    using d3 = cute::remove_cvref_t<decltype(fold_cell<1, 32, 1>(
        nullptr))>::shard_layout_type;
    constexpr auto r = reduce_impl::reduce_dispatch<s3, d3>();
    static_assert(r.warps_per_group == 1 && r.lanes_reduced == 32, "(1,32)");

    using sparse_layout =
        cute::Layout<cute::Shape<cute::Int<2>, cute::Int<32>>,
                     cute::Stride<cute::Int<64>, cute::Int<1>>>;
    using sparse_mesh = Mesh<sparse_layout, TopologyLevel::thread>;
    /// One id per topology this program names, as unit_ids() gives: cta,
    /// thread.
    constexpr auto sparse_ids = cute::make_tuple(0, 0);
    static_assert(
        tilefoundry::contains(sparse_mesh{sparse_layout{}}, sparse_ids));
    static_assert(tilefoundry::contains(sparse_mesh{sparse_layout{}},
                                        cute::make_tuple(0, 31)));
    static_assert(tilefoundry::contains(sparse_mesh{sparse_layout{}},
                                        cute::make_tuple(0, 64)));
    static_assert(tilefoundry::contains(sparse_mesh{sparse_layout{}},
                                        cute::make_tuple(0, 95)));
    static_assert(!tilefoundry::contains(sparse_mesh{sparse_layout{}},
                                         cute::make_tuple(0, 32)));
    static_assert(!tilefoundry::contains(sparse_mesh{sparse_layout{}},
                                         cute::make_tuple(0, 96)));

    /// A mesh naming two topologies: grouped one nest per topology, strides in
    /// the index over both. The thread topology declares 256 units and the mesh
    /// selects 32 of them, so the CTA strides step by 256 threads: (512, 256).

    using grouped =
        cute::Layout<cute::Shape<cute::Shape<cute::Int<4>, cute::Int<2>>,
                                 cute::Shape<cute::Int<32>>>,
                     cute::Stride<cute::Stride<cute::Int<512>, cute::Int<256>>,
                                  cute::Stride<cute::Int<1>>>>;
    using mesh = Mesh<grouped, TopologyLevel::cta, TopologyLevel::thread>;
    constexpr auto cta = cute::get<0>(mesh{}.layout);
    using thread = Mesh<cute::remove_cvref_t<decltype(cute::get<1>(grouped{}))>,
                        TopologyLevel::thread>;
    static_assert(int(cute::size(cta)) == 8, "8 CTAs");
    static_assert(int(cute::get<0>(cute::stride(cta))) == 512 &&
                      int(cute::get<1>(cute::stride(cta))) == 256,
                  "the CTA strides stay in the index over both topologies");
    static_assert(int(cute::size(thread{}.layout)) == 32, "32 threads");
    static_assert(tilefoundry::is_warped(thread{}), "and that is one warp");
    static_assert(tilefoundry::contains(mesh{}, cute::make_tuple(7, 31)),
                  "every CTA and the first warp of each");
    static_assert(!tilefoundry::contains(mesh{}, cute::make_tuple(0, 32)),
                  "no thread past the first warp");

    /// A slice of such a mesh starts at the index of its first unit, CTA 1 and
    /// thread 32, and counts each topology from there.
    using sliced = cute::ComposedLayout<
        cute::identity, cute::Int<256 + 32>,
        cute::Layout<
            cute::Shape<cute::Shape<cute::Int<1>>, cute::Shape<cute::Int<64>>>,
            cute::Stride<cute::Stride<cute::Int<256>>,
                         cute::Stride<cute::Int<1>>>>>;
    using sliced_mesh = Mesh<sliced, TopologyLevel::cta, TopologyLevel::thread>;
    static_assert(
        tilefoundry::contains(sliced_mesh{}, cute::make_tuple(1, 32)) &&
            tilefoundry::contains(sliced_mesh{}, cute::make_tuple(1, 95)),
        "threads 32 to 95 of CTA 1");
    static_assert(
        !tilefoundry::contains(sliced_mesh{}, cute::make_tuple(1, 31)) &&
            !tilefoundry::contains(sliced_mesh{}, cute::make_tuple(1, 96)) &&
            !tilefoundry::contains(sliced_mesh{}, cute::make_tuple(0, 32)),
        "and no thread before or after them, or of another CTA");
    static_assert(
        int(cute::get<0>(cute::get<1>(tilefoundry::mesh_coords(
            sliced_mesh{}, cute::make_tuple(1, 32))))) == 0 &&
            int(cute::get<0>(cute::get<1>(tilefoundry::mesh_coords(
                sliced_mesh{}, cute::make_tuple(1, 95))))) == 63,
        "thread 32 of CTA 1 is unit 0 of the slice, and thread 95 unit 63");

    /// A slice of whole CTAs is one run of threads across CTAs: CTAs 1 and 2,
    /// from thread 0 of CTA 1.
    using whole = cute::ComposedLayout<
        cute::identity, cute::Int<256>,
        cute::Layout<
            cute::Shape<cute::Shape<cute::Int<2>>, cute::Shape<cute::Int<256>>>,
            cute::Stride<cute::Stride<cute::Int<256>>,
                         cute::Stride<cute::Int<1>>>>>;
    using whole_mesh = Mesh<whole, TopologyLevel::cta, TopologyLevel::thread>;
    static_assert(
        tilefoundry::contains(whole_mesh{}, cute::make_tuple(1, 0)) &&
            tilefoundry::contains(whole_mesh{}, cute::make_tuple(2, 255)),
        "every thread of CTAs 1 and 2");
    static_assert(
        !tilefoundry::contains(whole_mesh{}, cute::make_tuple(0, 255)) &&
            !tilefoundry::contains(whole_mesh{}, cute::make_tuple(3, 0)),
        "and no thread of the CTA before or after them");
    static_assert(int(cute::get<0>(cute::get<0>(tilefoundry::mesh_coords(
                      whole_mesh{}, cute::make_tuple(2, 255))))) == 1 &&
                      int(cute::get<0>(cute::get<1>(tilefoundry::mesh_coords(
                          whole_mesh{}, cute::make_tuple(2, 255))))) == 255,
                  "thread 255 of CTA 2 is unit (1, 255) of the slice");

    /// The offset coord over the two-topology mesh: zero on each nest whose
    /// topology holds the pointer at its own part already, the unit's coord on
    /// the rest. Only shared memory zeros one nest and keeps the other, so only
    /// its type changes when a nest is matched with the wrong topology. The
    /// nests differ in rank, so a nest taken from the wrong position changes
    /// all three types.
    using gmem = decltype(cute::make_tensor(
        cute::make_gmem_ptr(static_cast<float *>(nullptr)), cute::Int<1>{}));
    using smem = decltype(cute::make_tensor(
        cute::make_smem_ptr(static_cast<float *>(nullptr)), cute::Int<1>{}));
    using rmem = decltype(cute::make_tensor(
        cute::make_rmem_ptr(static_cast<float *>(nullptr)), cute::Int<1>{}));
    using zero = cute::Int<0>;
    static_assert(
        std::is_same_v<decltype(tilefoundry::detail::offset_coords<gmem>(
                           mesh{})),
                       cute::tuple<cute::tuple<int, int>, cute::tuple<int>>>,
        "global memory: each unit's own CTA and thread coord");
    static_assert(
        std::is_same_v<decltype(tilefoundry::detail::offset_coords<smem>(
                           mesh{})),
                       cute::tuple<cute::tuple<zero, zero>, cute::tuple<int>>>,
        "shared memory: zero on the CTA nest, the own thread coord");
    static_assert(
        std::is_same_v<decltype(tilefoundry::detail::offset_coords<rmem>(
                           mesh{})),
                       cute::tuple<cute::tuple<zero, zero>, cute::tuple<zero>>>,
        "registers: zero on both nests");
    static_assert(tilefoundry::floor_div(-7, 2) == -4,
                  "a device unit reaches the integer helpers here");
}

/// Positive control for CASE 31: the same row major order, its row stride
/// written as a long, passes every check copy_async_bulk makes.
__global__ void k_same_order(float *p, float *q) {
    auto mesh = tmesh<32>();
    auto src_lay =
        cute::make_layout(cute::make_shape(cute::Int<8>{}, cute::Int<8>{}),
                          cute::make_stride(cute::Int<8>{}, cute::Int<1>{}));
    auto dst_lay =
        cute::make_layout(cute::make_shape(cute::Int<8>{}, cute::Int<8>{}),
                          cute::make_stride(cute::C<8L>{}, cute::Int<1>{}));
    auto src = make_shard_tensor(
        cute::make_tensor(cute::make_gmem_ptr(p), src_lay), src_lay,
        make_shard_layout(src_lay, mesh, cute::make_tuple(shard::B{})));
    auto dst = make_shard_tensor(
        cute::make_tensor(cute::make_smem_ptr(q), dst_lay), dst_lay,
        make_shard_layout(dst_lay, mesh, cute::make_tuple(shard::B{})));
    copy_async_bulk_impl::check_operands<decltype(src), decltype(dst)>();
}

/// The one-block check takes layouts of any rank and nesting without a template
/// error. CuTe answers it for plain and swizzled layouts. Under one swizzle the
/// entry also checks that the swizzle keeps the block.
template <class L>
using gview = decltype(cute::make_tensor(
    cute::make_gmem_ptr(static_cast<float *>(nullptr)), L{}));
using col8 = cute::Layout<cute::Shape<cute::Int<8>, cute::Int<8>>,
                          cute::Stride<cute::Int<1>, cute::Int<8>>>;
using row8 = cute::Layout<cute::Shape<cute::Int<8>, cute::Int<8>>,
                          cute::Stride<cute::Int<8>, cute::Int<1>>>;
using swizzled =
    cute::ComposedLayout<cute::Swizzle<3, 0, 3>, cute::Int<0>, row8>;
static_assert(copy_async_bulk_impl::one_block_v<
                  gview<cute::Layout<cute::C<64L>, cute::Int<1>>>, gview<col8>>,
              "a run of one mode and a column major tile of one order");
static_assert(
    copy_async_bulk_impl::one_block_v<
        gview<cute::Layout<
            cute::Shape<cute::Shape<cute::Int<8>, cute::Int<1>>, cute::Int<8>>,
            cute::Stride<cute::Stride<cute::Int<1>, cute::Int<0>>,
                         cute::Int<8>>>>,
        gview<col8>>,
    "a nested mode of one element and the same order");
static_assert(!copy_async_bulk_impl::one_block_v<gview<row8>, gview<col8>>,
              "row major against column major");
static_assert(
    copy_async_bulk_impl::one_block_v<gview<swizzled>, gview<swizzled>>,
    "a swizzled layout against its own type");
static_assert(!copy_async_bulk_impl::one_block_v<gview<swizzled>, gview<row8>>,
              "a swizzled layout against a plain one");
using swizzled_at_8 =
    cute::ComposedLayout<cute::Swizzle<3, 0, 3>, cute::Int<8>, row8>;
static_assert(
    !copy_async_bulk_impl::one_block_v<gview<swizzled_at_8>, gview<swizzled>>,
    "one swizzle from two offsets");
static_assert(!copy_async_bulk_impl::one_block_v<gview<swizzled_at_8>,
                                                 gview<swizzled_at_8>>,
              "a swizzled view whose first element is not its first byte");
/// Swizzle<1, 3, 2> swaps offsets 32 to 39 with 40 to 47, so a run of 40 under
/// it reaches offset 47 and a run of 48 keeps its offsets. Swizzle<2, 2, -2>
/// moves offset 4 of a run of 20 to offset 20. Swizzle<1, 3, 27> reads bit 30
/// and keeps offsets 0 to 15. Swizzle<1, 3, -28> sets bit 31 of offset 8.
template <int B, int M, int S, int N>
using swizzled_run =
    cute::ComposedLayout<cute::Swizzle<B, M, S>, cute::Int<0>,
                         cute::Layout<cute::Int<N>, cute::Int<1>>>;
static_assert(
    !copy_async_bulk_impl::one_block_v<gview<swizzled_run<1, 3, 2, 40>>,
                                       gview<swizzled_run<1, 3, 2, 40>>>,
    "one swizzle that moves offsets out of the block");
static_assert(
    copy_async_bulk_impl::one_block_v<gview<swizzled_run<1, 3, 2, 48>>,
                                      gview<swizzled_run<1, 3, 2, 48>>>,
    "one swizzle that keeps a block of part of its span");
static_assert(
    !copy_async_bulk_impl::one_block_v<gview<swizzled_run<2, 2, -2, 20>>,
                                       gview<swizzled_run<2, 2, -2, 20>>>,
    "one swizzle with a negative shift that moves offsets out of the block");
static_assert(
    copy_async_bulk_impl::one_block_v<gview<swizzled_run<1, 3, 27, 16>>,
                                      gview<swizzled_run<1, 3, 27, 16>>>,
    "one swizzle that reads a high bit and keeps the block");
static_assert(
    !copy_async_bulk_impl::one_block_v<gview<swizzled_run<1, 3, -28, 16>>,
                                       gview<swizzled_run<1, 3, -28, 16>>>,
    "one swizzle that moves an offset into the top bit");
/// 16 elements, cosize 16: offsets 1 and 14 are skipped, 6 and 9 held twice.
using gapped = cute::Layout<cute::Shape<cute::Int<4>, cute::Int<4>>,
                            cute::Stride<cute::Int<2>, cute::Int<3>>>;
using gapped_nested = cute::Layout<
    cute::Shape<cute::Shape<cute::Int<2>, cute::Int<2>>, cute::Int<4>>,
    cute::Stride<cute::Stride<cute::Int<4>, cute::Int<2>>, cute::Int<3>>>;
using gapped_swizzled =
    cute::ComposedLayout<cute::Swizzle<1, 0, 1>, cute::Int<0>, gapped>;
static_assert(!copy_async_bulk_impl::one_block_v<gview<gapped>, gview<gapped>>,
              "gaps and repeats on both sides");
static_assert(
    !copy_async_bulk_impl::one_block_v<gview<gapped>, gview<gapped_nested>>,
    "gaps and repeats under another nesting");
static_assert(!copy_async_bulk_impl::one_block_v<gview<gapped_swizzled>,
                                                 gview<gapped_swizzled>>,
              "gaps and repeats under a swizzle");
#endif

#if CASE == 1 || CASE == ALL
namespace case_1 {
/// ops::sync: a swizzle where identity belongs.
template <class D = void> __global__ void k() {
    using inner = cute::Swizzle<1, 0, 1>;
    using box =
        cute::Layout<cute::Shape<cute::Int<32>>, cute::Stride<cute::Int<1>>>;
    using ml = cute::ComposedLayout<inner, cute::Int<0>, box>;
    using mesh = dep_t<Mesh<ml, TopologyLevel::thread>, D>;
    static_assert(sync_impl::classify<mesh>() == sync_impl::Tier::warp,
                  "unreachable");
}
void use() { (void)&k<>; }
}
#endif

#if CASE == 2 || CASE == ALL
namespace case_2 {
/// ops::sync: a run-time slice origin.
template <class D = void> __global__ void k() {
    using box =
        cute::Layout<cute::Shape<cute::Int<32>>, cute::Stride<cute::Int<1>>>;
    using ml = cute::ComposedLayout<cute::identity, int, box>;
    using mesh = dep_t<Mesh<ml, TopologyLevel::thread>, D>;
    static_assert(sync_impl::classify<mesh>() == sync_impl::Tier::warp,
                  "unreachable");
}
void use() { (void)&k<>; }
}
#endif

#if CASE == 3 || CASE == ALL
namespace case_3 {
/// local(): two attrs for a one-axis mesh, which used to read as a full
template <class D = void> __global__ void k(float *p) {
    dep_t<decltype(tmesh<256>()), D> mesh = tmesh<256>();
    auto layout = cute::make_layout(cute::make_shape(cute::Int<256>{}));
    auto t = cute::make_tensor(cute::make_gmem_ptr(p), layout);
    ShardLayout<decltype(layout), cute::tuple<shard::S<0>, shard::B>,
                decltype(mesh)>
        sl{layout, mesh};
    auto st = make_shard_tensor(t, layout, sl);
    auto v = tilefoundry::local_tensor(st);
    v(0) = 1.f;
}
void use() { (void)&k<>; }
}
#endif

#if CASE == 4 || CASE == ALL
namespace case_4 {
/// make_shard_layout: the same mismatch, refused at construction.
template <class D = void> __global__ void k(float *p) {
    dep_t<decltype(tmesh<8, 32>()), D> mesh = tmesh<8, 32>();
    auto layout = cute::make_layout(cute::make_shape(cute::Int<256>{}));
    auto sl = make_shard_layout(layout, mesh, cute::make_tuple(shard::S<0>{}));
    (void)sl;
    (void)p;
}
void use() { (void)&k<>; }
}
#endif

#if CASE == 5 || CASE == ALL
namespace case_5 {
/// the offset arithmetic itself, reached without going through local().
template <class D = void> __global__ void k(float *p) {
    dep_t<decltype(tmesh<8, 32>()), D> mesh = tmesh<8, 32>();
    auto layout = cute::make_layout(cute::make_shape(cute::Int<256>{}));
    ShardLayout<decltype(layout), cute::tuple<shard::S<0>>, decltype(mesh)> sl{
        layout, mesh};
    p[0] = float(cute::get<1>(tilefoundry::detail::local_layout_and_offset(
        sl, tilefoundry::mesh_coords(sl.mesh_value, tilefoundry::unit_ids()))));
}
void use() { (void)&k<>; }
}
#endif

#if CASE == 7 || CASE == ALL
namespace case_7 {
/// Item 1 at the entry: a mesh spanning 8 warps, reduced with no workspace.
__global__ void k(float *p) {
    float a = p[0], b = 0.f;
    auto src = fold_cell<8, 32, 0>(&a);
    auto dst = fold_cell<8, 32, 2>(&b);
    reduce<add_op, cute::tuple<cute::Int<1>>>(src, dst);
    p[0] = b;
}
}
#endif

#if CASE == 8 || CASE == ALL
namespace case_8 {
/// Item 1 at the tier: IntraWarp asked to cross warps directly.
__global__ void k(float *p) {
    float a = p[0], b = 0.f;
    auto src = fold_cell<8, 32, 0>(&a);
    auto dst = fold_cell<8, 32, 2>(&b);
    reduce_impl::IntraWarp<add_op, cute::tuple<cute::Int<1>>>{}(src, dst);
    p[0] = b;
}
}
#endif

#if CASE == 9 || CASE == ALL
namespace case_9 {
/// Item 8: a packed 64-bit key cannot be folded in float.
__global__ void k(unsigned long long *p) {
    unsigned long long a = p[0], b = 0;
    auto src = cute::make_tensor(cute::make_rmem_ptr(&a), cute::Int<1>{});
    auto dst = cute::make_tensor(cute::make_rmem_ptr(&b), cute::Int<1>{});
    reduce<max_op, cute::tuple<cute::Int<0>>>(src, dst);
    p[0] = b;
}
}
#endif

#if CASE == 10 || CASE == ALL
namespace case_10 {
/// Item 3's guard: a composed source layout has no kept/reduced split.
__global__ void k(float *p) {
    float b = 0.f;
    auto cl = cute::make_composed_layout(
        cute::identity{}, cute::Int<0>{},
        cute::make_layout(cute::make_shape(cute::Int<4>{})));
    auto src = cute::make_tensor(cute::make_gmem_ptr(p), cl);
    auto dst = cute::make_tensor(cute::make_rmem_ptr(&b), cute::Int<1>{});
    reduce<add_op, cute::tuple<cute::Int<0>>>(src, dst);
    p[0] = b;
}
}
#endif

#if CASE == 11 || CASE == ALL
namespace case_11 {
/// reduce_dispatch: two operands, two different meshes.
__global__ void k(float *p) {
    float a = p[0], b = 0.f;
    auto src = fold_cell<8, 32, 0>(&a);
    auto dst = fold_cell<4, 32, 2>(&b);
    reduce<add_op, cute::tuple<cute::Int<1>>>(src, dst);
    p[0] = b;
}
}
#endif

#if CASE == 12 || CASE == ALL
namespace case_12 {
/// reduce_dispatch: a mesh whose scope is neither cta nor thread.
__global__ void k(float *p) {
    float a = p[0], b = 0.f;
    using wlayout =
        cute::Layout<cute::Shape<cute::Int<32>>, cute::Stride<cute::Int<1>>>;
    using wmesh = Mesh<wlayout, TopologyLevel::topology_count>;
    wmesh mesh{wlayout{}};
    auto sl = cute::make_layout(cute::make_shape(cute::Int<32>{}));
    auto dl = cute::make_layout(cute::make_shape(cute::Int<1>{}));
    auto ta = cute::make_tensor(cute::make_rmem_ptr(&a), cute::Int<1>{});
    auto tb = cute::make_tensor(cute::make_rmem_ptr(&b), cute::Int<1>{});
    auto src = make_shard_tensor(
        ta, sl,
        ShardLayout<decltype(sl), cute::tuple<shard::S<0>>, wmesh>{sl, mesh});
    auto dst = make_shard_tensor(
        tb, dl,
        ShardLayout<decltype(dl), cute::tuple<shard::B>, wmesh>{dl, mesh});
    reduce<add_op, cute::tuple<cute::Int<0>>>(src, dst);
    p[0] = b;
}
}
#endif

#if CASE == 14 || CASE == ALL
namespace case_14 {
/// Item 6: a pair of views cp.async cannot move a wide word of.
__global__ void k(float *g, int n) {
    __shared__ float s[64];
    auto src = cute::make_tensor(cute::make_gmem_ptr(g), cute::make_layout(n));
    auto dst = cute::make_tensor(cute::make_smem_ptr(s), cute::make_layout(n));
    copy_async(src, dst);
}
}
#endif

#if CASE == 15 || CASE == ALL
namespace case_15 {
/// Item 7: a destination wider than the source, with no offset to borrow.
__global__ void k(float *g) {
    __shared__ float s[64];
    auto src = cute::make_tensor(cute::make_gmem_ptr(g), cute::Int<4>{});
    auto dst = cute::make_tensor(cute::make_smem_ptr(s), cute::Int<8>{});
    copy_async(src, dst);
}
}
#endif

#if CASE == 16 || CASE == ALL
namespace case_16 {
/// dot's warp tier: a mesh whose lane axis is half a warp.
__global__ void k(float *p) {
    float o = 0.f;
    auto mesh = tmesh<2, 16>();
    auto lay = cute::make_layout(
        cute::make_shape(cute::Int<4>{}, cute::Int<16>{}, cute::Int<2>{}),
        cute::make_stride(cute::Int<1>{}, cute::Int<4>{}, cute::Int<64>{}));
    auto lhs = make_shard_tensor(
        cute::make_tensor(cute::make_gmem_ptr(p), lay), lay,
        make_shard_layout(lay, mesh,
                          cute::make_tuple(shard::S<2>{}, shard::S<1>{})));
    auto rlay =
        cute::make_layout(cute::make_shape(cute::Int<4>{}, cute::Int<16>{}),
                          cute::make_stride(cute::Int<1>{}, cute::Int<4>{}));
    auto rhs = make_shard_tensor(
        cute::make_tensor(cute::make_gmem_ptr(p + 128), rlay), rlay,
        make_shard_layout(rlay, mesh,
                          cute::make_tuple(shard::B{}, shard::S<1>{})));
    auto out = cute::make_tensor(cute::make_rmem_ptr(&o), cute::Int<1>{});
    dot(lhs, rhs, out);
    p[0] = o;
}
}
#endif

#if CASE == 17 || CASE == ALL
namespace case_17 {
/// dot's block tier: a mesh that is not a whole number of warps.
__global__ void k(float *p) {
    __shared__ float ws[8];
    float o = 0.f;
    auto mesh = tmesh<16>();
    auto lay =
        cute::make_layout(cute::make_shape(cute::Int<4>{}, cute::Int<16>{}),
                          cute::make_stride(cute::Int<1>{}, cute::Int<4>{}));
    auto lhs = make_shard_tensor(
        cute::make_tensor(cute::make_gmem_ptr(p), lay), lay,
        make_shard_layout(lay, mesh, cute::make_tuple(shard::S<1>{})));
    auto rhs = make_shard_tensor(
        cute::make_tensor(cute::make_gmem_ptr(p + 64), lay), lay,
        make_shard_layout(lay, mesh, cute::make_tuple(shard::S<1>{})));
    auto out = cute::make_tensor(cute::make_rmem_ptr(&o), cute::Int<1>{});
    auto slots = cute::make_tensor(cute::make_smem_ptr(ws), cute::Int<8>{});
    dot(lhs, rhs, out, slots);
    p[0] = o;
}
}
#endif

#if CASE == 18 || CASE == ALL
namespace case_18 {
/// mma: operands that are not the atom's fragments.
__global__ void k(float *p) {
    float a[3] = {}, b[3] = {}, c[3] = {};
    auto at = cute::make_tensor(cute::make_rmem_ptr(&a[0]), cute::Int<3>{});
    auto bt = cute::make_tensor(cute::make_rmem_ptr(&b[0]), cute::Int<3>{});
    auto ct = cute::make_tensor(cute::make_rmem_ptr(&c[0]), cute::Int<3>{});
    mma(at, bt, ct);
    p[0] = c[0];
}
}
#endif

#if CASE == 19 || CASE == ALL
namespace case_19 {
/// ops::sync: a mesh whose scope is neither cta nor thread names no barrier.
__global__ void k() {
    using wlayout =
        cute::Layout<cute::Shape<cute::Int<32>>, cute::Stride<cute::Int<1>>>;
    Mesh<wlayout, TopologyLevel::topology_count> mesh{wlayout{}};
    sync(mesh);
}
}
#endif

#if CASE == 20 || CASE == ALL
namespace case_20 {
/// ops::sync: a CTA mesh handed no grid-barrier counter.
__global__ void k() {
    auto mesh = make_mesh<TopologyLevel::cta>(cute::make_shape(cute::Int<8>{}));
    sync(mesh);
}
}
#endif

#if CASE == 22 || CASE == ALL
namespace case_22 {
/// A reduced axis that divides into neither whole lanes nor whole warps.
__global__ void k(float *p) {
    float a = p[0], b = 0.f;
    auto src = flat_cell<48, true>(&a);
    auto dst = flat_cell<48, false>(&b);
    reduce<add_op, cute::tuple<cute::Int<0>>>(src, dst);
    p[0] = b;
}
}
#endif

#if CASE == 24 || CASE == ALL
namespace case_24 {
/// A ``copy_async_bulk`` source a mesh really does divide.
__global__ void k(float *p, float *q, uint64_t *bar) {
    auto mesh = tmesh<128>();
    auto src_lay =
        cute::make_layout(cute::make_shape(cute::Int<4>{}, cute::Int<128>{}),
                          cute::make_stride(cute::Int<128>{}, cute::Int<1>{}));
    auto dst_lay = cute::make_layout(cute::make_shape(cute::Int<512>{}),
                                     cute::make_stride(cute::Int<1>{}));
    auto src = make_shard_tensor(
        cute::make_tensor(cute::make_gmem_ptr(p), src_lay), src_lay,
        make_shard_layout(src_lay, mesh, cute::make_tuple(shard::S<1>{})));
    auto dst = make_shard_tensor(
        cute::make_tensor(cute::make_smem_ptr(q), dst_lay), dst_lay,
        make_shard_layout(dst_lay, mesh, cute::make_tuple(shard::B{})));
    tilefoundry::ops::copy_async_bulk<decltype(mesh)>(src, dst, bar);
}
}
#endif

#if CASE == 25 || CASE == ALL
namespace case_25 {
/// Warps 0 and 2 of a block: two whole warps, and a gap between them.
template <class D = void> __global__ void k() {
    using layout = cute::Layout<cute::Shape<cute::Int<2>, cute::Int<32>>,
                                cute::Stride<cute::Int<64>, cute::Int<1>>>;
    using mesh = dep_t<Mesh<layout, TopologyLevel::thread>, D>;
    static_assert(tilefoundry::is_warped(mesh{}), "whole warps, so warped");
    static_assert(int(cute::size(tilefoundry::as_warped(mesh{}).layout)) == 64);
    static_assert(sync_impl::warps_run_together<mesh>(),
                  "ops::sync: a mesh that skips warps names no barrier");
}
void use() { (void)&k<>; }
}
#endif
#if CASE == 26 || CASE == ALL
namespace case_26 {
/// The topology a mesh does not name.
template <class D = void> __global__ void k() {
    using mesh = dep_t<Mesh<cute::Layout<cute::Shape<cute::Int<32>>,
                                         cute::Stride<cute::Int<1>>>,
                            TopologyLevel::thread>,
                       D>;
    constexpr auto cta =
        tilefoundry::detail::topology_mode<TopologyLevel::cta>(mesh{});
    static_assert(int(cute::size(cta)) == 32, "unreachable");
}
void use() { (void)&k<>; }
}
#endif

#if CASE == 27 || CASE == ALL
namespace case_27 {
/// mma: an e4m3 A with a bf16 B of the e4m3 atom's length.
__global__ void k(float *p) {
    __nv_fp8_e4m3 a[16] = {};
    __nv_bfloat16 b[8] = {};
    float c[4] = {};
    auto at = cute::make_tensor(cute::make_rmem_ptr(&a[0]), cute::Int<16>{});
    auto bt = cute::make_tensor(cute::make_rmem_ptr(&b[0]), cute::Int<8>{});
    auto ct = cute::make_tensor(cute::make_rmem_ptr(&c[0]), cute::Int<4>{});
    mma(at, bt, ct);
    p[0] = c[0];
}
}
#endif

#if CASE == 28 || CASE == ALL
namespace case_28 {
/// mma: e4m3 A and B with a C that is not f32.
__global__ void k(double *p) {
    __nv_fp8_e4m3 a[16] = {}, b[8] = {};
    double c[4] = {};
    auto at = cute::make_tensor(cute::make_rmem_ptr(&a[0]), cute::Int<16>{});
    auto bt = cute::make_tensor(cute::make_rmem_ptr(&b[0]), cute::Int<8>{});
    auto ct = cute::make_tensor(cute::make_rmem_ptr(&c[0]), cute::Int<4>{});
    mma(at, bt, ct);
    p[0] = c[0];
}
}
#endif

#if CASE == 29 || CASE == ALL
namespace case_29 {
/// mma: e4m3 operands whose B has the bf16 atom's length.
__global__ void k(float *p) {
    __nv_fp8_e4m3 a[16] = {}, b[4] = {};
    float c[4] = {};
    auto at = cute::make_tensor(cute::make_rmem_ptr(&a[0]), cute::Int<16>{});
    auto bt = cute::make_tensor(cute::make_rmem_ptr(&b[0]), cute::Int<4>{});
    auto ct = cute::make_tensor(cute::make_rmem_ptr(&c[0]), cute::Int<4>{});
    mma(at, bt, ct);
    p[0] = c[0];
}
}
#endif

#if CASE == 30 || CASE == ALL
namespace case_30 {
/// copy_async: a run of two one-byte elements. Its word is wider than one
/// element, but cp.async moves no word narrower than 4 bytes.
__global__ void k(unsigned char *g) {
    __shared__ unsigned char s[16];
    auto src = cute::make_tensor(cute::make_gmem_ptr(g),
                                 cute::make_layout(cute::Int<2>{}));
    auto dst = cute::make_tensor(cute::make_smem_ptr(s),
                                 cute::make_layout(cute::Int<2>{}));
    copy_async(src, dst);
}
}
#endif

#if CASE == 31 || CASE == ALL
namespace case_31 {
/// copy_async_bulk: a row major (8, 8) source into a column major tile. Each
/// side is one run, but the bulk tier would land the source transposed.
__global__ void k(float *p, float *q, uint64_t *bar) {
    auto mesh = tmesh<32>();
    auto src_lay =
        cute::make_layout(cute::make_shape(cute::Int<8>{}, cute::Int<8>{}),
                          cute::make_stride(cute::Int<8>{}, cute::Int<1>{}));
    auto dst_lay =
        cute::make_layout(cute::make_shape(cute::Int<8>{}, cute::Int<8>{}),
                          cute::make_stride(cute::Int<1>{}, cute::Int<8>{}));
    auto src = make_shard_tensor(
        cute::make_tensor(cute::make_gmem_ptr(p), src_lay), src_lay,
        make_shard_layout(src_lay, mesh, cute::make_tuple(shard::B{})));
    auto dst = make_shard_tensor(
        cute::make_tensor(cute::make_smem_ptr(q), dst_lay), dst_lay,
        make_shard_layout(dst_lay, mesh, cute::make_tuple(shard::B{})));
    tilefoundry::ops::copy_async_bulk<decltype(mesh)>(src, dst, bar);
}
}
#endif

#if CASE == 32 || CASE == ALL
namespace case_32 {
/// remote: shared memory that CTAs split. No pointer addresses another CTA's.
template <class D = void> __global__ void k(float *s, float *q) {
    auto ctas = make_mesh<TopologyLevel::cta>(cute::make_shape(cute::Int<8>{}));
    dep_t<decltype(ctas), D> mesh = ctas;
    auto layout = cute::make_layout(
        cute::make_shape(cute::Int<8>{}, cute::Int<4>{}), cute::GenRowMajor{});
    auto t = make_shard_tensor(
        cute::make_tensor(cute::make_smem_ptr(s), layout), layout,
        make_shard_layout(layout, mesh, cute::make_tuple(shard::S<0>{})));
    q[0] = tilefoundry::local_tensor(
        t.remote(cute::make_tuple(cute::Int<0>{}, 1)))(0);
}
void use() { (void)&k<>; }
}
#endif

#if CASE == 33 || CASE == ALL
namespace case_33 {
/// remote: a card axis with stride zero, which would read the own part.
template <class D = void> __global__ void k(float *p, float *q) {
    using cards =
        cute::Layout<cute::Shape<cute::Int<2>>, cute::Stride<cute::Int<1>>>;
    auto layout =
        cute::make_layout(cute::make_shape(cute::Int<2>{}, cute::Int<4>{}),
                          cute::make_stride(cute::Int<0>{}, cute::Int<1>{}));
    auto t = make_shard_tensor(
        cute::make_tensor(cute::make_gmem_ptr(p), layout), layout,
        make_shard_layout(layout,
                          dep_t<Mesh<cards, TopologyLevel::gpu>, D>{cards{}},
                          cute::make_tuple(shard::S<0>{})));
    q[0] = tilefoundry::local_tensor(
        t.remote(cute::make_tuple(cute::Int<0>{}, 1)))(0);
}
void use() { (void)&k<>; }
}
#endif

#if CASE == 34 || CASE == ALL
namespace case_34 {
/// remote: a mode that two mesh axes split. One coord names no part of it.
template <class D = void> __global__ void k(float *p, float *q) {
    dep_t<decltype(tmesh<8, 32>()), D> mesh = tmesh<8, 32>();
    auto layout = cute::make_layout(cute::make_shape(cute::Int<256>{}));
    auto t = make_shard_tensor(
        cute::make_tensor(cute::make_gmem_ptr(p), layout), layout,
        make_shard_layout(layout, mesh,
                          cute::make_tuple(shard::S<0>{}, shard::S<0>{})));
    q[0] = tilefoundry::local_tensor(
        t.remote(cute::make_tuple(cute::Int<0>{}, 1)))(0);
}
void use() { (void)&k<>; }
}
#endif
