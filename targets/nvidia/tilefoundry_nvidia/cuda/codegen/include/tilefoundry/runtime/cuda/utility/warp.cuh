/// Warp-level hardware primitives.
#pragma once

namespace warp_util {

/// Whether __shfl_xor_sync accepts T directly.
template <class T>
inline constexpr bool is_shuffle_native_v =
    std::is_same_v<T, float> || std::is_same_v<T, double> ||
    std::is_same_v<T, int> || std::is_same_v<T, unsigned int> ||
    std::is_same_v<T, long long> || std::is_same_v<T, unsigned long long>;

/// Shuffle native values directly and aggregates word by word.
template <class T> struct ShuffleXor {
    __device__ T operator()(T value, int lane_mask,
                            unsigned member_mask) const {
        if constexpr (is_shuffle_native_v<T>) {
            return __shfl_xor_sync(member_mask, value, lane_mask);
        } else {
            static_assert(
                sizeof(T) % sizeof(unsigned) == 0,
                "shuffle_xor: type size must be a multiple of 4 bytes");
            constexpr int kWords = int(sizeof(T) / sizeof(unsigned));
            T out = value;
            unsigned *dst = reinterpret_cast<unsigned *>(&out);
            for (int i = 0; i < kWords; ++i)
                dst[i] = __shfl_xor_sync(member_mask, dst[i], lane_mask);
            return out;
        }
    }
};

}

/// Exchange ``value`` with the lane whose id differs in ``lane_mask``.
template <class T>
__device__ inline T shuffle_xor(T value, int lane_mask,
                                unsigned member_mask = 0xFFFFFFFFu) {
    return warp_util::ShuffleXor<T>{}(value, lane_mask, member_mask);
}

/// Fold ``value`` across ``Width`` lanes, every lane left holding the total.
template <class Combine, int Width = 32, class T>
__device__ inline T warp_reduce(T value) {
    static_assert(Width >= 2 && Width <= 32 && (Width & (Width - 1)) == 0,
                  "warp_reduce: Width must be a power of two up to 32");
    for (int delta = Width >> 1; delta > 0; delta >>= 1)
        value = Combine{}(value, shuffle_xor(value, delta));
    return value;
}
