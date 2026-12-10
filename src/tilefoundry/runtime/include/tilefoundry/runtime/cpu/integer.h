/// Integer division and loop steps as the IR defines them, on host and device.
///
/// A dimension divides to the floor and takes the divisor's sign in its
/// remainder; C++ `/` and `%` truncate toward zero. Codegen calls these where
/// it cannot show that the dividend is not negative and the divisor positive.
/// Each returns the type `a / b` has, so two `int` operands stay 32-bit.
#pragma once

#include <type_traits>

#if defined(__CUDACC__)
#define TILEFOUNDRY_HOST_DEVICE __host__ __device__
#else
#define TILEFOUNDRY_HOST_DEVICE
#endif

namespace tilefoundry {

/// The floor of `a / b`, for a nonzero `b` and a floor that type holds.
template <class A, class B>
TILEFOUNDRY_HOST_DEVICE constexpr auto floor_div(A a, B b) -> decltype(a / b) {
    using T = decltype(a / b);
    static_assert(std::is_signed_v<T>,
                  "floor_div: codegen casts an unsigned operand first");
    T quotient = T(a) / T(b);
    bool inexact = T(a) % T(b) != 0;
    return inexact && ((T(a) < 0) != (T(b) < 0)) ? quotient - 1 : quotient;
}

/// `a - b * floor_div(a, b)`: zero or the sign of `b`; `b` is not zero.
///
/// Dividing by -1 leaves nothing, and is not asked of `%`: for the least value
/// of the type its quotient does not fit.
template <class A, class B>
TILEFOUNDRY_HOST_DEVICE constexpr auto floor_mod(A a, B b) -> decltype(a % b) {
    using T = decltype(a % b);
    static_assert(std::is_signed_v<T>,
                  "floor_mod: codegen casts an unsigned operand first");
    if (T(b) == T(-1))
        return T(0);
    T remainder = T(a) % T(b);
    bool opposite = remainder != 0 && ((remainder < 0) != (T(b) < 0));
    return opposite ? remainder + T(b) : remainder;
}

/// The index after `i` in a loop that runs while below `stop`: `i + step`, or
/// `stop` once that reaches it, so the last step stays within the type of `i`.
/// `i < stop` and `step > 0`.
template <class I, class S, class D>
TILEFOUNDRY_HOST_DEVICE constexpr auto next_index(I i, S stop, D step) -> I {
    static_assert(std::is_signed_v<I>, "next_index: a loop index is signed");
    using U = std::make_unsigned_t<I>;
    return U(I(stop)) - U(i) <= U(I(step)) ? I(stop) : I(i + I(step));
}

}
