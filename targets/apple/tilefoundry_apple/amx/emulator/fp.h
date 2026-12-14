#pragma once
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__)
typedef _Float16 amx_f16;
#else
/** Store binary16 bits and require arithmetic to use the AMX helpers. */
typedef struct {
    uint16_t bits;
} amx_f16;
#endif

#if defined(__aarch64__)

typedef struct {
    uint64_t fpcr, fpsr;
} fp_env;
/** Set round-to-nearest-even, DN=1, FZ=0, FZ16=0, and AH=0. */
static inline fp_env fp_env_enter(void) {
    fp_env old;
    __asm__ volatile("mrs %0, fpcr" : "=r"(old.fpcr));
    __asm__ volatile("mrs %0, fpsr" : "=r"(old.fpsr));
    uint64_t fpcr =
        (old.fpcr & ~((3ull << 22) | (1ull << 24) | (1ull << 19) | 3ull)) |
        (1ull << 25);
    __asm__ volatile("msr fpcr, %0" ::"r"(fpcr) : "memory");
    return old;
}
static inline void fp_env_leave(fp_env old) {
    __asm__ volatile("msr fpcr, %0" ::"r"(old.fpcr) : "memory");
    __asm__ volatile("msr fpsr, %0" ::"r"(old.fpsr) : "memory");
}

/** With DN=1, the hardware already returns the default NaN. */
#define fp_dn32(v) (v)
#define fp_dn64(v) (v)
#define FP16_ZERO ((amx_f16)0)
#define FP16_MINUS_ZERO ((amx_f16) - 0.0)
static inline float fp_f16_to_f32(amx_f16 x) { return x; }
static inline amx_f16 fp_add16(amx_f16 x, amx_f16 y) { return x + y; }
static inline amx_f16 fp_sub16(amx_f16 x, amx_f16 y) { return x - y; }
static inline amx_f16 fp_mul16(amx_f16 x, amx_f16 y) { return x * y; }
static inline amx_f16 fp_neg16(amx_f16 x) { return -x; }
static inline int fp_le0_16(amx_f16 x) { return x <= (amx_f16)0; }

static inline amx_f16 fp_fma16(amx_f16 x, amx_f16 y, amx_f16 z) {
    __asm("fmadd %h0, %h1, %h2, %h3" : "=w"(z) : "w"(x), "w"(y), "w"(z));
    return z;
}
static inline float fp_fma32(float x, float y, float z) {
    __asm("fmadd %s0, %s1, %s2, %s3" : "=w"(z) : "w"(x), "w"(y), "w"(z));
    return z;
}
static inline double fp_fma64(double x, double y, double z) {
    __asm("fmadd %d0, %d1, %d2, %d3" : "=w"(z) : "w"(x), "w"(y), "w"(z));
    return z;
}
static inline amx_f16 fp_fms16(amx_f16 x, amx_f16 y, amx_f16 z) {
    __asm("fmsub %h0, %h1, %h2, %h3" : "=w"(z) : "w"(x), "w"(y), "w"(z));
    return z;
}
static inline float fp_fms32(float x, float y, float z) {
    __asm("fmsub %s0, %s1, %s2, %s3" : "=w"(z) : "w"(x), "w"(y), "w"(z));
    return z;
}
static inline double fp_fms64(double x, double y, double z) {
    __asm("fmsub %d0, %d1, %d2, %d3" : "=w"(z) : "w"(x), "w"(y), "w"(z));
    return z;
}
static inline amx_f16 fp_min16(amx_f16 x, amx_f16 z) {
    __asm("fmin %h0, %h1, %h2" : "=w"(z) : "w"(x), "w"(z));
    return z;
}
static inline float fp_min32(float x, float z) {
    __asm("fmin %s0, %s1, %s2" : "=w"(z) : "w"(x), "w"(z));
    return z;
}
static inline double fp_min64(double x, double z) {
    __asm("fmin %d0, %d1, %d2" : "=w"(z) : "w"(x), "w"(z));
    return z;
}
static inline amx_f16 fp_max16(amx_f16 x, amx_f16 z) {
    __asm("fmax %h0, %h1, %h2" : "=w"(z) : "w"(x), "w"(z));
    return z;
}
static inline float fp_max32(float x, float z) {
    __asm("fmax %s0, %s1, %s2" : "=w"(z) : "w"(x), "w"(z));
    return z;
}
static inline double fp_max64(double x, double z) {
    __asm("fmax %d0, %d1, %d2" : "=w"(z) : "w"(x), "w"(z));
    return z;
}

/** Convert the binary16 bits in the low half of val to binary32. */
static inline float fp_cvt_s_h(float val) {
    __asm("fcvt %s0, %h0" : "=w"(val) : "0"(val));
    return val;
}
/** Convert the low 32 bits to binary16 and return zero-extended bits. */
static inline int64_t fp_cvt_h_s(int64_t val) {
    __asm("fcvt %h0, %s0" : "=w"(val) : "0"(val));
    return val;
}

#else

#include <fenv.h>
#include <math.h>

#if __FLT_EVAL_METHOD__ != 0
#error "portable AMX floating point needs __FLT_EVAL_METHOD__ == 0"
#endif
#if defined(__FAST_MATH__)
#error "portable AMX floating point does not work with -ffast-math"
#endif

typedef fenv_t fp_env;
/** Set round-to-nearest-even and preserve subnormals.
 * Requires IEEE binary32/binary64 evaluated at their own precision,
 * with -fno-fast-math and -ffp-contract=off.
 */
static inline fp_env fp_env_enter(void) {
    fenv_t old;
    fegetenv(&old);
    fesetenv(FE_DFL_ENV);
    return old;
}
static inline void fp_env_leave(fp_env old) { fesetenv(&old); }

static inline uint16_t fp_b16(amx_f16 x) {
    uint16_t u;
    memcpy(&u, &x, 2);
    return u;
}
static inline amx_f16 fp_h16(uint16_t u) {
    amx_f16 x;
    memcpy(&x, &u, 2);
    return x;
}
static inline uint32_t fp_b32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}
static inline float fp_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, 4);
    return x;
}
static inline uint64_t fp_b64(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}
static inline double fp_f64(uint64_t u) {
    double x;
    memcpy(&x, &u, 8);
    return x;
}

#define FP_DN16 0x7e00u
static inline float fp_dn32(float v) {
    return v != v ? fp_f32(0x7fc00000u) : v;
}
static inline double fp_dn64(double v) {
    return v != v ? fp_f64(0x7ff8000000000000ull) : v;
}
#define FP16_ZERO fp_h16(0)
#define FP16_MINUS_ZERO fp_h16(0x8000)

/** Widen binary16 bits exactly and return the default NaN for NaN inputs. */
static inline float fp_h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31,
             m = h & 0x3ffu;
    if (e == 31)
        return m ? fp_f32(0x7fc00000u) : fp_f32(s | 0x7f800000u);
    if (e == 0) {
        float v = (float)m * 0x1p-24f;
        return s ? -v : v;
    }
    return fp_f32(s | ((e + 112) << 23) | (m << 13));
}

/** Round binary64 to binary16 bits once, to nearest even.
 * A rounding carry can advance the exponent or produce infinity.
 * NaN inputs produce the default NaN.
 */
static inline uint16_t fp_d2h(double d) {
    uint64_t u = fp_b64(d);
    uint16_t s = (uint16_t)((u >> 48) & 0x8000u);
    int be = (int)((u >> 52) & 0x7ff);
    uint64_t m = u & ((1ull << 52) - 1);
    if (be == 0x7ff)
        return m ? FP_DN16 : (uint16_t)(s | 0x7c00u);
    if (be == 0)
        return s;
    int e = be - 1023;
    if (e >= 16)
        return s | 0x7c00u;
    m |= 1ull << 52;
    int q = e - 10 < -24 ? -24 : e - 10;
    int sh = q - (e - 52);
    if (sh >= 64)
        return s;
    uint64_t n = m >> sh, rem = m & ((1ull << sh) - 1), half = 1ull << (sh - 1);
    n += rem > half || (rem == half && (n & 1));
    return (uint16_t)(s | (q == -24 ? n : ((uint64_t)(e + 14) << 10) + n));
}

/** Round a + b to odd before rounding again to at most 51 bits. */
static inline double fp_add_odd(double a, double b) {
    double s = a + b;
    if (s != s || s - s != 0)
        return s;
    double bb = s - a, err = (a - (s - bb)) + (b - bb);
    uint64_t u = fp_b64(s);
    if (err != 0 && !(u & 1))
        u += ((err > 0) == (s > 0)) ? 1 : -1;
    return fp_f64(u);
}

static inline float fp_f16_to_f32(amx_f16 x) { return fp_h2f(fp_b16(x)); }
/** Add two finite binary16 values exactly in binary64 before narrowing. */
static inline amx_f16 fp_add16(amx_f16 x, amx_f16 y) {
    return fp_h16(fp_d2h((double)fp_f16_to_f32(x) + fp_f16_to_f32(y)));
}
static inline amx_f16 fp_neg16(amx_f16 x) {
    return fp_h16(fp_b16(x) ^ 0x8000u);
}
static inline amx_f16 fp_sub16(amx_f16 x, amx_f16 y) {
    return fp_add16(x, fp_neg16(y));
}
/** Multiply two finite binary16 values exactly in binary64 before narrowing. */
static inline amx_f16 fp_mul16(amx_f16 x, amx_f16 y) {
    return fp_h16(fp_d2h((double)fp_f16_to_f32(x) * fp_f16_to_f32(y)));
}
static inline int fp_le0_16(amx_f16 x) { return fp_f16_to_f32(x) <= 0.f; }

/** Evaluate z + x*y with one rounding to binary16.
 * The product is exact in binary64 and the intermediate sum rounds to odd.
 */
static inline amx_f16 fp_fma16(amx_f16 x, amx_f16 y, amx_f16 z) {
    double p = (double)fp_f16_to_f32(x) * fp_f16_to_f32(y);
    return fp_h16(fp_d2h(fp_add_odd(p, fp_f16_to_f32(z))));
}
static inline float fp_fma32(float x, float y, float z) {
    return fp_dn32((float)fp_add_odd((double)x * y, z));
}
static inline double fp_fma64(double x, double y, double z) {
    return fp_dn64(fma(x, y, z));
}
/** Evaluate z - x*y in one rounding. A NaN result uses the default NaN. */
static inline amx_f16 fp_fms16(amx_f16 x, amx_f16 y, amx_f16 z) {
    return fp_fma16(fp_neg16(x), y, z);
}
static inline float fp_fms32(float x, float y, float z) {
    return fp_fma32(-x, y, z);
}
static inline double fp_fms64(double x, double y, double z) {
    return fp_fma64(-x, y, z);
}

/** ARM minimum uses the default NaN and orders negative zero below positive
 * zero. */
static inline float fp_min32(float x, float z) {
    if (x != x || z != z)
        return fp_f32(0x7fc00000u);
    return x < z ? x : z < x ? z : fp_f32(fp_b32(x) | fp_b32(z));
}
/** ARM maximum uses the default NaN and orders negative zero below positive
 * zero. */
static inline float fp_max32(float x, float z) {
    if (x != x || z != z)
        return fp_f32(0x7fc00000u);
    return x > z ? x : z > x ? z : fp_f32(fp_b32(x) & fp_b32(z));
}
static inline double fp_min64(double x, double z) {
    if (x != x || z != z)
        return fp_f64(0x7ff8000000000000ull);
    return x < z ? x : z < x ? z : fp_f64(fp_b64(x) | fp_b64(z));
}
static inline double fp_max64(double x, double z) {
    if (x != x || z != z)
        return fp_f64(0x7ff8000000000000ull);
    return x > z ? x : z > x ? z : fp_f64(fp_b64(x) & fp_b64(z));
}
static inline amx_f16 fp_min16(amx_f16 x, amx_f16 z) {
    float a = fp_f16_to_f32(x), b = fp_f16_to_f32(z);
    if (a != a || b != b)
        return fp_h16(FP_DN16);
    return a < b ? x : b < a ? z : fp_h16(fp_b16(x) | fp_b16(z));
}
static inline amx_f16 fp_max16(amx_f16 x, amx_f16 z) {
    float a = fp_f16_to_f32(x), b = fp_f16_to_f32(z);
    if (a != a || b != b)
        return fp_h16(FP_DN16);
    return a > b ? x : b > a ? z : fp_h16(fp_b16(x) & fp_b16(z));
}

static inline float fp_cvt_s_h(float val) {
    return fp_h2f((uint16_t)fp_b32(val));
}
static inline int64_t fp_cvt_h_s(int64_t val) {
    return fp_d2h(fp_f32((uint32_t)val));
}

#endif

static inline int fp_clz32(uint32_t v) { return v ? __builtin_clz(v) : 32; }
