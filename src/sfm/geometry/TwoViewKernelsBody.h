// The kernel bodies over a four-double vector, compiled once per instruction set
// by TwoViewKernels.cpp and TwoViewKernelsAvx2.cpp. Internal linkage throughout.
#pragma once

#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#include <immintrin.h>
#define SS_TWO_VIEW_X86 1
#else
#include <math.h>
#endif

#include "sfm/geometry/TwoViewKernels.h"

namespace sfm {
namespace {

#if defined(SS_TWO_VIEW_X86) && defined(__AVX2__)
struct D4 {
    __m256d v;
};
inline D4 load(const double* p) { return {_mm256_loadu_pd(p)}; }
inline void store(double* p, D4 a) { _mm256_storeu_pd(p, a.v); }
inline D4 all(double x) { return {_mm256_set1_pd(x)}; }
inline D4 operator+(D4 a, D4 b) { return {_mm256_add_pd(a.v, b.v)}; }
inline D4 operator-(D4 a, D4 b) { return {_mm256_sub_pd(a.v, b.v)}; }
inline D4 operator*(D4 a, D4 b) { return {_mm256_mul_pd(a.v, b.v)}; }
inline D4 operator/(D4 a, D4 b) { return {_mm256_div_pd(a.v, b.v)}; }
inline D4 root(D4 a) { return {_mm256_sqrt_pd(a.v)}; }
inline D4 less(D4 a, D4 b) { return {_mm256_cmp_pd(a.v, b.v, _CMP_LT_OQ)}; }
inline D4 both(D4 a, D4 b) { return {_mm256_and_pd(a.v, b.v)}; }
inline D4 flip(D4 a, D4 sign) { return {_mm256_xor_pd(a.v, sign.v)}; }
inline D4 pick(D4 m, D4 a, D4 b) { return {_mm256_blendv_pd(b.v, a.v, m.v)}; }
inline int bits(D4 m) { return _mm256_movemask_pd(m.v); }
#elif defined(SS_TWO_VIEW_X86)
struct D4 {
    __m128d l, h;
};
inline D4 load(const double* p) { return {_mm_loadu_pd(p), _mm_loadu_pd(p + 2)}; }
inline void store(double* p, D4 a) {
    _mm_storeu_pd(p, a.l);
    _mm_storeu_pd(p + 2, a.h);
}
inline D4 all(double x) { return {_mm_set1_pd(x), _mm_set1_pd(x)}; }
inline D4 operator+(D4 a, D4 b) { return {_mm_add_pd(a.l, b.l), _mm_add_pd(a.h, b.h)}; }
inline D4 operator-(D4 a, D4 b) { return {_mm_sub_pd(a.l, b.l), _mm_sub_pd(a.h, b.h)}; }
inline D4 operator*(D4 a, D4 b) { return {_mm_mul_pd(a.l, b.l), _mm_mul_pd(a.h, b.h)}; }
inline D4 operator/(D4 a, D4 b) { return {_mm_div_pd(a.l, b.l), _mm_div_pd(a.h, b.h)}; }
inline D4 root(D4 a) { return {_mm_sqrt_pd(a.l), _mm_sqrt_pd(a.h)}; }
inline D4 less(D4 a, D4 b) { return {_mm_cmplt_pd(a.l, b.l), _mm_cmplt_pd(a.h, b.h)}; }
inline D4 both(D4 a, D4 b) { return {_mm_and_pd(a.l, b.l), _mm_and_pd(a.h, b.h)}; }
inline D4 flip(D4 a, D4 sign) { return {_mm_xor_pd(a.l, sign.l), _mm_xor_pd(a.h, sign.h)}; }
inline D4 pick(D4 m, D4 a, D4 b) {
    return {_mm_or_pd(_mm_and_pd(m.l, a.l), _mm_andnot_pd(m.l, b.l)),
            _mm_or_pd(_mm_and_pd(m.h, a.h), _mm_andnot_pd(m.h, b.h))};
}
inline int bits(D4 m) { return _mm_movemask_pd(m.l) | _mm_movemask_pd(m.h) << 2; }
#else
// Loops the compiler turns into the target's own vectors. A mask lane is 0 or 1,
// and a sign lane is 0 or -0.
struct D4 {
    double v[4];
};
#define SS_LANES(expr)                              \
    D4 r;                                           \
    for (int i = 0; i < 4; i++) r.v[i] = (expr);    \
    return r
inline D4 load(const double* p) { SS_LANES(p[i]); }
inline void store(double* p, D4 a) {
    for (int i = 0; i < 4; i++) p[i] = a.v[i];
}
inline D4 all(double x) { SS_LANES(x); }
inline D4 operator+(D4 a, D4 b) { SS_LANES(a.v[i] + b.v[i]); }
inline D4 operator-(D4 a, D4 b) { SS_LANES(a.v[i] - b.v[i]); }
inline D4 operator*(D4 a, D4 b) { SS_LANES(a.v[i] * b.v[i]); }
inline D4 operator/(D4 a, D4 b) { SS_LANES(a.v[i] / b.v[i]); }
inline D4 root(D4 a) { SS_LANES(::sqrt(a.v[i])); }
inline D4 less(D4 a, D4 b) { SS_LANES(a.v[i] < b.v[i] ? 1.0 : 0.0); }
inline D4 both(D4 a, D4 b) { SS_LANES(a.v[i] * b.v[i]); }
inline D4 flip(D4 a, D4 sign) { SS_LANES(signbit(sign.v[i]) ? -a.v[i] : a.v[i]); }
inline D4 pick(D4 m, D4 a, D4 b) { SS_LANES(m.v[i] != 0 ? a.v[i] : b.v[i]); }
inline int bits(D4 m) {
    return (m.v[0] != 0) | (m.v[1] != 0) << 1 | (m.v[2] != 0) << 2 | (m.v[3] != 0) << 3;
}
#undef SS_LANES
#endif

inline D4 det3(const D4* A) {
    return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) +
           A[2] * (A[3] * A[7] - A[4] * A[6]);
}

inline void adjugate(const D4* A, D4* C) {
    C[0] = A[4] * A[8] - A[5] * A[7];
    C[1] = A[2] * A[7] - A[1] * A[8];
    C[2] = A[1] * A[5] - A[2] * A[4];
    C[3] = A[5] * A[6] - A[3] * A[8];
    C[4] = A[0] * A[8] - A[2] * A[6];
    C[5] = A[2] * A[3] - A[0] * A[5];
    C[6] = A[3] * A[7] - A[4] * A[6];
    C[7] = A[1] * A[6] - A[0] * A[7];
    C[8] = A[0] * A[4] - A[1] * A[3];
}

// M T for the scaling T of image 1.
inline void scaleColumns(D4* M, const PlaneScaling& T) {
    for (int r = 0; r < 3; r++) {
        D4* m = M + 3 * r;
        m[2] = all(T.tx) * m[0] + all(T.ty) * m[1] + m[2];
        m[0] = all(T.s) * m[0];
        m[1] = all(T.s) * m[1];
    }
}

// Householder QR of A^T for the 7 x 9 constraint matrix A. Applying the
// reflectors backwards to the last two axes gives its null space.
void epipolar(const double (*a)[4], const double (*b)[4], const PlaneScaling* from,
              double (*base)[4], double (*dir)[4], double (*cubic)[4]) {
    const D4 zero = all(0), one = all(1), two = all(2), tiny = all(1e-300);
    D4 M[7][9], tau[7], N[2][9];
    for (int k = 0; k < 7; k++)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) M[k][3 * i + j] = load(b[3 * k + i]) * load(a[3 * k + j]);
    for (int k = 0; k < 7; k++) {
        D4* v = M[k];
        D4 norm2 = zero;
        for (int i = k; i < 9; i++) norm2 = norm2 + v[i] * v[i];
        const D4 norm = root(norm2);
        // Reflect away from the larger component to avoid cancellation.
        v[k] = v[k] + pick(less(zero, v[k]), norm, zero - norm);
        norm2 = zero;
        for (int i = k; i < 9; i++) norm2 = norm2 + v[i] * v[i];
        tau[k] = pick(less(tiny, norm2), two / norm2, zero);
        for (int c = k + 1; c < 7; c++) {
            D4 d = zero;
            for (int i = k; i < 9; i++) d = d + v[i] * M[c][i];
            d = d * tau[k];
            for (int i = k; i < 9; i++) M[c][i] = M[c][i] - d * v[i];
        }
    }
    for (int q = 0; q < 2; q++) {
        for (int i = 0; i < 9; i++) N[q][i] = i == 7 + q ? one : zero;
        for (int k = 6; k >= 0; k--) {
            D4 d = zero;
            for (int i = k; i < 9; i++) d = d + M[k][i] * N[q][i];
            d = d * tau[k];
            for (int i = k; i < 9; i++) N[q][i] = N[q][i] - d * M[k][i];
        }
    }

    // det(base + r dir) is a cubic in r: sampled at r = -1, 0, 1, 2.
    D4 D[9], at2[9], atm1[9];
    for (int i = 0; i < 9; i++) {
        D[i] = N[0][i] - N[1][i];
        at2[i] = N[1][i] + two * D[i];
        atm1[i] = N[1][i] - D[i];
    }
    const D4 three = all(3), d0 = det3(N[1]), d1 = det3(N[0]), d2 = det3(at2), dm1 = det3(atm1);
    const D4 c3 = (d2 - three * d1 + three * d0 - dm1) / all(6);
    const D4 c2 = (d1 + dm1 - two * d0) / two;
    store(cubic[0], d0);
    store(cubic[1], d1 - d0 - c2 - c3);
    store(cubic[2], c2);
    store(cubic[3], c3);

    D4* out[2] = {N[1], D};
    for (D4* F : out) {
        if (!from) continue;
        scaleColumns(F, from[0]);  // T2^T F T1
        for (int c = 0; c < 3; c++) {
            F[6 + c] = all(from[1].tx) * F[c] + all(from[1].ty) * F[3 + c] + F[6 + c];
            F[c] = all(from[1].s) * F[c];
            F[3 + c] = all(from[1].s) * F[3 + c];
        }
    }
    for (int i = 0; i < 9; i++) {
        store(base[i], N[1][i]);
        store(dir[i], D[i]);
    }
}

// Columns l0 p0, l1 p1, l2 p2 that sum to p3: the projective frame of four rays.
inline void frameOf(const double (*p)[4], D4* B) {
    D4 q[4][3];
    for (int k = 0; k < 4; k++)
        for (int i = 0; i < 3; i++) q[k][i] = load(p[3 * k + i]);
    for (int c = 0; c < 3; c++) {
        D4 m[9];  // the first three rays as rows, with p3 in place of ray c
        for (int k = 0; k < 3; k++)
            for (int i = 0; i < 3; i++) m[3 * k + i] = q[k == c ? 3 : k][i];
        const D4 l = det3(m);
        for (int i = 0; i < 3; i++) B[3 * i + c] = l * q[c][i];
    }
}

void homography(const double (*a)[4], const double (*b)[4], const PlaneScaling* from,
                double (*H)[4], double (*Hinv)[4]) {
    D4 A[9], B[9], Ainv[9], M[9], C[9];
    frameOf(a, A);
    frameOf(b, B);
    adjugate(A, Ainv);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            M[3 * i + j] = B[3 * i] * Ainv[j] + B[3 * i + 1] * Ainv[3 + j] + B[3 * i + 2] * Ainv[6 + j];

    const D4 zero = all(0), one = all(1);
    D4 forward = zero;
    for (int k = 0; k < 4; k++) {
        D4 dot = zero;
        for (int i = 0; i < 3; i++)
            dot = dot + load(b[3 * k + i]) * (M[3 * i] * load(a[3 * k]) + M[3 * i + 1] * load(a[3 * k + 1]) +
                                              M[3 * i + 2] * load(a[3 * k + 2]));
        forward = forward + pick(less(zero, dot), one, zero - one);
    }
    const D4 sign = pick(less(forward, zero), all(-0.0), zero);
    for (D4& m : M) m = flip(m, sign);

    if (from) {
        scaleColumns(M, from[0]);  // T2^-1 M T1
        for (int c = 0; c < 3; c++) {
            M[c] = (M[c] - all(from[1].tx) * M[6 + c]) / all(from[1].s);
            M[3 + c] = (M[3 + c] - all(from[1].ty) * M[6 + c]) / all(from[1].s);
        }
    }
    adjugate(M, C);
    const D4 scale = one / det3(M);
    for (int i = 0; i < 9; i++) {
        store(H[i], M[i]);
        store(Hinv[i], C[i] * scale);
    }
}

struct Map3 {
    D4 m[9];
    explicit Map3(const double* M) {
        for (int i = 0; i < 9; i++) m[i] = all(M[i]);
    }
};

struct R3 {
    D4 x, y, z;
};
inline D4 dot(const R3& a, const R3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline R3 apply(const Map3& M, const R3& v) {
    return {M.m[0] * v.x + M.m[1] * v.y + M.m[2] * v.z, M.m[3] * v.x + M.m[4] * v.y + M.m[5] * v.z,
            M.m[6] * v.x + M.m[7] * v.y + M.m[8] * v.z};
}
inline R3 applyTransposed(const Map3& M, const R3& v) {
    return {M.m[0] * v.x + M.m[3] * v.y + M.m[6] * v.z, M.m[1] * v.x + M.m[4] * v.y + M.m[7] * v.z,
            M.m[2] * v.x + M.m[5] * v.y + M.m[8] * v.z};
}
// The same with v.z = 1, in the order the scalar code adds them.
inline R3 applyPixel(const Map3& M, D4 x, D4 y) {
    return {M.m[0] * x + M.m[1] * y + M.m[2], M.m[3] * x + M.m[4] * y + M.m[5],
            M.m[6] * x + M.m[7] * y + M.m[8]};
}

inline D4 magnitude(D4 a) { return pick(less(a, all(0)), all(0) - a, a); }

// A residual returns the lanes under the threshold and their squared errors.
struct SampsonPixel {
    Map3 F;
    SampsonPixel(const double* M, const double*) : F(M) {}
    D4 operator()(const TwoViewArrays& p, int i, D4 thr2, D4& r2) const {
        const D4 x1 = load(p.x1 + i), y1 = load(p.y1 + i), x2 = load(p.x2 + i), y2 = load(p.y2 + i);
        const R3 l = applyPixel(F, x1, y1);
        const D4 u = F.m[0] * x2 + F.m[3] * y2 + F.m[6], v = F.m[1] * x2 + F.m[4] * y2 + F.m[7];
        const D4 num = x2 * l.x + y2 * l.y + l.z;
        const D4 den = l.x * l.x + l.y * l.y + u * u + v * v;
        r2 = num * num / den;
        return both(less(r2, thr2), less(all(1e-30), den));
    }
};

struct SampsonBearing {
    Map3 E;
    SampsonBearing(const double* M, const double*) : E(M) {}
    D4 operator()(const TwoViewArrays& p, int i, D4 thr2, D4& r2) const {
        const R3 a = {load(p.x1 + i), load(p.y1 + i), load(p.z1 + i)};
        const R3 b = {load(p.x2 + i), load(p.y2 + i), load(p.z2 + i)};
        const R3 Ea = apply(E, a), Eb = applyTransposed(E, b);
        const D4 num = dot(b, Ea), sa = dot(a, Eb);
        const R3 g1 = {Eb.x - a.x * sa, Eb.y - a.y * sa, Eb.z - a.z * sa};
        const R3 g2 = {Ea.x - b.x * num, Ea.y - b.y * num, Ea.z - b.z * num};
        const D4 den = dot(g1, g1) + dot(g2, g2);
        r2 = num * num / den;
        return both(less(r2, thr2), less(all(1e-30), den));
    }
};

// The transfers look at the reverse direction only when a lane survives the first.
struct TransferPixel {
    Map3 H, Hinv;
    TransferPixel(const double* M, const double* Minv) : H(M), Hinv(Minv) {}
    static D4 error(const Map3& M, D4 x, D4 y, D4 tx, D4 ty, D4& finite) {
        const R3 q = applyPixel(M, x, y);
        finite = less(all(1e-30), magnitude(q.z));
        const D4 dx = q.x / q.z - tx, dy = q.y / q.z - ty;
        return dx * dx + dy * dy;
    }
    D4 operator()(const TwoViewArrays& p, int i, D4 thr2, D4& r2) const {
        const D4 x1 = load(p.x1 + i), y1 = load(p.y1 + i), x2 = load(p.x2 + i), y2 = load(p.y2 + i);
        D4 ok1, ok2;
        r2 = error(H, x1, y1, x2, y2, ok1);
        const D4 forward = both(less(r2, thr2), ok1);
        if (!bits(forward)) return forward;
        r2 = r2 + error(Hinv, x2, y2, x1, y1, ok2);
        return both(both(less(r2, thr2), ok1), ok2);
    }
};

struct TransferBearing {
    Map3 H, Hinv;
    TransferBearing(const double* M, const double* Minv) : H(M), Hinv(Minv) {}
    static D4 error(const Map3& M, const R3& from, const R3& to, D4& ahead) {
        const R3 q = apply(M, from);
        const D4 d = dot(q, to);
        ahead = less(all(0), d);
        const R3 c = {q.y * to.z - q.z * to.y, q.z * to.x - q.x * to.z, q.x * to.y - q.y * to.x};
        return dot(c, c) / (d * d);
    }
    D4 operator()(const TwoViewArrays& p, int i, D4 thr2, D4& r2) const {
        const R3 a = {load(p.x1 + i), load(p.y1 + i), load(p.z1 + i)};
        const R3 b = {load(p.x2 + i), load(p.y2 + i), load(p.z2 + i)};
        D4 ok1, ok2;
        r2 = error(H, a, b, ok1);
        const D4 forward = both(less(r2, thr2), ok1);
        if (!bits(forward)) return forward;
        r2 = r2 + error(Hinv, b, a, ok2);
        return both(both(less(r2, thr2), ok1), ok2);
    }
};

constexpr int kMisses[16] = {4, 3, 3, 2, 3, 2, 2, 1, 3, 2, 2, 1, 2, 1, 1, 0};

template <class Residual>
int screen(const TwoViewArrays& p, const double* M, const double* Minv, double thr2, int need,
           double& score) {
    const Residual residual(M, Minv);
    const D4 limit = all(thr2);
    const int padded = (p.n + 3) / 4 * 4, allowed = padded - need;  // padding always misses
    D4 sum = all(0);
    int misses = 0;
    for (int i = 0; i < p.n; i += 4) {
        D4 r2;
        const D4 in = residual(p, i, limit, r2);
        misses += kMisses[bits(in)];
        if (misses > allowed) return -1;
        sum = sum + pick(in, r2, all(0));
    }
    double s[4];
    store(s, sum);
    score = s[0] + s[1] + s[2] + s[3] + thr2 * (p.n - (padded - misses));
    return padded - misses;
}

constexpr TwoViewKernels kBodies = {epipolar,
                                    homography,
                                    screen<SampsonPixel>,
                                    screen<SampsonBearing>,
                                    screen<TransferPixel>,
                                    screen<TransferBearing>};

}  // namespace
}  // namespace sfm
