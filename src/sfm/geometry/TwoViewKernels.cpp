// The two-view kernels at the build's own instruction set (SSE2, NEON), and the
// choice between them and the AVX2 set.
#include "sfm/geometry/TwoViewKernelsBody.h"

#include "core/Env.h"

#if defined(SS_TWO_VIEW_X86) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace sfm {

const TwoViewKernels kTwoViewBaseline = kBodies;

// AVX2 needs the OS to save the upper register halves as well as the CPU bit.
static bool cpuRunsAvx2() {
#if !defined(SS_TWO_VIEW_X86)
    return false;
#elif defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    constexpr int kAvxAndOsxsave = (1 << 28) | (1 << 27);
    if ((r[2] & kAvxAndOsxsave) != kAvxAndOsxsave || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] >> 5 & 1) != 0;
#else
    return __builtin_cpu_supports("avx2") != 0;
#endif
}

const TwoViewKernels* twoViewAvx2() {
    static const TwoViewKernels* const set =
        kTwoViewAvx2.epipolar && !spirula::env_on("SFM_NO_AVX2") && cpuRunsAvx2() ? &kTwoViewAvx2
                                                                                  : nullptr;
    return set;
}

const TwoViewKernels& twoViewKernels() {
    return twoViewAvx2() ? *twoViewAvx2() : kTwoViewBaseline;
}

}  // namespace sfm
