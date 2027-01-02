// Four-lane kernels of the two-view RANSAC: minimal solves and model screening.
//
// Each lane of a solve is one sample; each lane of a screen is one
// correspondence. The arithmetic is the same at every instruction set and never
// fused, so the choice of kernel does not change a result.
//
// Plain data only: the AVX2 file includes this, and an inline function compiled
// there could be the copy the linker keeps for every CPU.
#pragma once

namespace sfm {

inline constexpr int kTwoViewLanes = 4;

// Correspondences as coordinate arrays, padded to whole lanes with NaN. Pixel
// kernels leave z1 and z2 alone.
struct TwoViewArrays {
    const double *x1, *y1, *z1, *x2, *y2, *z2;
    int n;
};

// x' = s x + tx, y' = s y + ty: what normalized one image's points.
struct PlaneScaling {
    double s, tx, ty;
};

struct TwoViewKernels {
    // Seven rays a laid out [3 * point + axis][lane]. Every base + r * dir solves
    // b^T F a = 0; the singular ones have r a root of cubic[3] r^3 + .. + cubic[0].
    // With `from`, base and dir are returned for the points before scaling.
    void (*epipolar)(const double (*a)[4], const double (*b)[4], const PlaneScaling* from,
                     double (*base)[4], double (*dir)[4], double (*cubic)[4]);
    // Four rays to b ~ H a and its inverse, signed so most of them map forwards.
    void (*homography)(const double (*a)[4], const double (*b)[4], const PlaneScaling* from,
                       double (*H)[4], double (*Hinv)[4]);

    // Inliers under `thr2` and the MSAC score up to rounding, or -1 as soon as
    // `need` inliers are out of reach. Each matches the scalar residual it names.
    using Screen = int (*)(const TwoViewArrays& p, const double* M, const double* Minv,
                           double thr2, int need, double& score);
    Screen sampson;           // sampsonSq
    Screen sampson_bearing;   // sampsonSqBearing
    Screen transfer;          // symmetricTransferSq
    Screen transfer_bearing;  // angularTransferSq
};

extern const TwoViewKernels kTwoViewBaseline;
extern const TwoViewKernels kTwoViewAvx2;  // null entries where it was not built

// The AVX2 set when this CPU and OS run it, or null. SS_SFM_NO_AVX2=1 hides it.
const TwoViewKernels* twoViewAvx2();
const TwoViewKernels& twoViewKernels();

}  // namespace sfm
