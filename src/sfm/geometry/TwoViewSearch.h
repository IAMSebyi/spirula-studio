// The two-view RANSAC over the four-lane kernels: seven-point epipolar and
// four-point homography searches on pixels or unit bearings.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "sfm/geometry/Fundamental.h"
#include "sfm/geometry/Homography.h"
#include "sfm/geometry/LinAlg.h"
#include "sfm/geometry/TwoViewKernels.h"
#include "sfm/optim/Ransac.h"

namespace sfm {

// A homography with its inverse: the transfer errors need both.
struct HomographyModel {
    Mat3 H = mat3Identity(), Hinv = mat3Identity();
};

namespace two_view_detail {

// A search bounded at exactly the useful inlier count misses models that noise
// leaves just short of it, so the bounds sit this far below it.
inline constexpr double kEpipolarSlack = 0.7, kHomographySlack = 0.6;

inline int slackened(double useful, double slack) { return (int)std::ceil(slack * useful); }

inline double axisZ(const Vec2&) { return 1; }
inline double axisZ(const Vec3& v) { return v.z; }

// Matched points as the kernels read them. `Point` is Vec2 pixels or Vec3 rays.
template <class Point>
class Correspondences {
public:
    static constexpr bool kPixels = std::is_same_v<Point, Vec2>;
    static constexpr int kAxes = kPixels ? 2 : 3;

    Correspondences(const std::vector<Point>& p1, const std::vector<Point>& p2) : p1(p1), p2(p2) {
        const size_t n = p1.size(), stride = (n + 3) / 4 * 4;
        store_.assign(2 * kAxes * stride + 3, std::numeric_limits<double>::quiet_NaN());
        double* at = store_.data();
        while ((uintptr_t)at % 32) at++;
        const double* axis[2][3] = {};
        for (int image = 0; image < 2; image++)
            for (int c = 0; c < kAxes; c++, at += stride) {
                const std::vector<Point>& p = image ? p2 : p1;
                for (size_t i = 0; i < n; i++) at[i] = c == 0 ? p[i].x : c == 1 ? p[i].y : axisZ(p[i]);
                axis[image][c] = at;
            }
        arrays = {axis[0][0], axis[0][1], axis[0][2], axis[1][0], axis[1][1], axis[1][2], (int)n};
    }
    Correspondences(const Correspondences&) = delete;
    Correspondences& operator=(const Correspondences&) = delete;

    const std::vector<Point>&p1, &p2;
    TwoViewArrays arrays;
    const TwoViewKernels* kernels = &twoViewKernels();

private:
    std::vector<double> store_;
};

// Loads samples of K points into lanes. Pixels are Hartley-normalized once over
// the whole pair; bearings are well conditioned as they are.
template <class Point, int K>
class SampleLanes {
public:
    explicit SampleLanes(const Correspondences<Point>& c) : c_(c) {
        if constexpr (Correspondences<Point>::kPixels) {
            std::vector<int> every(c.p1.size());
            std::iota(every.begin(), every.end(), 0);
            const Mat3 T1 = hartleyNormalize(c.p1, every, n1_), T2 = hartleyNormalize(c.p2, every, n2_);
            scaling_[0] = {T1[0], T1[2], T1[5]};
            scaling_[1] = {T2[0], T2[2], T2[5]};
        }
    }

    void load(const int* samples) const {
        const bool pixels = Correspondences<Point>::kPixels;
        const std::vector<Point>&q1 = pixels ? n1_ : c_.p1, &q2 = pixels ? n2_ : c_.p2;
        for (int lane = 0; lane < kTwoViewLanes; lane++)
            for (int k = 0; k < K; k++) {
                const int i = samples[lane * K + k];
                const Point &a = q1[i], &b = q2[i];
                a_[3 * k][lane] = a.x, a_[3 * k + 1][lane] = a.y, a_[3 * k + 2][lane] = axisZ(a);
                b_[3 * k][lane] = b.x, b_[3 * k + 1][lane] = b.y, b_[3 * k + 2][lane] = axisZ(b);
            }
    }

protected:
    const PlaneScaling* scaling() const {
        return Correspondences<Point>::kPixels ? scaling_ : nullptr;
    }

    const Correspondences<Point>& c_;
    std::vector<Point> n1_, n2_;
    PlaneScaling scaling_[2] = {};
    alignas(32) mutable double a_[3 * K][4], b_[3 * K][4];
};

// Seven-point solver: up to three singular members of each sample's pencil.
template <class Point>
struct EpipolarFit : SampleLanes<Point, 7> {
    static constexpr int kBatch = kTwoViewLanes, kModels = 3;
    using SampleLanes<Point, 7>::SampleLanes;

    void operator()(const int* samples, Mat3* models, int* counts) const {
        this->load(samples);
        alignas(32) double base[9][4], dir[9][4], cubic[4][4];
        this->c_.kernels->epipolar(this->a_, this->b_, this->scaling(), base, dir, cubic);
        for (int lane = 0; lane < kBatch; lane++) {
            double roots[3];
            counts[lane] = solveCubicReal(cubic[3][lane], cubic[2][lane], cubic[1][lane],
                                          cubic[0][lane], roots);
            for (int r = 0; r < counts[lane]; r++)
                for (int i = 0; i < 9; i++)
                    models[lane * kModels + r][i] = base[i][lane] + roots[r] * dir[i][lane];
        }
    }
};

template <class Point>
struct HomographyFit : SampleLanes<Point, 4> {
    static constexpr int kBatch = kTwoViewLanes, kModels = 1;
    using SampleLanes<Point, 4>::SampleLanes;

    void operator()(const int* samples, HomographyModel* models, int* counts) const {
        this->load(samples);
        alignas(32) double H[9][4], Hinv[9][4];
        this->c_.kernels->homography(this->a_, this->b_, this->scaling(), H, Hinv);
        for (int lane = 0; lane < kBatch; lane++) {
            counts[lane] = 1;
            for (int i = 0; i < 9; i++) {
                models[lane].H[i] = H[i][lane];
                models[lane].Hinv[i] = Hinv[i][lane];
            }
        }
    }
};

// Sampson error with its transpose prepared once per model.
template <class Point>
struct EpipolarResidual {
    const Correspondences<Point>& c;
    mutable Mat3 Et{};

    void prepare(const Mat3& E) const { Et = transpose(E); }
    double operator()(const Mat3& E, int i) const {
        if constexpr (Correspondences<Point>::kPixels) return sampsonSq(E, Et, c.p1[i], c.p2[i]);
        else return sampsonSqBearing(E, Et, c.p1[i], c.p2[i]);
    }
    int screen(const Mat3& E, double thr2, int need, double& score) const {
        const auto kernel = Correspondences<Point>::kPixels ? c.kernels->sampson : c.kernels->sampson_bearing;
        return kernel(c.arrays, E.data(), nullptr, thr2, need, score);
    }
};

template <class Point>
struct TransferResidual {
    const Correspondences<Point>& c;
    double thr2;

    double operator()(const HomographyModel& m, int i) const {
        if constexpr (Correspondences<Point>::kPixels)
            return symmetricTransferSq(m.H, m.Hinv, c.p1[i], c.p2[i]);
        else return angularTransferSq(m.H, m.Hinv, c.p1[i], c.p2[i], thr2);
    }
    int screen(const HomographyModel& m, double thr, int need, double& score) const {
        const auto kernel = Correspondences<Point>::kPixels ? c.kernels->transfer : c.kernels->transfer_bearing;
        return kernel(c.arrays, m.H.data(), m.Hinv.data(), thr, need, score);
    }
};

inline std::vector<Mat3> refitEpipolar(const std::vector<Vec2>& p1, const std::vector<Vec2>& p2,
                                       const std::vector<int>& idx) {
    return estimateFundamental8(p1, p2, idx);
}
inline std::vector<Mat3> refitEpipolar(const std::vector<Vec3>& p1, const std::vector<Vec3>& p2,
                                       const std::vector<int>& idx) {
    return estimateEpipolar8Bearing(p1, p2, idx);
}
inline std::vector<Mat3> refitHomography(const std::vector<Vec2>& p1, const std::vector<Vec2>& p2,
                                         const std::vector<int>& idx) {
    return estimateHomography(p1, p2, idx);
}
inline std::vector<Mat3> refitHomography(const std::vector<Vec3>& p1, const std::vector<Vec3>& p2,
                                         const std::vector<int>& idx) {
    return estimateHomographyBearing(p1, p2, idx);
}

}  // namespace two_view_detail

// Seven-point search. A result with fewer than `useful` inliers counts as none,
// which is what bounds the search on a pair without geometry.
template <class Point>
RansacReport<Mat3> ransacEpipolar(const two_view_detail::Correspondences<Point>& c, int useful,
                                  RansacOptions opt) {
    using namespace two_view_detail;
    opt.min_useful_inliers = slackened(useful, kEpipolarSlack);
    const auto refit = [&](const std::vector<int>& s) { return refitEpipolar(c.p1, c.p2, s); };
    return loransac<Mat3>((int)c.p1.size(), 7, EpipolarFit<Point>(c), refit,
                          EpipolarResidual<Point>{c}, opt);
}

template <class Point>
RansacReport<HomographyModel> ransacHomography(const two_view_detail::Correspondences<Point>& c,
                                               double useful, RansacOptions opt) {
    using namespace two_view_detail;
    opt.min_useful_inliers = slackened(useful, kHomographySlack);
    const auto refit = [&](const std::vector<int>& s) {
        std::vector<HomographyModel> out;
        for (const Mat3& H : refitHomography(c.p1, c.p2, s)) out.push_back({H, inverse3(H)});
        return out;
    };
    return loransac<HomographyModel>((int)c.p1.size(), 4, HomographyFit<Point>(c), refit,
                                     TransferResidual<Point>{c, opt.max_error * opt.max_error}, opt);
}

}  // namespace sfm
