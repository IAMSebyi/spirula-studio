#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "sfm/map/GlobalReconstruction.h"
#include "sfm/map/RigRotationEstimate.h"
#include "sfm/map/RotationAverage.h"
#include "sfm/tests/TestMain.h"

using namespace sfm;

static double rotErrDeg(const Mat3& a, const Mat3& b) {
    return so3Log(mul(a, transpose(b))).norm() * (180.0 / M_PI);
}

static int testRigRotationEstimate(int, char**) {
    int failures = 0;
    auto check = [&](bool ok, const char* name) {
        std::printf("%s: %s\n", name, ok ? "PASS" : "FAIL");
        failures += !ok;
    };

    // 1. Consensus recovers true rotation despite >50% outliers (deterministic voting).
    {
        const Mat3 truth = angleAxisToRotation({0.12, -2.95, 0.08});
        std::vector<Mat3> samples;
        for (int i = 0; i < 4; i++)
            samples.push_back(mul(angleAxisToRotation({0.002 * i, -0.001 * i, 0.0015 * i}), truth));
        for (int i = 0; i < 5; i++)
            samples.push_back(angleAxisToRotation({0.7 * (i + 1), -0.4 * (i + 2), 0.3 * i}));
        RigRotationOptions opt;
        opt.calib.min_frames = 3;
        opt.calib.max_spread_deg = 1.0;
        Mat3 est;
        double spread = 0.0;
        const int inl = estimateRelativeRotationRobust(samples, opt, est, spread);
        check(inl == 4 && rotErrDeg(est, truth) < 0.5 && spread < 0.5,
              "robust SO(3) consensus handles >50% outliers");
    }

    // 2. Dual-fisheye / refinable 2-lens rig estimated from same-frame pairs and locked for averaging.
    {
        const Mat3 R10 = angleAxisToRotation({0.02, 3.12, -0.015});
        RigTable rigs;
        RigSpec spec;
        spec.name = "dual";
        spec.members.resize(2);
        spec.members[0].has_ext = true;
        spec.members[0].ext = {mat3Identity(), {0, 0, 0}};
        spec.members[0].ext_fixed = false;
        spec.members[1].has_ext = true;
        spec.members[1].ext = dualFisheyeNominal();
        spec.members[1].ext_fixed = false;
        spec.members[1].dof = kRigDofAxial;
        spec.frames = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}};
        rigs.rigs.push_back(spec);
        rigs.index(10);

        MatchesDatabase db;
        db.images.resize(10);
        std::vector<RelativeViewEdge> edges;
        auto add = [&](uint32_t a, uint32_t b, const Mat3& R) {
            TwoViewMatches pair;
            pair.image1 = a;
            pair.image2 = b;
            db.pairs.push_back(pair);
            RelativeViewEdge e;
            e.status = RelativeViewStatus::Accepted;
            e.inliers = 120;
            e.pose.R = R;
            edges.push_back(e);
        };
        std::vector<Mat3> truth(10);
        for (uint32_t f = 0; f < 5; f++) {
            const Mat3 Rf = angleAxisToRotation({0.04 * f, -0.07 * f, 0.05 * f});
            truth[2 * f] = Rf;
            truth[2 * f + 1] = mul(R10, Rf);
        }
        // Temporal edges inside each lens + reversed/forward same-frame pairs.
        for (uint32_t f = 0; f + 1 < 5; f++) {
            add(2 * f, 2 * (f + 1), mul(truth[2 * (f + 1)], transpose(truth[2 * f])));
            add(2 * f + 1, 2 * (f + 1) + 1,
                mul(truth[2 * (f + 1) + 1], transpose(truth[2 * f + 1])));
        }
        for (uint32_t f = 0; f < 5; f++) {
            const Mat3 noise = angleAxisToRotation({0.002 * (int(f) - 2), 0.001, -0.001});
            const Mat3 rel = mul(noise, R10);
            if (f % 2 == 0) add(2 * f, 2 * f + 1, rel);
            else add(2 * f + 1, 2 * f, transpose(rel));
        }
        // Cross-frame pair must be ignored by same-frame rig estimation.
        add(0, 3, angleAxisToRotation({1.2, -0.8, 0.5}));

        const auto est = estimateRigRotationsFromPairs(db, edges, rigs);
        check(est.size() == 1 && est[0].ref == 0 && est[0].numEstimated() == 1 &&
                  est[0].established[0] && est[0].established[1] && !est[0].fixed[1] &&
                  est[0].support[1] == 5 && rotErrDeg(est[0].cam_from_rig[1], R10) < 0.3,
              "dual-fisheye refinable rotation recovered from same-frame pairs");

        // Original rig table stays unmutated; averaging copy locks rotation and shares frame gauge.
        const RigTable locked = fixRigRotationsForAveraging(rigs, est);
        check(!rigs.rigs[0].members[0].ext_fixed && !rigs.rigs[0].members[1].ext_fixed &&
                  locked.rigs[0].members[0].ext_fixed && locked.rigs[0].members[1].ext_fixed,
              "fixRigRotationsForAveraging preserves caller RigTable");

        const auto avg = averageRigViewRotations(db, edges, &locked);
        double max_rel = 0.0;
        for (uint32_t f = 0; f < 5; f++) {
            const Mat3 rel = mul(avg.rotations[2 * f + 1], transpose(avg.rotations[2 * f]));
            max_rel = std::max(max_rel, rotErrDeg(rel, est[0].cam_from_rig[1]));
        }
        check(avg.converged && max_rel < 1e-6 && avg.component[0] == avg.component[1],
              "averageRigViewRotations locks estimated rig rotations identically across frames");
    }

    // 3. Unsynchronized lenses (only 60% agreeing) are rejected by min_inlier_frac.
    {
        RigTable rigs;
        RigSpec spec;
        spec.members.resize(2);
        spec.frames = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}};
        rigs.rigs.push_back(spec);
        rigs.index(10);
        MatchesDatabase db;
        db.images.resize(10);
        std::vector<RelativeViewEdge> edges;
        const Mat3 R10 = angleAxisToRotation({0.0, 0.5, 0.0});
        for (uint32_t f = 0; f < 5; f++) {
            TwoViewMatches p;
            p.image1 = 2 * f;
            p.image2 = 2 * f + 1;
            db.pairs.push_back(p);
            RelativeViewEdge e;
            e.status = RelativeViewStatus::Accepted;
            e.pose.R = f < 3 ? R10 : angleAxisToRotation({0.4, 0.9, -0.3});
            edges.push_back(e);
        }
        const auto est = estimateRigRotationsFromPairs(db, edges, rigs);
        check(est[0].ref == -1 && est[0].numEstimated() == 0,
              "unsynchronized cross-lens edges rejected by min_inlier_frac");
    }

    // 4. Multi-camera chain (0 - 1 - 2) with fixed member 0 != I preserves fixed member and propagates.
    {
        const Mat3 R0 = angleAxisToRotation({0.3, -0.2, 0.1});
        const Mat3 R10 = angleAxisToRotation({0.0, 1.57, 0.0});
        const Mat3 R21 = angleAxisToRotation({0.0, 1.57, 0.0});
        const Mat3 R1 = mul(R10, R0);
        const Mat3 R2 = mul(R21, R1);

        RigTable rigs;
        RigSpec spec;
        spec.members.resize(3);
        spec.members[0].has_ext = true;
        spec.members[0].ext = {R0, {0.1, 0.2, 0.3}};
        spec.members[0].ext_fixed = true;
        spec.frames = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}};
        rigs.rigs.push_back(spec);
        rigs.index(9);

        MatchesDatabase db;
        db.images.resize(9);
        std::vector<RelativeViewEdge> edges;
        auto add = [&](uint32_t a, uint32_t b, const Mat3& R) {
            TwoViewMatches p;
            p.image1 = a;
            p.image2 = b;
            db.pairs.push_back(p);
            RelativeViewEdge e;
            e.status = RelativeViewStatus::Accepted;
            e.pose.R = R;
            edges.push_back(e);
        };
        for (uint32_t f = 0; f < 3; f++) {
            add(3 * f + 0, 3 * f + 1, R10);
            add(3 * f + 1, 3 * f + 2, R21);
        }
        const auto est = estimateRigRotationsFromPairs(db, edges, rigs);
        const RigTable locked = fixRigRotationsForAveraging(rigs, est);
        const double e0 = rotErrDeg(locked.rigs[0].members[0].ext.R, R0);
        const double e1 = rotErrDeg(locked.rigs[0].members[1].ext.R, R1);
        const double e2 = rotErrDeg(locked.rigs[0].members[2].ext.R, R2);
        const bool ok4 = est[0].ref == 0 && est[0].fixed[0] && !est[0].fixed[1] && !est[0].fixed[2] &&
                         est[0].numEstimated() == 2 && e0 < 1e-8 &&
                         (locked.rigs[0].members[0].ext.t - Vec3{0.1, 0.2, 0.3}).norm() < 1e-12 &&
                         e1 < 1e-6 && e2 < 1e-6;
        if (!ok4)
            std::printf("  chain debug: ref=%d est=%zu e0=%.3e e1=%.3e e2=%.3e\n",
                        est[0].ref, est[0].numEstimated(), e0, e1, e2);
        check(ok4, "chain rig preserves fixed member and propagates relative rotations");
    }

    // 5. Same-component solved rotations recover rig extrinsic without same-frame pairs.
    {
        const Mat3 R10 = angleAxisToRotation({-0.05, 3.10, 0.03});
        RigTable rigs;
        RigSpec spec;
        spec.members.resize(2);
        spec.frames = {{0, 1}, {2, 3}, {4, 5}, {6, 7}};
        rigs.rigs.push_back(spec);
        rigs.index(8);
        std::vector<Mat3> rots(8);
        std::vector<uint32_t> comps = {0, 0, 0, 0, 0, 0, 0, 1};  // frame 3 disjoint
        for (uint32_t f = 0; f < 4; f++) {
            const Mat3 Rf = angleAxisToRotation({0.05 * f, -0.06 * f, 0.04 * f});
            rots[2 * f] = Rf;
            rots[2 * f + 1] = mul(R10, Rf);
        }
        rots[7] = angleAxisToRotation({1.0, 0.5, -0.4});  // wrong gauge in disjoint component
        const auto est = estimateRigRotationsFromRotations(rots, comps, rigs);
        check(est[0].ref == 0 && est[0].numEstimated() == 1 && est[0].support[1] == 3 &&
                  rotErrDeg(est[0].cam_from_rig[1], R10) < 1e-6,
              "same-component solved rotations recover rig extrinsic and skip disjoint frames");
    }

    // 6. Disconnected fixed members both seed neighboring refinable members; kRigDofBaseline stays fixed.
    {
        const Mat3 R0 = mat3Identity();
        const Mat3 R2 = angleAxisToRotation({0.0, 3.14, 0.0});
        const Mat3 R12 = angleAxisToRotation({0.0, -0.5, 0.0});
        const Mat3 R1 = mul(R12, R2);
        RigTable rigs;
        RigSpec spec;
        spec.members.resize(3);
        spec.members[0].has_ext = true;
        spec.members[0].ext = {R0, {0, 0, 0}};
        spec.members[0].ext_fixed = true;
        spec.members[2].has_ext = true;
        spec.members[2].ext = {R2, {0, 0, 0.04}};
        spec.members[2].ext_fixed = false;
        spec.members[2].dof = kRigDofBaseline;  // rotation locked, only baseline free
        spec.frames = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}};
        rigs.rigs.push_back(spec);
        rigs.index(9);

        MatchesDatabase db;
        db.images.resize(9);
        std::vector<RelativeViewEdge> edges;
        for (uint32_t f = 0; f < 3; f++) {
            TwoViewMatches p;
            p.image1 = 3 * f + 1;
            p.image2 = 3 * f + 2;
            db.pairs.push_back(p);
            RelativeViewEdge e;
            e.status = RelativeViewStatus::Accepted;
            e.pose.R = transpose(R12);
            edges.push_back(e);
        }
        const auto est = estimateRigRotationsFromPairs(db, edges, rigs);
        const RigTable locked = fixRigRotationsForAveraging(rigs, est);
        check(est[0].ref == 0 && est[0].fixed[0] && est[0].fixed[2] && !est[0].fixed[1] &&
                  est[0].numEstimated() == 1 &&
                  rotErrDeg(locked.rigs[0].members[1].ext.R, R1) < 1e-6 &&
                  locked.rigs[0].members[2].ext_fixed,
              "kRigDofBaseline stays fixed and seeds connected refinable member");
    }

    // 7. Invalid options throw; GlobalReconstruction wiring defaults to disabled.
    {
        bool threw = false;
        RigRotationOptions bad;
        bad.calib.min_inlier_frac = 1.5;
        Mat3 R;
        double s = 0.0;
        try {
            estimateRelativeRotationRobust({}, bad, R, s);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "invalid RigRotationOptions throws");

        GlobalReconstructionOptions gopt;
        GlobalReconstructionStats gstats;
        check(!gopt.estimate_rig_rotations && gstats.rig_rotations_estimated == 0,
              "GlobalReconstruction estimate_rig_rotations defaults to disabled");
    }

    return failures ? 1 : 0;
}

int main(int argc, char** argv) { return sfmTestMain(argc, argv, testRigRotationEstimate); }
