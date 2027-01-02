// Robust SO(3) initial rotation estimates for refinable rig members in Global SfM.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sfm/core/Rig.h"
#include "sfm/map/RelativeViewGraph.h"

namespace sfm {

struct RigRotationOptions {
    RigCalibOptions calib;
    // Consensus threshold in degrees; 0 defaults to 3 * calib.max_spread_deg.
    double inlier_angle_deg = 0.0;
    size_t max_hypotheses = 64;
};

struct RigRotationEstimate {
    int ref = -1;
    std::vector<Mat3> cam_from_rig;    // member rotation relative to ref
    std::vector<uint8_t> established;  // fixed or estimated
    std::vector<uint8_t> fixed;        // fixed by RigMemberDef
    std::vector<uint32_t> support;
    std::vector<double> spread_deg;

    size_t numEstimated() const {
        if (ref < 0) return 0;
        size_t count = 0;
        for (size_t m = 0; m < established.size(); m++)
            if (m != (size_t)ref && established[m] && !fixed[m]) count++;
        return count;
    }
};

namespace rig_rotation_detail {

inline bool finiteMat3(const Mat3& R) {
    for (double v : R)
        if (!std::isfinite(v)) return false;
    return true;
}

inline bool hasFixedRotation(const RigMemberDef& member) {
    return member.has_ext &&
           (member.ext_fixed || (member.dof & kRigDofRotation) != kRigDofRotation);
}

inline double inlierThresholdDeg(const RigRotationOptions& opt) {
    if (opt.calib.min_frames < 1 || !(opt.calib.min_inlier_frac >= 0.0 &&
                                      opt.calib.min_inlier_frac <= 1.0) ||
        !(opt.calib.max_spread_deg > 0.0) || !(opt.inlier_angle_deg >= 0.0) ||
        opt.max_hypotheses < 1 || !std::isfinite(opt.calib.min_inlier_frac) ||
        !std::isfinite(opt.calib.max_spread_deg) || !std::isfinite(opt.inlier_angle_deg))
        throw std::invalid_argument("rig rotation estimate: invalid options");
    return opt.inlier_angle_deg > 0.0 ? opt.inlier_angle_deg : 3.0 * opt.calib.max_spread_deg;
}

struct MemberEdge {
    uint32_t m1 = 0, m2 = 0;
    Mat3 R_m2_from_m1 = mat3Identity();
    uint32_t inliers = 0;
    double spread_deg = 0.0;
};

}  // namespace rig_rotation_detail

// Hypothesis-voting SO(3) consensus with chordal refinement; tolerates >50% outliers.
inline int estimateRelativeRotationRobust(const std::vector<Mat3>& rotations,
                                          const RigRotationOptions& opt, Mat3& out_R,
                                          double& out_spread_deg) {
    const double thr = rig_rotation_detail::inlierThresholdDeg(opt);
    std::vector<Mat3> rs;
    rs.reserve(rotations.size());
    for (const Mat3& R : rotations)
        if (rig_rotation_detail::finiteMat3(R)) rs.push_back(R);
    const size_t n = rs.size();
    if (!n) return 0;

    const size_t num_cand = std::min(n, opt.max_hypotheses);
    int best_inliers = -1;
    double best_cost = std::numeric_limits<double>::infinity();
    size_t best_idx = 0;
    for (size_t k = 0; k < num_cand; k++) {
        const size_t idx = (size_t)((uint64_t)k * n / num_cand);
        const Mat3 Rt = transpose(rs[idx]);
        int inliers = 0;
        double cost = 0.0;
        for (size_t i = 0; i < n; i++) {
            const double d = rotationAngleDeg(mul(rs[i], Rt));
            if (d <= thr) {
                inliers++;
                cost += d;
            } else {
                cost += thr;
            }
        }
        if (inliers > best_inliers || (inliers == best_inliers && cost < best_cost)) {
            best_inliers = inliers;
            best_cost = cost;
            best_idx = idx;
        }
    }

    Mat3 R0 = rs[best_idx];
    std::vector<double> dev(n, 0.0);
    std::vector<char> in(n, 0);
    int count = 0;
    for (int iter = 0; iter < 2; iter++) {
        const Mat3 Rt = transpose(R0);
        count = 0;
        for (size_t i = 0; i < n; i++) {
            dev[i] = rotationAngleDeg(mul(rs[i], Rt));
            in[i] = dev[i] <= thr ? 1 : 0;
            count += in[i];
        }
        if (!count) return 0;
        R0 = rig_detail::meanRotation(rs, &in);
    }

    const Mat3 Rt = transpose(R0);
    std::vector<double> inlier_devs;
    inlier_devs.reserve((size_t)count);
    count = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = rotationAngleDeg(mul(rs[i], Rt));
        if (d <= thr) {
            inlier_devs.push_back(d);
            count++;
        }
    }
    if (!count) return 0;
    out_R = R0;
    out_spread_deg = rig_detail::medianOf(std::move(inlier_devs));
    return count;
}

namespace rig_rotation_detail {

using PairSamples = std::map<std::pair<uint32_t, uint32_t>, std::vector<Mat3>>;

inline std::vector<RigRotationEstimate> solveRigEstimates(
    const RigTable& rigs, const std::vector<PairSamples>& samples, const RigRotationOptions& opt) {
    (void)inlierThresholdDeg(opt);
    std::vector<RigRotationEstimate> out(rigs.rigs.size());
    for (size_t r = 0; r < rigs.rigs.size(); r++) {
        const RigSpec& spec = rigs.rigs[r];
        const size_t nm = spec.members.size();
        RigRotationEstimate& est = out[r];
        est.cam_from_rig.assign(nm, mat3Identity());
        est.established.assign(nm, 0);
        est.fixed.assign(nm, 0);
        est.support.assign(nm, 0);
        est.spread_deg.assign(nm, 0.0);

        for (size_t m = 0; m < nm; m++) {
            if (!hasFixedRotation(spec.members[m])) continue;
            if (!finiteMat3(spec.members[m].ext.R))
                throw std::invalid_argument("rig rotation estimate: invalid fixed rig rotation");
            if (est.ref < 0) est.ref = (int)m;
            est.fixed[m] = 1;
        }
        if (est.ref >= 0) {
            const Mat3 base_Rt = transpose(spec.members[(size_t)est.ref].ext.R);
            for (size_t m = 0; m < nm; m++) {
                if (!est.fixed[m]) continue;
                est.cam_from_rig[m] = mul(spec.members[m].ext.R, base_Rt);
                est.established[m] = 1;
            }
        }

        std::vector<MemberEdge> accepted;
        std::vector<uint64_t> member_support(nm, 0);
        for (const auto& entry : samples[r]) {
            const uint32_t m1 = entry.first.first;
            const uint32_t m2 = entry.first.second;
            if (est.fixed[m1] && est.fixed[m2]) continue;
            const std::vector<Mat3>& list = entry.second;
            if ((int)list.size() < opt.calib.min_frames) continue;
            Mat3 R_m2_from_m1;
            double spread = 0.0;
            const int inl = estimateRelativeRotationRobust(list, opt, R_m2_from_m1, spread);
            if (inl < opt.calib.min_frames ||
                (double)inl < opt.calib.min_inlier_frac * (double)list.size() ||
                spread > opt.calib.max_spread_deg)
                continue;
            accepted.push_back({m1, m2, R_m2_from_m1, (uint32_t)inl, spread});
            member_support[m1] += (uint64_t)inl;
            member_support[m2] += (uint64_t)inl;
        }
        if (accepted.empty()) continue;

        if (est.ref < 0) {
            uint64_t best_sup = 0;
            for (size_t m = 0; m < nm; m++) {
                if (member_support[m] > best_sup) {
                    best_sup = member_support[m];
                    est.ref = (int)m;
                }
            }
            est.cam_from_rig[(size_t)est.ref] = mat3Identity();
            est.established[(size_t)est.ref] = 1;
        }

        // Propagate along a max-support spanning forest from all seeded/fixed members.
        for (;;) {
            int best_edge = -1;
            uint32_t best_dst = UINT32_MAX;
            bool forward = true;
            uint32_t best_inl = 0;
            double best_spread = std::numeric_limits<double>::infinity();
            for (size_t ei = 0; ei < accepted.size(); ei++) {
                const MemberEdge& e = accepted[ei];
                const bool e1 = est.established[e.m1] != 0;
                const bool e2 = est.established[e.m2] != 0;
                if (e1 == e2) continue;
                const uint32_t dst = e1 ? e.m2 : e.m1;
                if (e.inliers > best_inl ||
                    (e.inliers == best_inl && e.spread_deg < best_spread) ||
                    (e.inliers == best_inl && e.spread_deg == best_spread && dst < best_dst)) {
                    best_edge = (int)ei;
                    best_dst = dst;
                    forward = e1;
                    best_inl = e.inliers;
                    best_spread = e.spread_deg;
                }
            }
            if (best_edge < 0) break;
            const MemberEdge& e = accepted[(size_t)best_edge];
            if (forward)
                est.cam_from_rig[e.m2] = mul(e.R_m2_from_m1, est.cam_from_rig[e.m1]);
            else
                est.cam_from_rig[e.m1] = mul(transpose(e.R_m2_from_m1), est.cam_from_rig[e.m2]);
            est.established[best_dst] = 1;
            est.support[best_dst] = e.inliers;
            est.spread_deg[best_dst] = e.spread_deg;
        }
    }
    return out;
}

}  // namespace rig_rotation_detail

// Estimate refinable rig member rotations from accepted same-frame cross-lens pairs.
inline std::vector<RigRotationEstimate> estimateRigRotationsFromPairs(
    const MatchesDatabase& db, const std::vector<RelativeViewEdge>& views, const RigTable& rigs,
    const RigRotationOptions& opt = {}) {
    if (views.size() != db.pairs.size())
        throw std::invalid_argument("rig rotation estimate: mismatched pair/view sizes");
    (void)rig_rotation_detail::inlierThresholdDeg(opt);
    const size_t n = db.images.size();
    std::vector<rig_rotation_detail::PairSamples> samples(rigs.rigs.size());
    for (size_t i = 0; i < views.size(); i++) {
        if (views[i].status != RelativeViewStatus::Accepted) continue;
        const auto& p = db.pairs[i];
        if (p.image1 >= n || p.image2 >= n || p.image1 == p.image2) continue;
        const RigSlot sa = rigs.slot(p.image1);
        const RigSlot sb = rigs.slot(p.image2);
        if (!sa.valid() || !sb.valid() || sa.rig != sb.rig || sa.frame != sb.frame ||
            sa.member == sb.member)
            continue;
        if (sa.rig >= rigs.rigs.size() ||
            sa.member >= rigs.rigs[sa.rig].members.size() ||
            sb.member >= rigs.rigs[sb.rig].members.size() ||
            sa.frame >= rigs.rigs[sa.rig].frames.size())
            throw std::invalid_argument("rig rotation estimate: invalid rig slot");
        if (!rig_rotation_detail::finiteMat3(views[i].pose.R)) continue;
        if (sa.member < sb.member)
            samples[sa.rig][{sa.member, sb.member}].push_back(views[i].pose.R);
        else
            samples[sa.rig][{sb.member, sa.member}].push_back(transpose(views[i].pose.R));
    }
    return rig_rotation_detail::solveRigEstimates(rigs, samples, opt);
}

// Estimate refinable rig member rotations from solved rotations sharing a component.
inline std::vector<RigRotationEstimate> estimateRigRotationsFromRotations(
    const std::vector<Mat3>& rotations, const std::vector<uint32_t>& components,
    const RigTable& rigs, const RigRotationOptions& opt = {}) {
    if (rotations.size() != components.size())
        throw std::invalid_argument("rig rotation estimate: mismatched rotation/component sizes");
    (void)rig_rotation_detail::inlierThresholdDeg(opt);
    const size_t n = rotations.size();
    std::vector<rig_rotation_detail::PairSamples> samples(rigs.rigs.size());
    for (size_t r = 0; r < rigs.rigs.size(); r++) {
        const RigSpec& spec = rigs.rigs[r];
        const size_t nm = spec.members.size();
        for (const auto& fr : spec.frames) {
            if (fr.size() != nm)
                throw std::invalid_argument("rig rotation estimate: invalid rig frame size");
            for (size_t m1 = 0; m1 < nm; m1++) {
                const uint32_t a = fr[m1];
                if (a == kNoImage || a >= n || components[a] == UINT32_MAX ||
                    !rig_rotation_detail::finiteMat3(rotations[a]))
                    continue;
                for (size_t m2 = m1 + 1; m2 < nm; m2++) {
                    const uint32_t b = fr[m2];
                    if (b == kNoImage || b >= n || components[b] != components[a] ||
                        !rig_rotation_detail::finiteMat3(rotations[b]))
                        continue;
                    samples[r][{(uint32_t)m1, (uint32_t)m2}].push_back(
                        mul(rotations[b], transpose(rotations[a])));
                }
            }
        }
    }
    return rig_rotation_detail::solveRigEstimates(rigs, samples, opt);
}

// Copy rigs with estimated rotations locked for rotation averaging without mutating caller state.
inline RigTable fixRigRotationsForAveraging(const RigTable& rigs,
                                            const std::vector<RigRotationEstimate>& estimates) {
    RigTable out = rigs;
    for (size_t r = 0; r < out.rigs.size() && r < estimates.size(); r++) {
        RigSpec& spec = out.rigs[r];
        const RigRotationEstimate& est = estimates[r];
        if (est.ref < 0 || (size_t)est.ref >= spec.members.size() ||
            est.cam_from_rig.size() != spec.members.size() ||
            est.established.size() != spec.members.size())
            continue;
        const bool ref_fixed = rig_rotation_detail::hasFixedRotation(spec.members[(size_t)est.ref]);
        const Mat3 base_R = ref_fixed ? spec.members[(size_t)est.ref].ext.R : mat3Identity();
        for (size_t m = 0; m < spec.members.size(); m++) {
            RigMemberDef& member = spec.members[m];
            if (!est.established[m] || (member.has_ext && member.ext_fixed)) continue;
            const Mat3 R = rig_rotation_detail::hasFixedRotation(member)
                               ? member.ext.R
                               : mul(est.cam_from_rig[m], base_R);
            member.has_ext = true;
            member.ext_fixed = true;
            member.ext = {R, {0.0, 0.0, 0.0}};
        }
    }
    return out;
}

}  // namespace sfm
