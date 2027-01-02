// Generic LO-RANSAC with MSAC scoring (src/sfm/README.md).
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "sfm/ba/CpuParallel.h"

namespace sfm {

struct RansacOptions {
    double max_error = 4.0;          // inlier threshold in the residual's units (px)
    double confidence = 0.999;
    int min_num_trials = 100;
    int max_num_trials = 10000;
    double min_inlier_ratio = 0.0;   // give up early if clearly below this
    unsigned seed = 0;
    int lo_iters = 10;               // local-optimization refit rounds
    // A model with fewer inliers than this is never returned, and trials stop
    // once one that good would have been found.
    int min_useful_inliers = 0;
    // > 1: trials are scored ahead on so many of the CPU pool's threads, for
    // the answer one thread gives. Not from inside a pool task, nor with a
    // minimal solver or a residual that keeps state.
    int workers = 1;
    void (*check_interrupt)() = nullptr;
};

template <class Model>
struct RansacReport {
    Model model{};
    std::vector<char> inlier_mask;   // per point
    int num_inliers = 0;
    double score = 0;                // MSAC (lower is better)
    bool success = false;
    int trials = 0;
};

template <class Model>
using FitFn = std::function<std::vector<Model>(const std::vector<int>&)>;
template <class Model>
using ResidualFn = std::function<double(const Model&, int)>;

template <class Res, class Model, class = void>
struct HasPrepare : std::false_type {};
template <class Res, class Model>
struct HasPrepare<Res, Model, std::void_t<decltype(std::declval<const Res&>().prepare(
    std::declval<const Model&>()))>> : std::true_type {};

// A fit with a `kBatch` solves that many samples in one call, each to at most
// `kModels` models: fit(samples, models, counts). Trials keep their order.
template <class Fit, class = void>
struct FitBatch {
    static constexpr int kBatch = 1, kModels = 0;
};
template <class Fit>
struct FitBatch<Fit, std::void_t<decltype(Fit::kBatch)>> {
    static constexpr int kBatch = Fit::kBatch, kModels = Fit::kModels;
};

// A residual with a `screen` counts a model's inliers fast, or returns -1 when
// it cannot reach `need`. scoreModel still judges whatever passes.
template <class Res, class Model, class = void>
struct HasScreen : std::false_type {};
template <class Res, class Model>
struct HasScreen<Res, Model, std::void_t<decltype(std::declval<const Res&>().screen(
    std::declval<const Model&>(), 0.0, 0, std::declval<double&>()))>> : std::true_type {};

// A tied inlier count can win on MSAC; only strictly worse counts may bail.
// The mask is valid only when scoring completes.
template <class Model, class Res>
static double scoreModel(const Model& m, int n, double thr2, const Res& res,
                         std::vector<char>& inliers, int& count, int need = 0) {
    inliers.resize(n);
    if constexpr (HasPrepare<Res, Model>::value) {
        res.prepare(m);
    }
    count = 0;
    double score = 0;
    for (int i = 0; i < n; i++) {
        double r2 = res(m, i);
        if (r2 < thr2) {
            inliers[i] = 1;
            count++;
            score += r2;
        } else {
            inliers[i] = 0;
            score += thr2;
            if (count + (n - 1 - i) < need) { count = -1; return score; }
        }
    }
    return score;
}

// The non-minimal solver, handed the incumbent model when it takes one: a
// local optimization that refines rather than refits needs somewhere to start,
// and the inlier set alone does not say where.
template <class Refit, class Model>
static auto refitModels(const Refit& refit, const std::vector<int>& idx, const Model& m) {
    if constexpr (std::is_invocable_v<Refit, const std::vector<int>&, const Model&>)
        return refit(idx, m);
    else
        return refit(idx);
}

template <class Model, class Fit, class Refit, class Res>
RansacReport<Model> loransac(int n, int min_samples, const Fit& fit, const Refit& refit,
                             const Res& res, const RansacOptions& opt) {
    if (opt.check_interrupt) opt.check_interrupt();
    RansacReport<Model> best;
    best.score = 1e300;
    const int useful = opt.min_useful_inliers;
    if (n < min_samples || n < useful) return best;

    const double thr2 = opt.max_error * opt.max_error;
    std::mt19937 rng(opt.seed);
    std::uniform_int_distribution<int> uni(0, n - 1);

    std::vector<char> inl;
    auto consider = [&](const Model& m) {
        int cnt = 0;
        const int need = std::max(best.num_inliers, useful);
        if constexpr (HasScreen<Res, Model>::value) {
            double sum = 0;
            cnt = res.screen(m, thr2, need, sum);
            // Its sum rounds differently, so it settles only a clearly worse tie.
            if (cnt < 0 || (cnt == best.num_inliers && sum > best.score * (1 + 1e-9))) return;
        }
        double sc = scoreModel(m, n, thr2, res, inl, cnt, need);
        if (cnt < need) return;  // bailed: cannot reach the incumbent's inlier count
        if (cnt > best.num_inliers || (cnt == best.num_inliers && sc < best.score)) {
            best.model = m;
            best.inlier_mask.swap(inl);
            best.num_inliers = cnt;
            best.score = sc;
            best.success = cnt >= min_samples;
        }
    };

    auto drawSample = [&](std::vector<int>& sample) {
        sample.clear();
        while ((int)sample.size() < min_samples) {
            int idx = uni(rng);
            if (std::find(sample.begin(), sample.end(), idx) == sample.end()) sample.push_back(idx);
        }
    };

    // Trials [ahead_from, + ahead.size()), scored but not yet judged.
    struct Scored {
        Model model;
        int count;
        double score;
    };
    std::vector<std::vector<Scored>> ahead;
    std::vector<std::vector<int>> samples;
    int ahead_from = 0;
    constexpr int kSolved = FitBatch<Fit>::kBatch, kModels = FitBatch<Fit>::kModels;
    const bool pooled = opt.workers > 1 && kSolved == 1 && !HasPrepare<Res, Model>::value;
    [[maybe_unused]] auto scoreAhead = [&](int from, int max_trials) {
        constexpr int kBatch = 64, kRun = 5;
        const int wanted = from < opt.min_num_trials ? opt.min_num_trials - from : kBatch;
        const int batch = std::min(wanted, max_trials - from);
        samples.resize(batch);
        for (std::vector<int>& s : samples) drawSample(s);
        ahead.assign(batch, {});
        ahead_from = from;
        if constexpr (FitBatch<Fit>::kBatch == 1)
            bacpu::Pool::get().run((batch + kRun - 1) / kRun, opt.workers, [&](int task, int) {
                std::vector<char> mask;
                // What an earlier trial of this run reached, the incumbent will have by then.
                int need = best.num_inliers;
                for (int k = task * kRun; k < std::min(batch, (task + 1) * kRun); k++)
                    for (const Model& m : fit(samples[k])) {
                        int count = 0;
                        const double score = scoreModel(m, n, thr2, res, mask, count, need);
                        if (count < 0) continue;
                        need = std::max(need, count);
                        ahead[k].push_back({m, count, score});
                    }
            });
    };

    std::vector<int> lo_idx;
    auto localOptimize = [&](int rounds) {
        for (int it = 0; it < rounds; it++) {
            if (opt.check_interrupt) opt.check_interrupt();
            lo_idx.clear();
            for (int i = 0; i < n; i++)
                if (best.inlier_mask[i]) lo_idx.push_back(i);
            if ((int)lo_idx.size() < min_samples) break;
            const int before = best.num_inliers;
            for (const Model& m : refitModels(refit, lo_idx, best.model)) consider(m);
            if (best.num_inliers <= before) break;  // converged
        }
    };

    // Trials until a model with `inliers` is missed with probability 1 - confidence.
    auto trialsFor = [&](int inliers) {
        const double denom = std::log(1.0 - std::pow((double)inliers / n, min_samples));
        if (!(denom < 0)) return opt.max_num_trials;
        const double need = std::log(1.0 - opt.confidence) / denom;
        if (!(need < opt.max_num_trials)) return opt.max_num_trials;
        return std::max(opt.min_num_trials, (int)std::ceil(need));
    };

    int max_trials = opt.max_num_trials;
    if (useful > 0) max_trials = std::min(max_trials, trialsFor(useful));
    int trial = 0;
    std::vector<int> sample;
    sample.reserve(min_samples);
    std::vector<int> solved_samples(kSolved > 1 ? (size_t)kSolved * min_samples : 0);
    std::vector<Model> solved((size_t)kSolved * kModels);
    [[maybe_unused]] int solved_counts[kSolved] = {};
    for (; trial < max_trials; trial++) {
        if (opt.check_interrupt && trial % 32 == 0) opt.check_interrupt();
        const int before = best.num_inliers;
        if constexpr (kSolved > 1) {
            const int slot = trial % kSolved;
            if (slot == 0) {
                for (int b = 0; b < kSolved; b++) {
                    drawSample(sample);
                    std::copy(sample.begin(), sample.end(), solved_samples.begin() + b * min_samples);
                }
                fit(solved_samples.data(), solved.data(), solved_counts);
            }
            for (int k = 0; k < solved_counts[slot]; k++) consider(solved[slot * kModels + k]);
        } else if (pooled) {
            if (trial == ahead_from + (int)ahead.size()) scoreAhead(trial, max_trials);
            for (const Scored& s : ahead[trial - ahead_from])
                if (s.count > best.num_inliers || (s.count == best.num_inliers && s.score < best.score))
                    consider(s.model);
        } else {
            drawSample(sample);
            for (const Model& m : fit(sample)) consider(m);
        }
        // Improving the incumbent here lowers the confidence-bound trial count.
        if (opt.lo_iters > 0 && best.num_inliers > before && best.success) localOptimize(1);

        if (best.num_inliers > before) max_trials = std::min(max_trials, trialsFor(best.num_inliers));
    }

    if (best.success) localOptimize(opt.lo_iters);
    best.trials = trial;
    if (opt.min_inlier_ratio > 0 && (double)best.num_inliers / n < opt.min_inlier_ratio)
        best.success = false;
    return best;
}

}  // namespace sfm
