// SIR (sampling–importance–resampling) chain for H_only_* genpop cells.
//
// Per rep:
//   1. Draw `n_pool = sir_oversample * n_scales` raw scales from the
//      reference sampler (`uniform_simplex_constrained`, already in
//      sampler.hpp).
//   2. Compute per-pool-scale fitness via fitness::compute_fitness (one row).
//   3. For each β in beta_grid:
//        log_w = -β * fitness                  (with the sign convention
//                                            already baked into fitness_sign)
//        w     = softmax(log_w)
//        ess   = 1 / Σ w_i^2
//        idx[] = inverse-CDF multinomial draw of n_scales indices
//        gather pool_ints[idx[*]] into resampled_ints
//
// The pool is shared across β within a rep — this is the key
// optimisation that buys ~n_beta× over the Python implementation that
// re-draws per (β, rep).  See GENPOP.md §"SIR path" for the
// methodological justification.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "fitness.hpp"

namespace zprime::sir {

// Compute softmax(log_w) into `w` in a numerically stable way.
// Returns the ESS = 1 / Σ w_i^2.  If all log_w are -inf or NaN, returns
// 0 and leaves `w` zeroed.
inline double softmax_and_ess(
    const double* log_w, std::size_t n, double* w
) {
    double maxv = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        double v = log_w[i];
        if (std::isfinite(v) && v > maxv) maxv = v;
    }
    if (!std::isfinite(maxv)) {
        for (std::size_t i = 0; i < n; ++i) w[i] = 0.0;
        return 0.0;
    }
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double v = log_w[i];
        if (!std::isfinite(v)) { w[i] = 0.0; continue; }
        w[i] = std::exp(v - maxv);
        s += w[i];
    }
    if (s <= 0.0 || !std::isfinite(s)) {
        for (std::size_t i = 0; i < n; ++i) w[i] = 0.0;
        return 0.0;
    }
    const double inv_s = 1.0 / s;
    double ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        w[i] *= inv_s;
        ss += w[i] * w[i];
    }
    if (ss <= 0.0) return 0.0;
    return 1.0 / ss;
}

// Build cumulative distribution from normalised weights (in-place into
// `cdf`).  cdf[n-1] is anchored to 1.0 to absorb fp drift.
inline void weights_to_cdf(const double* w, std::size_t n, double* cdf) {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += w[i];
        cdf[i] = acc;
    }
    if (n > 0) cdf[n - 1] = 1.0;
}

// Multinomial resample `n_draw` indices via inverse-CDF + binary search.
inline void resample_indices(
    const double* cdf, std::size_t n_pool,
    int n_draw, std::mt19937_64& rng, std::int32_t* out_idx
) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    for (int k = 0; k < n_draw; ++k) {
        double u = uni(rng);
        auto it = std::lower_bound(cdf, cdf + n_pool, u);
        std::size_t idx = static_cast<std::size_t>(it - cdf);
        if (idx >= n_pool) idx = n_pool - 1;
        out_idx[k] = static_cast<std::int32_t>(idx);
    }
}

// Gather `idx[k]`th row of `src` (each row is n_ints int32) into `dst`.
inline void gather_rows(
    const std::int32_t* src, int n_ints,
    const std::int32_t* idx, int n_draw,
    std::int32_t* dst
) {
    for (int k = 0; k < n_draw; ++k) {
        const std::int32_t* src_row = src + static_cast<std::size_t>(idx[k]) * n_ints;
        std::int32_t* dst_row = dst + static_cast<std::size_t>(k) * n_ints;
        for (int i = 0; i < n_ints; ++i) dst_row[i] = src_row[i];
    }
}

// Per-rep scratch buffers, sized once outside the rep loop.
struct RepScratch {
    std::vector<std::int32_t> pool_ints;     // n_pool * n_ints
    std::vector<double>       pool_fitness;    // n_pool
    std::vector<double>       log_w;         // n_pool
    std::vector<double>       w;             // n_pool
    std::vector<double>       cdf;           // n_pool
    std::vector<std::int32_t> idx;           // n_scales
    std::vector<std::int32_t> resampled;     // n_scales * n_ints

    void resize(int n_pool, int n_scales, int n_ints) {
        pool_ints.assign(static_cast<std::size_t>(n_pool) * n_ints, 0);
        pool_fitness.assign(n_pool, 0.0);
        log_w.assign(n_pool, 0.0);
        w.assign(n_pool, 0.0);
        cdf.assign(n_pool, 0.0);
        idx.assign(n_scales, 0);
        resampled.assign(static_cast<std::size_t>(n_scales) * n_ints, 0);
    }
};

// Process one rep: draw pool, compute fitness, then for each β resample
// and hand the resampled population to `on_beta(bi, ints_ptr, ess)`.
//
// `sampler_fn(rng, out)` writes n_pool * n_ints int32 cells.
template <typename SamplerFn, typename PerBeta>
void run_one_rep(
    SamplerFn sampler_fn,
    const float* score_row, int imax,
    int n_ints, int n_scales, int sir_oversample,
    const double* beta_grid, int n_beta,
    fitness::IntervalAlg alg, double fitness_sign,
    std::mt19937_64& rng,
    RepScratch& sc,
    PerBeta on_beta
) {
    const int n_pool = sir_oversample * n_scales;
    sc.resize(n_pool, n_scales, n_ints);

    sampler_fn(rng, sc.pool_ints.data());

    fitness::compute_fitness(
        score_row, /*n_params_flat=*/1, imax,
        sc.pool_ints.data(), n_ints, n_pool,
        alg, fitness_sign,
        sc.pool_fitness.data()
    );

    for (int bi = 0; bi < n_beta; ++bi) {
        const double beta = beta_grid[bi];
        for (int i = 0; i < n_pool; ++i) {
            double c = sc.pool_fitness[i];
            sc.log_w[i] = std::isfinite(c)
                ? (-beta * c)
                : -std::numeric_limits<double>::infinity();
        }
        double ess = softmax_and_ess(sc.log_w.data(), n_pool, sc.w.data());
        if (ess <= 0.0) {
            // Degenerate cell — emit empty resample.
            on_beta(bi, /*ints=*/static_cast<const std::int32_t*>(nullptr), 0.0);
            continue;
        }
        weights_to_cdf(sc.w.data(), n_pool, sc.cdf.data());
        resample_indices(
            sc.cdf.data(), n_pool, n_scales, rng, sc.idx.data()
        );
        gather_rows(
            sc.pool_ints.data(), n_ints,
            sc.idx.data(), n_scales,
            sc.resampled.data()
        );
        on_beta(bi, sc.resampled.data(), ess);
    }
}

}  // namespace zprime::sir
