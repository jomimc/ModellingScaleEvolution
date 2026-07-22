// Z' batch driver: parallel over reps, accumulate log-mean-exp per
// (β, param) into a running pair (max, sum).

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include "fitness.hpp"
#include "is_factor.hpp"
#include "m_factor.hpp"
#include "manifest.hpp"
#include "sampler.hpp"

namespace zprime::normalize {

// Deterministic 64-bit seed derived from (nrep, n_scales, batch, rep).
// Not bit-compatible with numpy's SeedSequence; good enough for MC noise.
inline uint64_t derive_seed(int nrep, int n_scales, int b, int r) {
    // SplitMix64 over the four ints concatenated.
    auto mix = [](uint64_t z) {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    uint64_t h = mix(static_cast<uint64_t>(nrep));
    h = mix(h ^ static_cast<uint64_t>(n_scales));
    h = mix(h ^ static_cast<uint64_t>(b));
    h = mix(h ^ static_cast<uint64_t>(r));
    return h;
}

// Online update of running log-mean-exp accumulator.
//   running_max, running_sum: per-cell state (sum is unnormalised).
//   x: new sample to fold in.
// At any time the LME of folded-in samples is:
//   log(running_sum / n) + running_max.
inline void update_lme(double& running_max, double& running_sum, double x) {
    if (std::isnan(x)) return;
    if (x > running_max) {
        // Rescale running_sum to new max.
        if (running_max == -std::numeric_limits<double>::infinity()) {
            running_sum = 0.0;
        } else {
            running_sum *= std::exp(running_max - x);
        }
        running_max = x;
        running_sum += 1.0;
    } else {
        running_sum += std::exp(x - running_max);
    }
}

inline void combine_lme(double& dst_max, double& dst_sum,
                        double src_max, double src_sum) {
    if (src_sum == 0.0) return;
    if (src_max > dst_max) {
        dst_sum *= (dst_max == -std::numeric_limits<double>::infinity())
                   ? 0.0 : std::exp(dst_max - src_max);
        dst_max = src_max;
    }
    dst_sum += src_sum * std::exp(src_max - dst_max);
}

// Run one batch.  Writes (n_beta, n_params_flat) array of log Z' into `out_logZ`.
//
// `sampler_fn(rng, scales_out)` writes one rep's worth of scales
// (n_scales * n_ints int32) into the caller-provided buffer.
template <typename SamplerFn>
void compute_one_batch(
    int batch_idx,
    const Manifest& m,
    const std::vector<float>& fitness_table,       // (n_params_flat * imax)
    const std::vector<double>& beta_grid,       // (n_beta)
    SamplerFn sampler_fn,
    std::vector<double>& out_logZ               // resized inside
) {
    const int n_beta = m.n_beta;
    const int n_p = m.n_params_flat;
    const int n_scales = m.n_scales;
    const int n_ints = m.n_ints;
    const int nrep = m.nrep;
    const fitness::IntervalAlg alg = fitness::parse_interval_alg(m.interval_alg);
    const bool has_is = (m.integrand_kind == "beta_fitness_plus_is");
    const bool has_m  = (m.integrand_kind == "beta_fitness_plus_m");
    // Collapse the two extra-factor modes into one flag so the SIMD inner
    // loop doesn't need to be duplicated a third time.
    const bool has_extra = has_is || has_m;

    // Precompute the log-PMF table for MH_simplex outside the rep loop —
    // params are fixed for the whole batch.
    std::unique_ptr<m_factor::Table> m_tbl_ptr;
    if (has_m) {
        m_tbl_ptr = std::make_unique<m_factor::Table>(
            m.canonical_sigma, m.canonical_L, m.canonical_I0,
            m.canonical_x_min, m.canonical_x_max
        );
    }

    out_logZ.assign(static_cast<size_t>(n_beta) * n_p, 0.0);
    std::vector<double> running_max(
        static_cast<size_t>(n_beta) * n_p,
        -std::numeric_limits<double>::infinity());
    std::vector<double> running_sum(
        static_cast<size_t>(n_beta) * n_p, 0.0);

#pragma omp parallel
    {
        std::vector<double> tmax(
            static_cast<size_t>(n_beta) * n_p,
            -std::numeric_limits<double>::infinity());
        std::vector<double> tsum(
            static_cast<size_t>(n_beta) * n_p, 0.0);
        std::vector<int32_t> scales_buf(
            static_cast<size_t>(n_scales) * n_ints);
        std::vector<double> fitness_buf(
            static_cast<size_t>(n_p) * n_scales);
        // Per-scale extra log-factor (IS or M); only allocated when needed.
        std::vector<double> extra_log_buf(has_extra ? n_scales : 0);
        std::mt19937_64 rng;

#pragma omp for schedule(static)
        for (int r = 0; r < nrep; ++r) {
            uint64_t seed = derive_seed(nrep, n_scales, batch_idx, r);
            rng.seed(seed);
            sampler_fn(rng, scales_buf.data());
            fitness::compute_fitness(
                fitness_table.data(), n_p, m.imax,
                scales_buf.data(), n_ints, n_scales,
                alg, m.fitness_sign,
                fitness_buf.data()
            );
            // Compute the per-scale additive factor once per rep:
            //   H_IS:        Σ_i log L_IS(S_i; σ, L)
            //   MH_simplex:  Σ_i log P_M(S_i; σ, L, I0)
            // Independent of β and fitness params, so compute once here.
            if (has_is) {
                is_factor::per_scale_log_is(
                    scales_buf.data(), n_scales, n_ints,
                    m.is_sigma, m.is_L,
                    extra_log_buf.data()
                );
            } else if (has_m) {
                m_factor::per_scale_log_m(
                    scales_buf.data(), n_scales, n_ints,
                    *m_tbl_ptr,
                    extra_log_buf.data()
                );
            }
            // For each (p, beta) compute lme over scales and fold in.
            // Costs are always finite by construction; see fitness.hpp.
            for (int p = 0; p < n_p; ++p) {
                const double* __restrict__ row =
                    fitness_buf.data() + static_cast<size_t>(p) * n_scales;
                for (int bi = 0; bi < n_beta; ++bi) {
                    const double beta = beta_grid[bi];
                    double maxv = -std::numeric_limits<double>::infinity();
                    if (has_extra) {
                        const double* __restrict__ ex = extra_log_buf.data();
                        #pragma omp simd reduction(max:maxv)
                        for (int s = 0; s < n_scales; ++s) {
                            double v = -beta * row[s] + ex[s];
                            maxv = (v > maxv) ? v : maxv;
                        }
                        double sum_exp = 0.0;
                        #pragma omp simd reduction(+:sum_exp)
                        for (int s = 0; s < n_scales; ++s) {
                            sum_exp += std::exp(-beta * row[s] + ex[s] - maxv);
                        }
                        double log_z_rep = std::log(sum_exp / n_scales) + maxv;
                        size_t idx = static_cast<size_t>(bi) * n_p + p;
                        update_lme(tmax[idx], tsum[idx], log_z_rep);
                    } else {
                        #pragma omp simd reduction(max:maxv)
                        for (int s = 0; s < n_scales; ++s) {
                            double v = -beta * row[s];
                            maxv = (v > maxv) ? v : maxv;
                        }
                        double sum_exp = 0.0;
                        #pragma omp simd reduction(+:sum_exp)
                        for (int s = 0; s < n_scales; ++s) {
                            sum_exp += std::exp(-beta * row[s] - maxv);
                        }
                        double log_z_rep = std::log(sum_exp / n_scales) + maxv;
                        size_t idx = static_cast<size_t>(bi) * n_p + p;
                        update_lme(tmax[idx], tsum[idx], log_z_rep);
                    }
                }
            }
        }

#pragma omp critical
        {
            for (size_t i = 0; i < running_max.size(); ++i) {
                combine_lme(running_max[i], running_sum[i], tmax[i], tsum[i]);
            }
        }
    }  // omp parallel

    // Finalize: log Z' = log(running_sum / nrep) + running_max
    for (size_t i = 0; i < out_logZ.size(); ++i) {
        if (running_sum[i] == 0.0) {
            out_logZ[i] = std::numeric_limits<double>::quiet_NaN();
        } else {
            out_logZ[i] = std::log(running_sum[i] / nrep) + running_max[i];
        }
    }
}

}  // namespace zprime::normalize
