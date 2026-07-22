// IS-reweighted step-size histogram estimator.
//
// For each (fitness, hyp, N) cell this produces a per-β weighted histogram
// of step values on the [step_bin_min, step_bin_max] integer-cent grid.
// The IS proposal is uniform_simplex_constrained (same as zprime); the
// importance weights are the per-scale exponentiated log-integrands.
//
// Integrand kinds supported:
//   beta_fitness          — H_only: weight = exp(-β·C(s))
//   beta_fitness_plus_is  — H_IS:   weight = exp(-β·C(s) + Σ log L_IS(s_i))
//   beta_fitness_plus_m   — MH_simplex: weight = exp(-β·C(s) + Σ log P_M(s_i))
//   log_m                  — M_only: weight = exp(Σ log P_M(s_i)); no β, no fitness
//   log_is                 — IS_only: weight = exp(Σ log L_IS(s_i)); no β, no fitness
//
// Output per batch:
//   H_only / H_IS / MH_simplex: float32 array shape (n_beta, 899)
//   M_only (log_m):             float32 array shape (899,) [n_beta=1, written 1-D]
//
// n_params_flat is always 1 for step_density (params collapsed at export time).

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include "fitness.hpp"
#include "is_factor.hpp"
#include "m_factor.hpp"
#include "manifest.hpp"
#include "normalize.hpp"   // derive_seed
#include "sampler.hpp"

namespace zprime::step_density {

using zprime::normalize::derive_seed;

// Run one batch.  Writes (n_beta * n_bins) doubles (cast to float32 by the
// caller) into out_hist, which is zeroed on entry.
// For log_m: n_beta=1 dummy; out_hist size = n_bins.
template <typename SamplerFn>
void compute_one_batch_step_density(
    int batch_idx,
    const Manifest& m,
    const std::vector<float>& fitness_table,   // (n_params_flat * imax) — empty for log_m
    const std::vector<double>& beta_grid,   // (n_beta) — size 1 dummy for log_m
    SamplerFn sampler_fn,
    std::vector<double>& out_hist           // zeroed inside; size = n_beta * n_bins
) {
    const int n_ints  = m.n_ints;
    const int n_scales = m.n_scales;
    const int nrep    = m.nrep;
    const int n_beta  = m.n_beta;
    const int step_min = m.step_bin_min;
    const int step_max = m.step_bin_max;
    const int n_bins   = step_max - step_min + 1;

    const bool is_log_m  = (m.integrand_kind == "log_m");
    const bool is_log_is = (m.integrand_kind == "log_is");
    const bool has_is    = (m.integrand_kind == "beta_fitness_plus_is");
    const bool has_m     = (m.integrand_kind == "beta_fitness_plus_m");
    const bool has_fitness  = !(is_log_m || is_log_is);

    out_hist.assign(static_cast<size_t>(n_beta) * n_bins, 0.0);

    // Precompute the log-PMF table once per batch (params are fixed).
    std::unique_ptr<m_factor::Table> m_tbl_ptr;
    if (has_m || is_log_m) {
        m_tbl_ptr = std::make_unique<m_factor::Table>(
            m.canonical_sigma, m.canonical_L, m.canonical_I0,
            m.canonical_x_min, m.canonical_x_max
        );
    }

#pragma omp parallel
    {
        // Thread-local histogram accumulator.
        std::vector<double> local_hist(static_cast<size_t>(n_beta) * n_bins, 0.0);
        std::vector<int32_t> scales_buf(static_cast<size_t>(n_scales) * n_ints);
        // Cost buffer: n_params_flat=1, so shape is (n_scales,).
        std::vector<double> fitness_buf(has_fitness ? n_scales : 0, 0.0);
        std::vector<double> extra_log(n_scales, 0.0);
        std::mt19937_64 rng;
        {
            std::random_device rd;
            uint64_t s0 = (static_cast<uint64_t>(rd()) << 32) | rd();
            uint64_t s1 = (static_cast<uint64_t>(rd()) << 32) | rd();
            std::seed_seq seq{static_cast<uint32_t>(s0),
                              static_cast<uint32_t>(s0 >> 32),
                              static_cast<uint32_t>(s1),
                              static_cast<uint32_t>(s1 >> 32)};
            rng.seed(seq);
        }

#pragma omp for schedule(static)
        for (int r = 0; r < nrep; ++r) {
            sampler_fn(rng, scales_buf.data());

            // Per-scale fitness (single params row since n_params_flat=1).
            if (has_fitness) {
                fitness::compute_fitness(
                    fitness_table.data(), 1, m.imax,
                    scales_buf.data(), n_ints, n_scales,
                    fitness::parse_interval_alg(m.interval_alg), m.fitness_sign,
                    fitness_buf.data()
                );
            }

            // Per-scale extra log-factor (IS or M).
            if (has_is || is_log_is) {
                is_factor::per_scale_log_is(
                    scales_buf.data(), n_scales, n_ints,
                    m.is_sigma, m.is_L, extra_log.data()
                );
            } else if (has_m || is_log_m) {
                m_factor::per_scale_log_m(
                    scales_buf.data(), n_scales, n_ints,
                    *m_tbl_ptr, extra_log.data()
                );
            } else {
                std::fill(extra_log.begin(), extra_log.end(), 0.0);
            }

            // For each β: compute IS weights then scatter into the histogram.
            for (int bi = 0; bi < n_beta; ++bi) {
                const double beta = has_fitness ? beta_grid[bi] : 0.0;

                // Max log-weight (shift for numerical stability).
                double maxv = -std::numeric_limits<double>::infinity();
                for (int s = 0; s < n_scales; ++s) {
                    double lw = (has_fitness ? -beta * fitness_buf[s] : 0.0) + extra_log[s];
                    if (lw > maxv) maxv = lw;
                }
                if (maxv == -std::numeric_limits<double>::infinity()) continue;

                double* hist_row = local_hist.data() + static_cast<size_t>(bi) * n_bins;
                for (int s = 0; s < n_scales; ++s) {
                    double lw = (has_fitness ? -beta * fitness_buf[s] : 0.0) + extra_log[s];
                    double w  = std::exp(lw - maxv);
                    const int32_t* scale_row = scales_buf.data() + static_cast<size_t>(s) * n_ints;
                    for (int k = 0; k < n_ints; ++k) {
                        int step = static_cast<int>(scale_row[k]);
                        if (step >= step_min && step <= step_max) {
                            hist_row[step - step_min] += w;
                        }
                    }
                }
            }
        }

#pragma omp critical
        {
            for (size_t i = 0; i < out_hist.size(); ++i) {
                out_hist[i] += local_hist[i];
            }
        }
    }
}

}  // namespace zprime::step_density
