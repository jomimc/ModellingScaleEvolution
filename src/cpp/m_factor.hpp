// Per-scale canonical-M log-likelihood factor for the MH_simplex integrand.
//
// MH_simplex adds ``Σ_i log P_M(S_i; σ, L, I0)`` to the per-scale energy
// (on top of ``-β·C(S)``).  P_M is the sum-normalised canonical Melody PMF
// (IS·MC product) evaluated on the integer-cent grid [x_min, x_max).
//
// This is the cpp-side analogue of ``z_estimator._sum_log_canonical_m``
// in the Python pipeline.
//
//   log P_M(X) = log[ L_IS(X; σ, L) · L_MC(X; I0) ] - log Z_M
//
// where Z_M = Σ_{x ∈ [x_min, x_max)} L_IS(x; σ, L) · L_MC(x; I0).
//
// Steps outside [x_min, x_max) contribute -inf (matching numpy's
// log(0) = -inf via np.interp with left=0, right=0).
//
// The log-PMF lookup table is computed once per call to ``per_scale_log_m``
// (cheap — ~900 double entries).  If the same params are used for every
// rep in a batch (which they are — params are fixed per hypothesis), the
// caller holds one instance of m_factor::Table and calls per_scale_log_m
// with it.

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "canonical_pmf.hpp"

namespace zprime::m_factor {

// Precomputed log-PMF lookup table for one set of (σ, L, I0) parameters.
struct Table {
    int x_min;
    int x_max;
    std::vector<double> log_pmf;  // length = x_max - x_min; indexed by X - x_min

    Table(double sigma, double L, double I0, int x_min_, int x_max_)
        : x_min(x_min_), x_max(x_max_)
    {
        const int n = x_max_ - x_min_;
        log_pmf.resize(static_cast<size_t>(n));

        // Build unnormalised density on the grid.
        double z_m = 0.0;
        std::vector<double> unnorm(static_cast<size_t>(n));
        for (int xi = 0; xi < n; ++xi) {
            double X = static_cast<double>(x_min_ + xi);
            double v = canonical_pmf::is_likelihood(X, sigma, L)
                     * canonical_pmf::mc_likelihood(X, I0);
            unnorm[xi] = v;
            z_m += v;
        }
        // Log-normalise; zero-mass grid points → -inf.
        const double neg_inf = -std::numeric_limits<double>::infinity();
        if (z_m == 0.0) {
            for (auto& lp : log_pmf) lp = neg_inf;
        } else {
            double log_z = std::log(z_m);
            for (int xi = 0; xi < n; ++xi) {
                log_pmf[xi] = (unnorm[xi] > 0.0)
                    ? (std::log(unnorm[xi]) - log_z)
                    : neg_inf;
            }
        }
    }
};

// Σ_i log P_M(S_i; σ, L, I0) per scale.
//
//   scales:    (n_scales, n_ints) int32, row-major
//   tbl:       precomputed log-PMF table
//   out:       (n_scales,) double — overwritten
inline void per_scale_log_m(
    const std::int32_t* scales, int n_scales, int n_ints,
    const Table& tbl,
    double* out
) {
    const double neg_inf = -std::numeric_limits<double>::infinity();
    for (int s = 0; s < n_scales; ++s) {
        double acc = 0.0;
        const std::int32_t* row = scales + static_cast<std::size_t>(s) * n_ints;
        for (int i = 0; i < n_ints; ++i) {
            int X = static_cast<int>(row[i]);
            if (X < tbl.x_min || X >= tbl.x_max) {
                acc = neg_inf;
                break;
            }
            double lp = tbl.log_pmf[static_cast<size_t>(X - tbl.x_min)];
            if (lp == neg_inf) {
                acc = neg_inf;
                break;
            }
            acc += lp;
        }
        out[s] = acc;
    }
}

}  // namespace zprime::m_factor
