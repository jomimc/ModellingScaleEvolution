// Per-scale IS likelihood-factor energy for the H_IS integrand.
//
// H_IS adds ``Σ_i log L_IS(S_i; σ, L)`` to the per-scale energy
// (on top of ``-β·C(S)``).  This is the cpp-side analogue of
// ``z_estimator._sum_log_is_likelihood`` in the python pipeline.
//
//   log L_IS(X | σ, L) = L · log Φ(X / (2σ))
//
// where Φ is the standard normal CDF (see canonical_pmf.hpp).
// For X <= 0 we return -inf, matching numpy's `log(0)` -> -inf.

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "canonical_pmf.hpp"

namespace zprime::is_factor {

// Σ_i log L_IS(S_i; σ, L) per scale.
//
//   scales:    (n_scales, n_ints) int32, row-major
//   out:       (n_scales,) double — overwritten
inline void per_scale_log_is(
    const std::int32_t* scales, int n_scales, int n_ints,
    double sigma, double L,
    double* out
) {
    const double neg_inf = -std::numeric_limits<double>::infinity();
    for (int s = 0; s < n_scales; ++s) {
        double acc = 0.0;
        const std::int32_t* row = scales + static_cast<std::size_t>(s) * n_ints;
        for (int i = 0; i < n_ints; ++i) {
            double X = static_cast<double>(row[i]);
            if (X <= 0.0) {                                         // log(0) → -inf
                acc = neg_inf;
                break;
            }
            double phi = canonical_pmf::std_normal_cdf(X / (2.0 * sigma));
            if (phi <= 0.0) {                                       // numerical safety
                acc = neg_inf;
                break;
            }
            acc += L * std::log(phi);
        }
        out[s] = acc;
    }
}

}  // namespace zprime::is_factor
