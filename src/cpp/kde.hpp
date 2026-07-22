// 1-D Gaussian KDE evaluation — replicates scipy.stats.gaussian_kde(
// data, bw_method=0.05)(X_eval).
//
// scipy convention for scalar bw_method:
//   covariance_factor = bw_method
//   bandwidth h = covariance_factor * sqrt(var(data))   [ddof=0]
//
// Evaluation:
//   KDE(x) = (1 / (n · h · sqrt(2π))) · Σ_i exp(-(x - xi)² / (2 h²))
//
// No boundary correction (scipy doesn't apply one in 1-D).
//
// Implementation note: the hot loop is `Σ exp(-z²)` over n_data≈70k for
// each of ~2000 evaluation points.  We use double precision throughout
// (the JSD eats KDE outputs in log-space and that's where precision
// matters); the inner loop is structured to permit `#pragma omp simd`
// and to amortise the constant factor.

#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace zprime::kde {

// Population variance (ddof=0), matching numpy's default.
inline double population_variance(const double* data, std::size_t n) {
    if (n == 0) return 0.0;
    double mean = 0.0;
    for (std::size_t i = 0; i < n; ++i) mean += data[i];
    mean /= static_cast<double>(n);
    double ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double d = data[i] - mean;
        ss += d * d;
    }
    return ss / static_cast<double>(n);
}

inline double scipy_bandwidth(const double* data, std::size_t n,
                              double bw_factor) {
    double var = population_variance(data, n);
    if (var <= 0.0) {
        // Degenerate (all-equal) data — fall back to a tiny bandwidth
        // so the density is a near-delta.  scipy would error here; we
        // prefer to return something well-defined.
        return 1e-6;
    }
    return bw_factor * std::sqrt(var);
}

// Evaluate the KDE at every point in `X_eval`.
//
//   data:     length n_data, double
//   X_eval:   length n_eval, double
//   out:      length n_eval, double — overwritten with KDE(x) values
//   h:        bandwidth (typically `scipy_bandwidth(data, n_data, 0.05)`)
//
// `out` may safely alias `X_eval` only if the caller does not need
// `X_eval` after the call.
inline void evaluate(
    const double* data, std::size_t n_data,
    const double* X_eval, std::size_t n_eval,
    double h,
    double* out
) {
    if (n_data == 0 || h <= 0.0) {
        for (std::size_t k = 0; k < n_eval; ++k) out[k] = 0.0;
        return;
    }
    const double inv_h = 1.0 / h;
    const double inv_two_h2 = 0.5 * inv_h * inv_h;
    constexpr double sqrt_2pi = 2.5066282746310002;   // sqrt(2π)
    const double norm = 1.0 / (static_cast<double>(n_data) * h * sqrt_2pi);

    for (std::size_t k = 0; k < n_eval; ++k) {
        const double xk = X_eval[k];
        double acc = 0.0;
        #pragma omp simd reduction(+:acc)
        for (std::size_t i = 0; i < n_data; ++i) {
            double z = xk - data[i];
            acc += std::exp(-z * z * inv_two_h2);
        }
        out[k] = acc * norm;
    }
}

// Convenience: build the data buffer as `cumsum(ints, axis=1).ravel()`
// in float space, then evaluate.  Caller provides scratch.
//
//   ints:     (n_scales, n_ints) int32
//   X_eval:   length n_eval, double
//   out:      length n_eval, double
//   scratch:  length n_scales * n_ints, double — caller-allocated
inline void evaluate_from_ints(
    const std::int32_t* ints, int n_scales, int n_ints,
    const double* X_eval, std::size_t n_eval,
    double bw_factor,
    double* scratch, double* out
) {
    const std::size_t n_data = static_cast<std::size_t>(n_scales) *
                               static_cast<std::size_t>(n_ints);
    for (int s = 0; s < n_scales; ++s) {
        std::int64_t acc = 0;
        for (int i = 0; i < n_ints; ++i) {
            acc += ints[s * n_ints + i];
            scratch[s * n_ints + i] = static_cast<double>(acc);
        }
    }
    double h = scipy_bandwidth(scratch, n_data, bw_factor);
    evaluate(scratch, n_data, X_eval, n_eval, h, out);
}

}  // namespace zprime::kde
