// Fitness computation: given a normalised score-table and a batch of scales,
// produce per-(param, scale) mean-fitness.
//
// SIGN CONVENTION (see src/NAMES.md): this C++ backend keeps the numerically
// equivalent *energy* form.  `fitness_sign = -1` (from the manifest) means the
// value stored here is actually a neg-fitness / energy, and the integrand is
// written `exp(-β · value)` downstream — identical to the pure-Python path's
// `exp(+β · fitness)` because log Z is invariant under fitness ≡ -value.  Do
// not "fix" the -β to +β here; the sign lives in `fitness_sign` instead.

#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace zprime::fitness {

// Generate "all_intervals" for one scale's step sizes.  Two variants:
//   - "first":    n_ints * (n_ints + 1) / 2 intervals (relative to first note)
//   - "circular": n_ints * (n_ints - 1) intervals (all pairwise, excluding octave)
//
// Returns the count written to `out` (capacity must be at least that).

enum class IntervalAlg { First, Circular };

inline IntervalAlg parse_interval_alg(const std::string& s) {
    if (s == "first") return IntervalAlg::First;
    if (s == "circular") return IntervalAlg::Circular;
    throw std::runtime_error("unknown interval_alg: " + s);
}

inline int max_intervals(int n_ints, IntervalAlg alg) {
    return (alg == IntervalAlg::First)
        ? n_ints * (n_ints + 1) / 2
        : n_ints * (n_ints - 1);
}

// Write intervals for one scale.  Returns the number of intervals written.
inline int compute_intervals(
    const int32_t* steps, int n_ints, IntervalAlg alg, int32_t* out
) {
    int k = 0;
    if (alg == IntervalAlg::First) {
        // For each i, cumsum starting from steps[i:]:
        //   intervals[i] partial sums of (steps[i], steps[i+1], ...).
        for (int i = 0; i < n_ints; ++i) {
            int32_t acc = 0;
            for (int j = i; j < n_ints; ++j) {
                acc += steps[j];
                out[k++] = acc;
            }
        }
    } else {
        // Circular: for each rotation i, cumsum of first n_ints-1 elements
        // of rolled steps.  Equivalent to: for each starting note, the
        // intervals to all other notes within one cycle.
        for (int i = 0; i < n_ints; ++i) {
            int32_t acc = 0;
            for (int j = 0; j < n_ints - 1; ++j) {
                acc += steps[(i + j) % n_ints];
                out[k++] = acc;
            }
        }
    }
    return k;
}

// Compute per-(param, scale) mean fitness.
//   table:  (n_params_flat * imax) float, row-major
//   scales: (n_scales * n_ints) int32, row-major
//   out:    (n_params_flat * n_scales) double, row-major
// Costs out-of-range intervals (>= imax) are skipped (nanmean behaviour).
// fitness_sign is applied at the end.
inline void compute_fitness(
    const float* table, int n_params_flat, int imax,
    const int32_t* scales, int n_ints, int n_scales,
    IntervalAlg alg, double fitness_sign,
    double* out
) {
    int max_iv = max_intervals(n_ints, alg);
    std::vector<int32_t> intervals(max_iv);

    for (int s = 0; s < n_scales; ++s) {
        int n_iv = compute_intervals(scales + s * n_ints, n_ints, alg,
                                     intervals.data());
        // For each param, accumulate mean over in-range intervals.
        for (int p = 0; p < n_params_flat; ++p) {
            const float* row = table + static_cast<size_t>(p) * imax;
            double sum = 0.0;
            int n_valid = 0;
            for (int i = 0; i < n_iv; ++i) {
                int32_t iv = intervals[i];
                if (iv < 0 || iv >= imax) continue;
                double v = row[iv];
                if (std::isnan(v)) continue;
                sum += v;
                ++n_valid;
            }
            double mean = (n_valid > 0) ? (sum / n_valid)
                                        : std::numeric_limits<double>::quiet_NaN();
            out[static_cast<size_t>(p) * n_scales + s] = fitness_sign * mean;
        }
    }
}

}  // namespace zprime::fitness
