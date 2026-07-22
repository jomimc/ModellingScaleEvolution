// Samplers: canonical_step, canonical_step_octave, uniform_simplex_constrained.
//
// Each function writes `n_scales` rows of `n_ints` integer-cent step
// intervals into `out` (row-major, capacity = n_scales * n_ints).

#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace zprime::sampler {

// A discrete distribution: parallel arrays of values and CDF.
struct DiscreteTable {
    std::vector<int32_t> values;  // possible draws
    std::vector<double> cdf;      // cumulative probabilities, last == 1.0
};

// Build a DiscreteTable from parallel arrays of (value, prob).
// `pairs` is a flat array of length 2*n: [v0, p0, v1, p1, ...]
// (as exported by `np.stack([values, probs], axis=1).ravel()`).
inline DiscreteTable build_table(const double* pairs, size_t n) {
    DiscreteTable t;
    t.values.reserve(n);
    t.cdf.reserve(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        t.values.push_back(static_cast<int32_t>(std::lround(pairs[2 * i])));
        sum += pairs[2 * i + 1];
        t.cdf.push_back(sum);
    }
    // Normalize (defensive — the exporter should hand us already-normalized).
    if (sum > 0) {
        for (auto& c : t.cdf) c /= sum;
    }
    if (!t.cdf.empty()) t.cdf.back() = 1.0;  // anchor against fp drift
    return t;
}

// Draw one value via binary search on the CDF.
inline int32_t draw_value(const DiscreteTable& t, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double u = uni(rng);
    auto it = std::lower_bound(t.cdf.begin(), t.cdf.end(), u);
    size_t idx = static_cast<size_t>(it - t.cdf.begin());
    if (idx >= t.values.size()) idx = t.values.size() - 1;
    return t.values[idx];
}

// --- Sampler 1: canonical_step ------------------------------------------
// Sample n_ints iid integer-cent steps from the canonical Melody PMF.
// The PMF is built once (in main.cpp from manifest params) and passed
// in as a DiscreteTable.

inline void canonical_step(
    const DiscreteTable& pmf, int n_ints, int n_scales,
    std::mt19937_64& rng, int32_t* out
) {
    for (int s = 0; s < n_scales; ++s) {
        for (int i = 0; i < n_ints; ++i) {
            out[s * n_ints + i] = draw_value(pmf, rng);
        }
    }
}

// --- Sampler 2: canonical_step_octave -----------------------------------
// Sample n_ints iid integer-cent steps from the canonical Melody PMF,
// then rescale each row to sum exactly to `target` via largest-remainder
// rounding (matches Python's `_rescale_to_sum`).

namespace _detail {

inline void rescale_to_sum_row(int32_t* row, int n, int target) {
    int64_t row_sum = 0;
    for (int i = 0; i < n; ++i) row_sum += row[i];
    if (row_sum == 0) {
        // Force at least one cell to 1 so rescaling is well-defined.
        row[0] = 1;
        row_sum = 1;
    }
    // scaled = row * target / row_sum (as double)
    std::vector<double> scaled(n);
    std::vector<int32_t> floored(n);
    std::vector<double> remainder(n);
    int64_t floor_sum = 0;
    for (int i = 0; i < n; ++i) {
        scaled[i] = static_cast<double>(row[i]) * target / static_cast<double>(row_sum);
        floored[i] = static_cast<int32_t>(std::floor(scaled[i]));
        remainder[i] = scaled[i] - floored[i];
        floor_sum += floored[i];
    }
    int deficit = target - static_cast<int>(floor_sum);  // >= 0
    // Rank by descending remainder; add 1 to the top `deficit` cells.
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return remainder[a] > remainder[b]; });
    for (int i = 0; i < deficit && i < n; ++i) {
        floored[order[i]] += 1;
    }
    for (int i = 0; i < n; ++i) row[i] = floored[i];
}

}  // namespace _detail

inline void canonical_step_octave(
    const DiscreteTable& pmf, int octave_cents, int n_ints, int n_scales,
    std::mt19937_64& rng, int32_t* out
) {
    for (int s = 0; s < n_scales; ++s) {
        int32_t* row = out + s * n_ints;
        for (int i = 0; i < n_ints; ++i) row[i] = draw_value(pmf, rng);
        _detail::rescale_to_sum_row(row, n_ints, octave_cents);
    }
}

// --- Sampler 3: uniform_simplex_constrained ------------------------------
// Cut-points uniform on the truncated simplex { steps > 0, sum = R }.
// R is either fixed (R_pool == nullptr) or drawn per-row from R_pool.
// Every step is implicitly bounded below by 1 cent through the integer
// rounding (a row of all-zeros gets a single 1 cent forced into position
// [0]).

inline void uniform_simplex_constrained(
    int R_fixed,                       // 0 => use R_pool
    const DiscreteTable* R_pool,       // nullptr => use R_fixed
    int n_ints, int n_scales,
    std::mt19937_64& rng, int32_t* out
) {
    if (n_ints == 1) {
        for (int s = 0; s < n_scales; ++s) {
            int R = (R_pool != nullptr) ? draw_value(*R_pool, rng) : R_fixed;
            if (R < 0) {
                throw std::runtime_error(
                    "uniform_simplex_constrained: R < 0 (infeasible)"
                );
            }
            out[s] = R;
        }
        return;
    }

    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<double> cuts(n_ints - 1);

    for (int s = 0; s < n_scales; ++s) {
        int R = (R_pool != nullptr) ? draw_value(*R_pool, rng) : R_fixed;
        if (R < 0) {
            throw std::runtime_error(
                "uniform_simplex_constrained: R < 0 (infeasible)"
            );
        }

        // Draw n_ints-1 uniforms on [0, 1), sort, scale by R.
        for (int i = 0; i < n_ints - 1; ++i) cuts[i] = uni(rng);
        std::sort(cuts.begin(), cuts.end());

        int32_t* row = out + s * n_ints;
        double prev = 0.0;
        for (int i = 0; i < n_ints - 1; ++i) {
            double curr = cuts[i] * R;
            row[i] = static_cast<int32_t>(std::lround(curr - prev));
            prev = curr;
        }
        row[n_ints - 1] = static_cast<int32_t>(std::lround(R - prev));
    }
}

}  // namespace zprime::sampler
