// Canonical Melody step-size PMF, evaluated on an integer-cent grid.
//
// The canonical Melody density is the (unnormalised) product
//
//     ρ(X) = L_IS(X; σ, L) · L_MC(X; I0)
//          = Φ(X / (2σ))^L · exp(-X / I0)
//
// where Φ is the standard normal CDF.  ``build_canonical_pmf(...)``
// evaluates ρ on the integer-cent grid ``[x_min, x_max)``, normalises
// it to a discrete PMF, and returns it as a ``sampler::DiscreteTable``
// so the existing `draw_value` primitive can sample steps from it.
//
// Replaces the role of the legacy step-interval KDE in cpp: MH cells
// now draw their steps from this PMF, not from `step_kde.npy`.
//
// The parameters ``(σ, L, I0)`` are read from the cell's manifest;
// they ultimately come from ``models.yaml`` under ``melody.canonical``
// (populated by ``pipeline.py melody-fit``).

#pragma once

#include <cmath>
#include <vector>

#include "sampler.hpp"

namespace zprime::canonical_pmf {

// Standard normal CDF.  std::erfc is the complementary error function
// of the *standard* error variable; Φ(z) = 0.5 · erfc(-z / √2).
inline double std_normal_cdf(double z) {
    constexpr double inv_sqrt2 = 0.70710678118654752440;
    return 0.5 * std::erfc(-z * inv_sqrt2);
}

// IS likelihood factor evaluated at integer-cent step size X.
//   L_IS(X | σ, L) = Φ(X / (2σ))^L
// Returns 0 for X <= 0 (the integer-cent grid starts at 1; this is a
// defensive guard).
inline double is_likelihood(double X, double sigma, double L) {
    if (X <= 0.0 || sigma <= 0.0) return 0.0;
    double phi = std_normal_cdf(X / (2.0 * sigma));
    return std::pow(phi, L);
}

// MC likelihood factor.  L_MC(X | I0) = exp(-X / I0).
inline double mc_likelihood(double X, double I0) {
    if (I0 <= 0.0) return 0.0;
    return std::exp(-X / I0);
}

// Build a DiscreteTable holding the canonical-Melody step-size PMF
// evaluated on the integer-cent grid [x_min, x_max).  The unnormalised
// density is summed over the grid and divided through, giving a true
// discrete PMF that ``sampler::draw_value`` can sample from.
inline sampler::DiscreteTable build_canonical_pmf(
    double sigma, double L, double I0,
    int x_min, int x_max
) {
    if (x_max <= x_min) {
        throw std::runtime_error(
            "build_canonical_pmf: x_max must be > x_min"
        );
    }
    const int n = x_max - x_min;
    std::vector<double> pairs(static_cast<std::size_t>(n) * 2);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = static_cast<double>(x_min + i);
        double rho = is_likelihood(x, sigma, L) * mc_likelihood(x, I0);
        pairs[2 * i]     = x;
        pairs[2 * i + 1] = rho;
        sum += rho;
    }
    if (!(sum > 0.0)) {
        throw std::runtime_error(
            "build_canonical_pmf: canonical density integrates to 0 — "
            "check (sigma, L, I0)"
        );
    }
    // sampler::build_table normalises the cdf internally, but we
    // pre-normalise so callers get a true PMF in `pairs`.  No harm.
    for (int i = 0; i < n; ++i) pairs[2 * i + 1] /= sum;
    return sampler::build_table(pairs.data(), n);
}

}  // namespace zprime::canonical_pmf
