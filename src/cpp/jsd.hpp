// Jensen-Shannon distance — replicates
// scipy.spatial.distance.jensenshannon(P, Q, base=None) (i.e. natural log,
// `sqrt(0.5·KL(P,M) + 0.5·KL(Q,M))` with `M = 0.5·(P + Q)`).
//
// scipy normalises P and Q to sum to 1 before the KL; we do the same.

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace zprime::jsd {

inline double xlogy(double x, double y) {
    // 0 · log(0) := 0; otherwise x · log(y).
    return (x == 0.0) ? 0.0 : x * std::log(y);
}

// Normalise into `out` (length n); returns the original sum.  If the
// sum is <= 0, `out` is left zeroed and the function returns 0.
inline double normalise(const double* x, std::size_t n, double* out) {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) s += x[i];
    if (s <= 0.0) {
        for (std::size_t i = 0; i < n; ++i) out[i] = 0.0;
        return 0.0;
    }
    const double inv = 1.0 / s;
    for (std::size_t i = 0; i < n; ++i) out[i] = x[i] * inv;
    return s;
}

// JSD between two unnormalised distributions on the same grid.
// Returns NaN if either side sums to <= 0.
inline double distance(const double* P, const double* Q, std::size_t n) {
    std::vector<double> Pn(n), Qn(n);
    double sP = normalise(P, n, Pn.data());
    double sQ = normalise(Q, n, Qn.data());
    if (sP <= 0.0 || sQ <= 0.0) return std::nan("");

    double divergence = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double p = Pn[i];
        const double q = Qn[i];
        const double m = 0.5 * (p + q);
        if (m == 0.0) continue;
        // KL(P || M) + KL(Q || M), each weighted by 0.5 → 0.5·(P+Q)·log(.)
        divergence += 0.5 * (xlogy(p, p / m) + xlogy(q, q / m));
    }
    if (divergence < 0.0) divergence = 0.0;  // guard against fp drift
    return std::sqrt(divergence);
}

}  // namespace zprime::jsd
