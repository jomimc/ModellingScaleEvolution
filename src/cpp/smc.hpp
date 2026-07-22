// Annealed SMC sampler (annealed SIR + R-preserving rejuvenation) — the cpp
// production port of `genpop.generate_populations.run_annealed_sir`.
//
// One chain climbs the (ascending) β grid: at the base β a fat one-shot SIR
// draw (factor baked in), then each higher β reweights the *current*
// particles by the incremental exp(-(β_k − β_{k-1})·C), resamples, and
// rejuvenates with R-preserving Metropolis sweeps that re-diversify the
// population.  Without the rejuvenation step repeated resampling collapses the
// chain's genealogy and biases the high-β marginal (the reason the one-shot
// `sir.hpp` path is insufficient — see the genpop refactor notes).
//
// Parity target: `run_annealed_sir`.  RNG differs (no deterministic seeding),
// so cpp == python is *distributional* (gate 5), not bit-exact; the fitness /
// factor / move math mirror the python verbatim.
//
// Reuses: fitness.hpp (compute_fitness), is_factor / m_factor (the β-independent
// per-scale factor), sampler.hpp (uniform_simplex_constrained), and the
// softmax / cdf / resample helpers in sir.hpp.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "fitness.hpp"
#include "is_factor.hpp"
#include "m_factor.hpp"
#include "sir.hpp"

namespace zprime::smc {

// Which β-independent per-scale factor multiplies the SIR weight.
enum class Kind { HOnly, HIS, MHSimplex };

inline Kind parse_kind(const std::string& s) {
    if (s == "H_only") return Kind::HOnly;
    if (s == "H_IS") return Kind::HIS;
    if (s == "MH_simplex") return Kind::MHSimplex;
    throw std::runtime_error("smc: unknown kind: " + s);
}

// Everything fixed across the chain.  Pointers are borrowed (caller owns).
struct CellSpec {
    // Sampler.
    int R_fixed = 0;                              // 0 => use R_pool
    const sampler::DiscreteTable* R_pool = nullptr;
    int n_ints = 0;

    // Cost.
    const float* score_row = nullptr;             // (imax,) float32
    int imax = 0;
    fitness::IntervalAlg alg = fitness::IntervalAlg::First;
    double fitness_sign = -1.0;

    // Factor.
    Kind kind = Kind::HOnly;
    double is_sigma = 0.0, is_L = 0.0;            // H_IS
    const m_factor::Table* m_table = nullptr;     // MH_simplex (precomputed)

    // SMC sizing / knobs.
    int n_scales = 1000;
    int sir_oversample = 20;
    int n_move_sweeps = 10;
    int move_dx_max = 50;
    int min_step = 1;

    // Early stop.
    bool early_stop = true;
    int distinct_floor = 20;
    double step_ess_floor = 10.0;
};

// Fill `out` (n_scales,) with the β-independent per-scale log-factor for the
// current population; H_only leaves it zeroed.
inline void compute_factor(
    const CellSpec& cs, const std::int32_t* ints, int n, double* out
) {
    if (cs.kind == Kind::HOnly) {
        for (int i = 0; i < n; ++i) out[i] = 0.0;
    } else if (cs.kind == Kind::HIS) {
        is_factor::per_scale_log_is(ints, n, cs.n_ints, cs.is_sigma, cs.is_L, out);
    } else {  // MHSimplex
        m_factor::per_scale_log_m(ints, n, cs.n_ints, *cs.m_table, out);
    }
}

// Exact distinct-row count (lexicographic sort of row indices).  Used only
// for the early-stop test, so the n log n fitness is negligible.
inline int distinct_rows(const std::int32_t* ints, int n, int n_ints) {
    if (n <= 0) return 0;
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    auto less = [&](int a, int b) {
        const std::int32_t* ra = ints + static_cast<std::size_t>(a) * n_ints;
        const std::int32_t* rb = ints + static_cast<std::size_t>(b) * n_ints;
        for (int k = 0; k < n_ints; ++k) {
            if (ra[k] != rb[k]) return ra[k] < rb[k];
        }
        return false;
    };
    std::sort(order.begin(), order.end(), less);
    int distinct = 1;
    for (int i = 1; i < n; ++i) {
        const std::int32_t* ra = ints + static_cast<std::size_t>(order[i - 1]) * n_ints;
        const std::int32_t* rb = ints + static_cast<std::size_t>(order[i]) * n_ints;
        bool eq = true;
        for (int k = 0; k < n_ints; ++k) if (ra[k] != rb[k]) { eq = false; break; }
        if (!eq) ++distinct;
    }
    return distinct;
}

// Scratch reused across β and sweeps so the chain allocates once.
struct ChainScratch {
    std::vector<std::int32_t> cur;     // n_scales * n_ints
    std::vector<double>       fitness;    // n_scales
    std::vector<double>       logF;    // n_scales
    std::vector<std::int32_t> prop;    // n_scales * n_ints
    std::vector<double>       fitness_p;  // n_scales
    std::vector<double>       logF_p;  // n_scales
    std::vector<double>       log_w;   // max(n_pool, n_scales)
    std::vector<double>       w;       // "
    std::vector<double>       cdf;     // "
    std::vector<std::int32_t> idx;     // n_scales
    // base pool
    std::vector<std::int32_t> pool;    // n_pool * n_ints
    std::vector<double>       pool_c;  // n_pool
    std::vector<double>       pool_f;  // n_pool

    void resize(int n_pool, int n_scales, int n_ints) {
        const std::size_t S = static_cast<std::size_t>(n_scales);
        const std::size_t P = static_cast<std::size_t>(n_pool);
        cur.assign(S * n_ints, 0);
        fitness.assign(S, 0.0); logF.assign(S, 0.0);
        prop.assign(S * n_ints, 0);
        fitness_p.assign(S, 0.0); logF_p.assign(S, 0.0);
        std::size_t big = std::max(P, S);
        log_w.assign(big, 0.0); w.assign(big, 0.0); cdf.assign(big, 0.0);
        idx.assign(S, 0);
        pool.assign(P * n_ints, 0);
        pool_c.assign(P, 0.0); pool_f.assign(P, 0.0);
    }
};

// One R-preserving Metropolis rejuvenation pass set (n_sweeps).  Updates
// cur/fitness/logF in place; returns the mean acceptance rate.
inline double rejuvenate(
    const CellSpec& cs, ChainScratch& sc, double beta, std::mt19937_64& rng
) {
    const int n = cs.n_scales, ni = cs.n_ints;
    if (ni < 2 || cs.n_move_sweeps <= 0) return std::numeric_limits<double>::quiet_NaN();
    const bool has_factor = (cs.kind != Kind::HOnly);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    long accepts = 0, total = 0;

    for (int sweep = 0; sweep < cs.n_move_sweeps; ++sweep) {
        // Build the full proposal: transfer δ cents i→j for every particle.
        // Invalid moves (donor would drop below min_step) are still built but
        // rejected below — their (possibly garbage) fitness never gets accepted.
        std::vector<int> ii(n), jj(n), dd(n);
        for (int k = 0; k < n; ++k) {
            int i = std::uniform_int_distribution<int>(0, ni - 1)(rng);
            int off = std::uniform_int_distribution<int>(0, ni - 2)(rng);
            int j = (i + 1 + off) % ni;
            int delta = std::uniform_int_distribution<int>(1, cs.move_dx_max)(rng);
            ii[k] = i; jj[k] = j; dd[k] = delta;
            std::int32_t* dst = sc.prop.data() + static_cast<std::size_t>(k) * ni;
            const std::int32_t* src = sc.cur.data() + static_cast<std::size_t>(k) * ni;
            for (int t = 0; t < ni; ++t) dst[t] = src[t];
            dst[i] -= delta;
            dst[j] += delta;
        }
        fitness::compute_fitness(cs.score_row, 1, cs.imax, sc.prop.data(), ni, n,
                            cs.alg, cs.fitness_sign, sc.fitness_p.data());
        if (has_factor) compute_factor(cs, sc.prop.data(), n, sc.logF_p.data());

        for (int k = 0; k < n; ++k) {
            ++total;
            bool valid = (sc.cur[static_cast<std::size_t>(k) * ni + ii[k]] - dd[k]) >= cs.min_step;
            if (!valid) continue;
            double dlogp = -beta * (sc.fitness_p[k] - sc.fitness[k]);
            if (has_factor) dlogp += (sc.logF_p[k] - sc.logF[k]);
            if (!std::isfinite(dlogp)) continue;
            if (std::log(uni(rng)) < dlogp) {
                std::int32_t* dst = sc.cur.data() + static_cast<std::size_t>(k) * ni;
                const std::int32_t* src = sc.prop.data() + static_cast<std::size_t>(k) * ni;
                for (int t = 0; t < ni; ++t) dst[t] = src[t];
                sc.fitness[k] = sc.fitness_p[k];
                if (has_factor) sc.logF[k] = sc.logF_p[k];
                ++accepts;
            }
        }
    }
    return total > 0 ? static_cast<double>(accepts) / total : std::numeric_limits<double>::quiet_NaN();
}

// Run one annealed-SMC chain.  Calls
//   on_beta(bi, const int32* ints, ess, distinct, accept)
// once per produced β (a contiguous prefix 0..stopped_at of `betas`).
// Returns stopped_at (−1 if the base draw was degenerate).
template <typename PerBeta>
int run_chain(
    const CellSpec& cs, const double* betas, int n_beta,
    std::mt19937_64& rng, ChainScratch& sc, PerBeta on_beta
) {
    const int n = cs.n_scales, ni = cs.n_ints;
    const int n_pool = cs.sir_oversample * n;
    sc.resize(n_pool, n, ni);

    // --- base β: fat one-shot SIR draw, factor baked in -------------------
    sampler::uniform_simplex_constrained(
        cs.R_fixed, cs.R_pool, ni, n_pool, rng, sc.pool.data());
    fitness::compute_fitness(cs.score_row, 1, cs.imax, sc.pool.data(), ni, n_pool,
                        cs.alg, cs.fitness_sign, sc.pool_c.data());
    compute_factor(cs, sc.pool.data(), n_pool, sc.pool_f.data());
    const double neg_inf = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_pool; ++i) {
        double c = sc.pool_c[i];
        sc.log_w[i] = std::isfinite(c) ? (-betas[0] * c + sc.pool_f[i]) : neg_inf;
    }
    double ess = sir::softmax_and_ess(sc.log_w.data(), n_pool, sc.w.data());
    if (ess <= 0.0) return -1;
    sir::weights_to_cdf(sc.w.data(), n_pool, sc.cdf.data());
    sir::resample_indices(sc.cdf.data(), n_pool, n, rng, sc.idx.data());
    for (int k = 0; k < n; ++k) {
        const std::int32_t* src = sc.pool.data() + static_cast<std::size_t>(sc.idx[k]) * ni;
        std::int32_t* dst = sc.cur.data() + static_cast<std::size_t>(k) * ni;
        for (int t = 0; t < ni; ++t) dst[t] = src[t];
        sc.fitness[k] = sc.pool_c[sc.idx[k]];
        sc.logF[k] = sc.pool_f[sc.idx[k]];
    }
    double accept = rejuvenate(cs, sc, betas[0], rng);
    int distinct = distinct_rows(sc.cur.data(), n, ni);
    on_beta(0, sc.cur.data(), ess, distinct, accept);
    if (cs.early_stop && distinct < cs.distinct_floor) return 0;

    // --- anneal upward ----------------------------------------------------
    for (int bi = 1; bi < n_beta; ++bi) {
        double delta = betas[bi] - betas[bi - 1];
        for (int k = 0; k < n; ++k) {
            double c = sc.fitness[k];
            sc.log_w[k] = std::isfinite(c) ? (-delta * c) : neg_inf;
        }
        ess = sir::softmax_and_ess(sc.log_w.data(), n, sc.w.data());
        if (ess <= 0.0) return bi - 1;
        sir::weights_to_cdf(sc.w.data(), n, sc.cdf.data());
        sir::resample_indices(sc.cdf.data(), n, n, rng, sc.idx.data());
        // Gather into prop as scratch, then swap back into cur.
        for (int k = 0; k < n; ++k) {
            const std::int32_t* src = sc.cur.data() + static_cast<std::size_t>(sc.idx[k]) * ni;
            std::int32_t* dst = sc.prop.data() + static_cast<std::size_t>(k) * ni;
            for (int t = 0; t < ni; ++t) dst[t] = src[t];
            sc.fitness_p[k] = sc.fitness[sc.idx[k]];
            sc.logF_p[k] = sc.logF[sc.idx[k]];
        }
        std::swap(sc.cur, sc.prop);
        std::swap(sc.fitness, sc.fitness_p);
        std::swap(sc.logF, sc.logF_p);

        accept = rejuvenate(cs, sc, betas[bi], rng);
        distinct = distinct_rows(sc.cur.data(), n, ni);
        on_beta(bi, sc.cur.data(), ess, distinct, accept);
        if (cs.early_stop) {
            if (distinct < cs.distinct_floor) return bi;
            if (ess < cs.step_ess_floor) return bi;
        }
    }
    return n_beta - 1;
}

}  // namespace zprime::smc
