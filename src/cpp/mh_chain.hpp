// MH chain (verbatim port of genpop.py::ScaleGenerator, which itself is a
// verbatim port of ModellingScaleEvolution/Src/generate_scales.py).
//
// Single β, single batch of n_scales accepted samples per call.  No β
// schedule, no "sample from old populations" branch (P1b=0 in legacy).
//
// Chain state is stored as `double` to match Python's semantics:
// `change_note` introduces floats via the dx perturbation, so after the
// first modify move the chain is float throughout.  Round-to-int
// happens only at fitness-lookup time (`std::lround`), matching Python's
// `np.round(ints).astype(int)` inside `get_fitness`.
//
// Output is float32 (`(nrep, n_scales, n_ints)`), produced by casting
// the double chain state at the end of each rep.  Matches the dtype
// genpop_save writes.
//
// Replicated quirks (see GENPOP.md for the reasoning):
//   - move_probA hard-coded [0.5, 0.5, 1] from _update_move_prob at
//     iter=0.  Middle branch unreachable (P1b=0).
//   - Modify branch builds from `ints_set.back()` (last accepted), not a
//     uniform draw from history — legacy choice tagged at genpop.py:213.
//   - Upper-bound reject: any proposed step ≥ 800 cents → skip without
//     counting (continue).
//   - First scale (`old_fitness = +inf`, `old_int_prob = 0`) is always
//     accepted; short-circuit instead of NaN-propagating.
//   - get_int_prob carried in log-space here to avoid the underflow
//     that np.prod(prob[...]) is one bad scale away from.
//   - Legacy "low acceptance early stop" guard checks
//     `attempt/accept < low_acc_rate` (reciprocated; never fires).
//     Ported as-is.
//   - Octave change_note uses explicit positive modulo
//     `((x % m) + m) % m` because C++'s fmod is round-toward-zero for
//     negatives (Python's % is floor-mod).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "fitness.hpp"
#include "sampler.hpp"

namespace zprime::mh {

// Bundles the empirical step-interval KDE for both the sampler and the
// `get_int_prob` lookup.  Build once per cell.
struct StepKde {
    sampler::DiscreteTable table;             // for proposals (bias_ints)
    std::vector<double>    log_prob_by_cents; // log p(cents); -inf where 0
    int                    uniform_max_int = 500;  // used when bias_ints=false

    // Build from parallel (value, prob) arrays as exported by Python.
    // `prob_size_hint` is the upper bound on integer cents for the
    // indexed lookup (typically imax = 1250).
    void build(const double* pairs, std::size_t n, int prob_size_hint) {
        table = sampler::build_table(pairs, n);
        log_prob_by_cents.assign(prob_size_hint,
                                 -std::numeric_limits<double>::infinity());
        for (std::size_t i = 0; i < n; ++i) {
            int cents = static_cast<int>(std::lround(pairs[2 * i]));
            double p  = pairs[2 * i + 1];
            if (cents < 0 || cents >= prob_size_hint) continue;
            if (p > 0.0) log_prob_by_cents[cents] = std::log(p);
        }
    }

    double log_prob_at(int cents) const {
        if (cents < 0 ||
            cents >= static_cast<int>(log_prob_by_cents.size())) {
            return -std::numeric_limits<double>::infinity();
        }
        return log_prob_by_cents[cents];
    }

    int32_t draw(std::mt19937_64& rng) const {
        return sampler::draw_value(table, rng);
    }
};

struct ChainConfig {
    int    n_ints     = 7;
    int    n_scales   = 10000;
    double beta       = 1.0;
    bool   octave     = false;
    bool   bias_ints  = true;
    fitness::IntervalAlg interval_alg = fitness::IntervalAlg::First;
    double fitness_sign  = -1.0;
    int    imax       = 1250;
    int    dx_max     = 50;
    int    n_report   = 100000;
    double low_acc_rate = 0.010;    // legacy guard; never fires
    int    upper_bound_step = 800;
    double P1a = 0.50, P1b = 0.00, P1c = 0.50;
    double P2a = 0.20, P2b = 0.80;
};

struct ChainScratch {
    std::vector<double>  current_ints;     // (n_ints,)
    std::vector<double>  proposed_ints;    // (n_ints,)
    std::vector<int32_t> proposed_rounded; // (n_ints,) reused per proposal
    std::vector<double>  new_scale;        // (n_ints + 1,) for change_note
    std::vector<int32_t> intervals_buf;    // sized via fitness::max_intervals
};

inline void round_to_int(const double* src, int n, int32_t* dst) {
    for (int i = 0; i < n; ++i) {
        dst[i] = static_cast<int32_t>(std::lround(src[i]));
    }
}

// Compute fitness of one (n_ints,) double scale.  Rounds at lookup time
// to match Python's `np.round(ints).astype(int)` in get_fitness.
// Returns fitness_sign * nanmean(score_row[in_range(intervals)]).
// Returns NaN if no in-range intervals.
inline double compute_one_fitness(
    const double* ints, int n_ints,
    const float* score_row, int imax,
    fitness::IntervalAlg alg, double fitness_sign,
    int32_t* rounded_scratch, int32_t* intervals_scratch
) {
    round_to_int(ints, n_ints, rounded_scratch);
    int n_iv = fitness::compute_intervals(
        rounded_scratch, n_ints, alg, intervals_scratch
    );
    double sum = 0.0;
    int n_valid = 0;
    for (int i = 0; i < n_iv; ++i) {
        int32_t iv = intervals_scratch[i];
        if (iv < 0 || iv >= imax) continue;
        double v = static_cast<double>(score_row[iv]);
        if (std::isnan(v)) continue;
        sum += v;
        ++n_valid;
    }
    if (n_valid == 0) return std::nan("");
    return fitness_sign * (sum / n_valid);
}

// Σ log p(round(I_i)).  Returns -inf if any rounded interval has
// zero step-KDE probability.
inline double sum_log_int_prob(
    const double* ints, int n_ints, const StepKde& kde
) {
    double s = 0.0;
    for (int i = 0; i < n_ints; ++i) {
        int cents = static_cast<int>(std::lround(ints[i]));
        double lp = kde.log_prob_at(cents);
        if (lp == -std::numeric_limits<double>::infinity()) {
            return -std::numeric_limits<double>::infinity();
        }
        s += lp;
    }
    return s;
}

inline void generate_new_ints(
    const ChainConfig& cfg, const StepKde& kde,
    std::mt19937_64& rng, double* out
) {
    if (cfg.bias_ints) {
        for (int i = 0; i < cfg.n_ints; ++i) {
            out[i] = static_cast<double>(kde.draw(rng));
        }
    } else {
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        for (int i = 0; i < cfg.n_ints; ++i) {
            out[i] = uni(rng) * kde.uniform_max_int;
        }
    }
    if (cfg.octave) {
        // Python: ints = ints / (sum(ints) / 1200) — i.e. rescale so
        // row sum is exactly 1200 (stored as doubles, no rounding).
        double s = 0.0;
        for (int i = 0; i < cfg.n_ints; ++i) s += out[i];
        if (s > 0.0) {
            double scale = 1200.0 / s;
            for (int i = 0; i < cfg.n_ints; ++i) out[i] *= scale;
        }
    }
}

inline void shuffle_ints_double(double* ints, int n, std::mt19937_64& rng) {
    std::shuffle(ints, ints + n, rng);
}

// change_note: perturb one interior cumsum index by dx ∈ uniform(-dx_max,
// +dx_max), sort, take diff.  Octave: positive modulo 1200 before sort.
// Non-octave: retry up to max_tries times if sorted scale has any
// negative entries (genpop.py:331-348).
inline void change_note(
    const double* ints, int n,
    bool octave, double dx_max,
    std::mt19937_64& rng,
    std::vector<double>& new_scale_scratch,
    double* out
) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    new_scale_scratch.resize(n + 1);

    constexpr int max_tries = 4096;
    for (int t = 0; t < max_tries; ++t) {
        // Rebuild cumsum from scratch each retry (legacy: line 335).
        new_scale_scratch[0] = 0.0;
        for (int j = 0; j < n; ++j) {
            new_scale_scratch[j + 1] = new_scale_scratch[j] + ints[j];
        }
        double dx = (uni(rng) - 0.5) * (2.0 * dx_max);

        int i;
        if (octave) {
            if (n > 2) {
                std::uniform_int_distribution<int> di(0, n - 3);
                i = di(rng) + 1;
            } else {
                i = 0;
            }
            new_scale_scratch[i] += dx;
            // Positive modulo: ((x mod 1200) + 1200) mod 1200.
            for (int j = 0; j < n + 1; ++j) {
                double v = std::fmod(new_scale_scratch[j], 1200.0);
                if (v < 0.0) v += 1200.0;
                new_scale_scratch[j] = v;
            }
            std::sort(new_scale_scratch.begin(), new_scale_scratch.end());
            break;
        } else {
            std::uniform_int_distribution<int> di(0, n - 2);
            i = di(rng) + 1;
            new_scale_scratch[i] += dx;
            std::sort(new_scale_scratch.begin(), new_scale_scratch.end());
            if (new_scale_scratch[0] >= 0.0) break;
            // else retry
        }
    }

    for (int j = 0; j < n; ++j) {
        out[j] = new_scale_scratch[j + 1] - new_scale_scratch[j];
    }
}

struct ChainStats {
    long proposals = 0;
    long accepts   = 0;
    int  n_returned = 0;
    bool early_stopped = false;
};

// Run one MH chain: write n_scales accepted (n_ints,) rows into
// `out_ints_double` (row-major double).  Caller casts to float32 for
// the on-disk population file.
inline ChainStats run_one_chain(
    const ChainConfig& cfg, const StepKde& kde,
    const float* score_row,
    std::mt19937_64& rng,
    ChainScratch& sc,
    double* out_ints_double
) {
    sc.current_ints.assign(cfg.n_ints, 0.0);
    sc.proposed_ints.assign(cfg.n_ints, 0.0);
    sc.proposed_rounded.assign(cfg.n_ints, 0);
    sc.new_scale.assign(cfg.n_ints + 1, 0.0);
    sc.intervals_buf.assign(
        fitness::max_intervals(cfg.n_ints, cfg.interval_alg), 0
    );

    const double move_probA0 = 0.5;
    const double move_probA1 = 0.5;
    const double move_probB0 = cfg.P2a;

    std::uniform_real_distribution<double> uni(0.0, 1.0);

    ChainStats st;
    bool first = true;
    double old_fitness = std::numeric_limits<double>::infinity();
    double log_old_int_prob = -std::numeric_limits<double>::infinity();

    int n_accepted = 0;
    while (n_accepted < cfg.n_scales) {
        double cointoss = uni(rng);
        if (n_accepted == 0) cointoss *= move_probA1;

        if (cointoss <= move_probA0) {
            generate_new_ints(cfg, kde, rng, sc.proposed_ints.data());
        } else if (cointoss <= move_probA1) {
            // Dead branch (P1b = 0).  Count as a proposal and skip.
            ++st.proposals;
            continue;
        } else {
            std::copy(sc.current_ints.begin(), sc.current_ints.end(),
                      sc.proposed_ints.begin());
            double sub = uni(rng);
            if (sub < move_probB0) {
                shuffle_ints_double(sc.proposed_ints.data(), cfg.n_ints, rng);
            } else {
                // change_note must not alias input/output: copy out first.
                static thread_local std::vector<double> change_in_buf;
                change_in_buf.assign(
                    sc.proposed_ints.begin(), sc.proposed_ints.end()
                );
                change_note(
                    change_in_buf.data(), cfg.n_ints,
                    cfg.octave, static_cast<double>(cfg.dx_max),
                    rng, sc.new_scale, sc.proposed_ints.data()
                );
            }
        }

        ++st.proposals;

        // Upper-bound reject: any step >= 800 (genpop.py:227).
        bool too_big = false;
        for (int i = 0; i < cfg.n_ints; ++i) {
            if (sc.proposed_ints[i] >= cfg.upper_bound_step) {
                too_big = true; break;
            }
        }
        if (too_big) continue;

        double fitness = compute_one_fitness(
            sc.proposed_ints.data(), cfg.n_ints,
            score_row, cfg.imax, cfg.interval_alg, cfg.fitness_sign,
            sc.proposed_rounded.data(), sc.intervals_buf.data()
        );
        if (std::isnan(fitness)) continue;

        double log_int_prob_new = 0.0;
        if (cfg.bias_ints) {
            log_int_prob_new = sum_log_int_prob(
                sc.proposed_ints.data(), cfg.n_ints, kde
            );
            if (log_int_prob_new == -std::numeric_limits<double>::infinity()) {
                continue;
            }
        }

        bool accept;
        if (first) {
            accept = true;
        } else if (cfg.beta == 0.0) {
            accept = true;
        } else {
            double log_ratio = -cfg.beta * (fitness - old_fitness);
            if (cfg.bias_ints) {
                log_ratio += (log_int_prob_new - log_old_int_prob);
            }
            double log_u = std::log(uni(rng));
            accept = (log_ratio > log_u);
        }

        if (accept) {
            std::copy(sc.proposed_ints.begin(), sc.proposed_ints.end(),
                      sc.current_ints.begin());
            old_fitness = fitness;
            log_old_int_prob = log_int_prob_new;
            first = false;

            double* row = out_ints_double +
                          static_cast<std::size_t>(n_accepted) * cfg.n_ints;
            std::copy(sc.current_ints.begin(), sc.current_ints.end(), row);
            ++n_accepted;
            ++st.accepts;
        }

        if (st.proposals > 0 &&
            (st.proposals % cfg.n_report) == 0 && st.accepts > 0) {
            double ratio = static_cast<double>(st.proposals) /
                           static_cast<double>(st.accepts);
            if (ratio < cfg.low_acc_rate) {
                st.early_stopped = true;
                break;
            }
        }
    }

    st.n_returned = n_accepted;
    return st;
}

}  // namespace zprime::mh
