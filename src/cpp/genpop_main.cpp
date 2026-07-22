// genpop: C++ port of src/genpop.py::sweep_jsd for one cell.
//
// Input: a run directory produced by src/tools/export_for_cpp_genpop.py.
//   <run-dir>/manifest.txt                       (genpop schema)
//   <run-dir>/<score_row_path>                   (imax,)         float32
//   <run-dir>/<beta_grid_genpop_path>            (n_beta,)       float64
//   <run-dir>/<step_kde_path>                    (n, 2)          float64   [MH bias_ints]
//   <run-dir>/<R_pool_path>                      (n, 2)          float64   [SIR empirical]
//   <run-dir>/<empirical_kde_path__{st}>         (2, n_grid)     float64   [per matching ScaleType]
//
// Output (written into the same run-dir):
//   genpop_jsd.npy                shape (n_st_matching, n_beta, 2) float32
//                                 last axis: (mean_over_reps, std_over_reps)
//   genpop_save__b{idx:02d}.npy   shape (nrep, n_scales, n_ints) float32
//                                 only when save_populations=1
//
// CLI:
//   genpop <run-dir> [--redo]
//
// Threading via OMP_NUM_THREADS.  Layout:
//   - SIR cells: parallel for over reps (each rep draws its own pool;
//     β-loop within a rep is sequential and shares the pool).
//   - MH cells: parallel for over (β × rep) with schedule(dynamic, 1).

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include "fitness.hpp"
#include "genpop_manifest.hpp"
#include "jsd.hpp"
#include "kde.hpp"
#include "manifest.hpp"   // for zprime::_detail helpers reused by parsers
#include "mh_chain.hpp"
#include "npy.hpp"
#include "sampler.hpp"
#include "sir.hpp"

namespace fs = std::filesystem;
using zprime::npy::read;
using zprime::npy::write;
using zprime::genpop::GenpopManifest;
using zprime::genpop::load_manifest;

namespace {

struct EmpiricalKde {
    std::vector<double> X;     // length n_grid
    std::vector<double> Y;     // length n_grid (density)
};

EmpiricalKde load_empirical_kde(const fs::path& path) {
    auto a = read<double>(path);
    if (a.shape.size() != 2 || a.shape[0] != 2) {
        throw std::runtime_error(
            "empirical KDE file " + path.string() +
            " must be (2, n_grid); got shape "
            "(" + std::to_string(a.shape[0]) + ", " +
            std::to_string(a.shape.size() > 1 ? a.shape[1] : 0) + ")"
        );
    }
    EmpiricalKde k;
    std::size_t n = a.shape[1];
    k.X.assign(a.data.begin(),         a.data.begin() + n);
    k.Y.assign(a.data.begin() + n,     a.data.begin() + 2 * n);
    return k;
}

constexpr double KDE_BW_FACTOR = 0.05;

// Per-thread scratch for KDE + JSD evaluation.
struct PostScratch {
    std::vector<double> cumsum;      // n_scales * n_ints
    std::vector<double> Ypop;        // n_grid (KDE evaluated at Xref)
};

// Given a population (int32 or double), evaluate the cumsum-KDE at each
// matching ScaleType's grid and compute JSD against that ScaleType's
// empirical density.  Out vector is sized to `kdes.size()`.
template <typename T>
void compute_jsd_for_pop(
    const T* pop, int n_scales, int n_ints,
    const std::vector<EmpiricalKde>& kdes,
    PostScratch& sc,
    std::vector<double>& jsd_out
) {
    jsd_out.assign(kdes.size(), std::nan(""));
    if (n_scales < 2 || n_ints <= 0 || pop == nullptr) return;

    sc.cumsum.assign(static_cast<std::size_t>(n_scales) * n_ints, 0.0);
    for (int s = 0; s < n_scales; ++s) {
        double acc = 0.0;
        for (int i = 0; i < n_ints; ++i) {
            acc += static_cast<double>(pop[s * n_ints + i]);
            sc.cumsum[static_cast<std::size_t>(s) * n_ints + i] = acc;
        }
    }
    const std::size_t n_data = sc.cumsum.size();
    double h = zprime::kde::scipy_bandwidth(
        sc.cumsum.data(), n_data, KDE_BW_FACTOR
    );

    for (std::size_t k = 0; k < kdes.size(); ++k) {
        const auto& E = kdes[k];
        sc.Ypop.assign(E.Y.size(), 0.0);
        zprime::kde::evaluate(
            sc.cumsum.data(), n_data,
            E.X.data(), E.X.size(),
            h, sc.Ypop.data()
        );
        jsd_out[k] = zprime::jsd::distance(
            E.Y.data(), sc.Ypop.data(), E.Y.size()
        );
    }
}

// Deterministic per-cell seed mixing, combined with rep_idx.
uint64_t derive_cell_seed(const std::string& fitness_name,
                          const std::string& params_str,
                          const std::string& hypothesis,
                          int n_ints) {
    auto h64 = [](const std::string& s) {
        uint64_t h = 1469598103934665603ULL;  // FNV-1a offset
        for (char c : s) {
            h ^= static_cast<unsigned char>(c);
            h *= 1099511628211ULL;
        }
        return h;
    };
    uint64_t h = h64(fitness_name);
    h ^= h64(params_str) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= h64(hypothesis) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= static_cast<uint64_t>(n_ints) * 0x9e3779b97f4a7c15ULL;
    return h;
}
uint64_t mix_rep_seed(uint64_t cell_seed, int rep_idx) {
    uint64_t z = cell_seed ^ (static_cast<uint64_t>(rep_idx) * 0xbf58476d1ce4e5b9ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Build the population save filename.
std::string population_filename(int beta_idx) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "genpop_save__b%02d.npy", beta_idx);
    return std::string(buf);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr <<
            "usage: genpop <run-dir> [--redo]\n"
            "\n"
            "  Runs one (fitness × params × hypothesis × n_ints) cell of\n"
            "  genpop_jsd.  Writes genpop_jsd.npy and (if save_populations=1)\n"
            "  genpop_save__b{idx:02d}.npy alongside the manifest.\n";
        return 1;
    }
    fs::path dir = argv[1];
    bool redo = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--redo") { redo = true; }
        else { std::cerr << "unknown flag: " << a << "\n"; return 1; }
    }
    if (!fs::is_directory(dir)) {
        std::cerr << "error: run dir not found: " << dir << "\n";
        return 1;
    }

    GenpopManifest m = load_manifest(dir / "manifest.txt");

    std::cerr << "[genpop] " << m.fitness_name << " " << m.params_str
              << " × " << m.hypothesis
              << "  chain=" << m.chain_kind
              << "  n_ints=" << m.n_ints
              << "  nrep=" << m.nrep
              << "  n_scales=" << m.n_scales
              << "  n_beta=" << m.n_beta
#ifdef _OPENMP
              << "  threads=" << omp_get_max_threads()
#else
              << "  threads=1 (no OpenMP)"
#endif
              << "\n";

    // Already-done check.
    fs::path jsd_out_path = dir / "genpop_jsd.npy";
    if (fs::exists(jsd_out_path) && !redo) {
        std::cerr << "[genpop] " << jsd_out_path.filename().string()
                  << " exists; pass --redo to recompute.\n";
        return 0;
    }

    // --- Load shared inputs --------------------------------------------
    auto score_arr = read<float>((dir / m.score_row_path).lexically_normal());
    if (score_arr.shape.size() != 1 ||
        score_arr.shape[0] != static_cast<std::size_t>(m.imax)) {
        std::cerr << "error: score_row shape mismatch (got 1D, len "
                  << score_arr.numel() << "; expected " << m.imax << ")\n";
        return 2;
    }
    const float* score_row = score_arr.data.data();

    auto beta_arr = read<double>(
        (dir / m.beta_grid_genpop_path).lexically_normal()
    );
    if (beta_arr.numel() != static_cast<std::size_t>(m.n_beta)) {
        std::cerr << "error: beta_grid_genpop shape mismatch\n";
        return 2;
    }
    std::vector<double> beta_grid = std::move(beta_arr.data);

    // Empirical KDE per matching ScaleType, in the same order.
    std::vector<EmpiricalKde> empirical;
    empirical.reserve(m.matching_scale_types.size());
    for (const auto& st : m.matching_scale_types) {
        fs::path p = dir / m.empirical_kde_paths.at(st);
        empirical.push_back(load_empirical_kde(p.lexically_normal()));
    }

    const zprime::fitness::IntervalAlg alg =
        zprime::fitness::parse_interval_alg(m.interval_alg);

    // Chain-kind-specific setup.
    zprime::mh::StepKde step_kde;            // MH bias_ints
    zprime::sampler::DiscreteTable R_pool;   // SIR empirical R
    bool have_R_pool = false;

    if (m.chain_kind == "mh") {
        if (m.bias_ints) {
            if (m.step_kde_path.empty()) {
                std::cerr << "error: MH bias_ints requires step_kde_path\n";
                return 2;
            }
            auto a = read<double>((dir / m.step_kde_path).lexically_normal());
            if (a.shape.size() != 2 || a.shape[1] != 2) {
                std::cerr << "error: step_kde must be (n, 2)\n";
                return 2;
            }
            step_kde.build(a.data.data(), a.shape[0], m.imax);
        }
    } else {  // sir
        if (m.R_source == "empirical") {
            if (m.R_pool_path.empty()) {
                std::cerr << "error: SIR R_source=empirical requires R_pool_path\n";
                return 2;
            }
            auto a = read<double>((dir / m.R_pool_path).lexically_normal());
            if (a.shape.size() != 2 || a.shape[1] != 2) {
                std::cerr << "error: R_pool must be (n, 2)\n";
                return 2;
            }
            R_pool = zprime::sampler::build_table(a.data.data(), a.shape[0]);
            have_R_pool = true;
        } else if (m.R_source != "fixed_1200") {
            std::cerr << "error: unknown R_source: " << m.R_source << "\n";
            return 2;
        }
    }

    // --- JSD accumulator: (n_st, n_beta, nrep) -------------------------
    const std::size_t n_st = m.matching_scale_types.size();
    const std::size_t jsd_stride_b = static_cast<std::size_t>(m.n_beta) * m.nrep;
    std::vector<double> jsd_per_rep(n_st * jsd_stride_b, std::nan(""));
    auto jsd_at = [&](std::size_t st, int bi, int rep) -> double& {
        return jsd_per_rep[st * jsd_stride_b +
                           static_cast<std::size_t>(bi) * m.nrep + rep];
    };

    // --- Population save: per-(β, rep) buffers, streamed to disk -------
    // Mirrors Python's `pops_pending` dict in sweep_jsd: allocate per β
    // on first rep, write file + free when all reps for that β complete.
    struct BetaBuf {
        std::vector<float> data;   // (nrep * n_scales * n_ints) float32
        int filled = 0;
        std::mutex mu;
    };
    // std::mutex is not move-constructible, so wrap each BetaBuf in
    // unique_ptr to keep the per-β vector growable / addressable.
    std::vector<std::unique_ptr<BetaBuf>> beta_bufs;
    if (m.save_populations) {
        beta_bufs.reserve(m.n_beta);
        std::size_t per = static_cast<std::size_t>(m.nrep) * m.n_scales * m.n_ints;
        for (int i = 0; i < m.n_beta; ++i) {
            beta_bufs.push_back(std::make_unique<BetaBuf>());
            beta_bufs.back()->data.assign(per, std::nanf(""));
        }
    }

    auto write_population = [&](int bi) {
        std::vector<std::size_t> shape = {
            static_cast<std::size_t>(m.nrep),
            static_cast<std::size_t>(m.n_scales),
            static_cast<std::size_t>(m.n_ints),
        };
        fs::path path = dir / population_filename(bi);
        fs::path tmp  = path; tmp += ".tmp";
        write(tmp, beta_bufs[bi]->data.data(), shape);
        fs::rename(tmp, path);
        beta_bufs[bi]->data.clear();
        beta_bufs[bi]->data.shrink_to_fit();
        std::cerr << "[genpop] wrote " << path.filename().string()
                  << " (" << shape[0] << ", " << shape[1] << ", "
                  << shape[2] << ")\n";
    };

    auto record_population = [&](int bi, int rep,
                                 const auto* pop, int n_scales, int n_ints) {
        if (!m.save_populations) return;
        std::size_t base = static_cast<std::size_t>(rep) * n_scales * n_ints;
        bool full = false;
        {
            std::lock_guard<std::mutex> lk(beta_bufs[bi]->mu);
            if (pop != nullptr) {
                for (std::size_t i = 0;
                     i < static_cast<std::size_t>(n_scales) * n_ints; ++i) {
                    beta_bufs[bi]->data[base + i] =
                        static_cast<float>(pop[i]);
                }
            }
            beta_bufs[bi]->filled += 1;
            if (beta_bufs[bi]->filled == m.nrep) full = true;
        }
        if (full) write_population(bi);
    };

    uint64_t cell_seed = derive_cell_seed(
        m.fitness_name, m.params_str, m.hypothesis, m.n_ints
    );

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> low_ess_count{0};

    if (m.chain_kind == "sir") {
        // SIR: parallel over reps; β-loop sequential within a rep
        // (shares the pool).
#pragma omp parallel
        {
            std::mt19937_64 rng;
            PostScratch ps;
            zprime::sir::RepScratch ss;
            std::vector<double> jsd_buf(n_st);

            // Sampler closure (captures step_kde / R_pool via reference).
            auto sampler_fn = [&](std::mt19937_64& r, std::int32_t* out) {
                const zprime::sampler::DiscreteTable* pool =
                    have_R_pool ? &R_pool : nullptr;
                int R_fixed = have_R_pool ? 0 : m.octave_cents;
                zprime::sampler::uniform_simplex_constrained(
                    R_fixed, pool,
                    m.n_ints, m.sir_oversample * m.n_scales,
                    r, out
                );
            };

#pragma omp for schedule(static)
            for (int rep = 0; rep < m.nrep; ++rep) {
                rng.seed(mix_rep_seed(cell_seed, rep));

                zprime::sir::run_one_rep(
                    sampler_fn, score_row, m.imax,
                    m.n_ints, m.n_scales, m.sir_oversample,
                    beta_grid.data(), m.n_beta,
                    alg, m.fitness_sign,
                    rng, ss,
                    [&](int bi, const std::int32_t* ints, double ess) {
                        compute_jsd_for_pop<std::int32_t>(
                            ints, ints ? m.n_scales : 0, m.n_ints,
                            empirical, ps, jsd_buf
                        );
                        for (std::size_t st = 0; st < n_st; ++st) {
                            jsd_at(st, bi, rep) = jsd_buf[st];
                        }
                        if (ess > 0.0 && ess < 50.0) {
                            low_ess_count.fetch_add(1);
                        }
                        record_population(bi, rep, ints,
                                          ints ? m.n_scales : 0, m.n_ints);
                    }
                );
            }
        }
    } else {  // mh
        // MH: parallel over (β × rep).  Build job list, dynamic schedule.
        zprime::mh::ChainConfig cfg;
        cfg.n_ints     = m.n_ints;
        cfg.n_scales   = m.n_scales;
        cfg.octave     = m.octave;
        cfg.bias_ints  = m.bias_ints;
        cfg.interval_alg = alg;
        cfg.fitness_sign  = m.fitness_sign;
        cfg.imax       = m.imax;

        const int total = m.n_beta * m.nrep;

#pragma omp parallel
        {
            std::mt19937_64 rng;
            zprime::mh::ChainScratch cs;
            PostScratch ps;
            std::vector<double> pop_double(
                static_cast<std::size_t>(m.n_scales) * m.n_ints
            );
            std::vector<double> jsd_buf(n_st);
            zprime::mh::ChainConfig local_cfg = cfg;

#pragma omp for schedule(dynamic, 1)
            for (int idx = 0; idx < total; ++idx) {
                int bi  = idx / m.nrep;
                int rep = idx % m.nrep;
                local_cfg.beta = beta_grid[bi];

                uint64_t s = mix_rep_seed(
                    cell_seed ^ (static_cast<uint64_t>(bi + 1) * 0x9e3779b97f4a7c15ULL),
                    rep
                );
                rng.seed(s);

                zprime::mh::ChainStats st = zprime::mh::run_one_chain(
                    local_cfg, step_kde, score_row, rng, cs, pop_double.data()
                );

                int n_valid = st.n_returned;
                if (n_valid < 2) {
                    for (std::size_t k = 0; k < n_st; ++k) {
                        jsd_at(k, bi, rep) = std::nan("");
                    }
                } else {
                    compute_jsd_for_pop<double>(
                        pop_double.data(), n_valid, m.n_ints,
                        empirical, ps, jsd_buf
                    );
                    for (std::size_t k = 0; k < n_st; ++k) {
                        jsd_at(k, bi, rep) = jsd_buf[k];
                    }
                }
                record_population(bi, rep,
                                  pop_double.data(), n_valid, m.n_ints);
            }
        }
    }

    // --- Aggregate over reps -> (n_st, n_beta, 2) ----------------------
    std::vector<float> jsd_out(n_st * m.n_beta * 2, std::nanf(""));
    for (std::size_t st = 0; st < n_st; ++st) {
        for (int bi = 0; bi < m.n_beta; ++bi) {
            double s1 = 0.0, s2 = 0.0;
            int n_val = 0;
            for (int rep = 0; rep < m.nrep; ++rep) {
                double v = jsd_at(st, bi, rep);
                if (!std::isfinite(v)) continue;
                s1 += v;
                s2 += v * v;
                ++n_val;
            }
            float mean_v = std::nanf(""), std_v = std::nanf("");
            if (n_val > 0) {
                double mean = s1 / n_val;
                double var  = s2 / n_val - mean * mean;
                if (var < 0.0) var = 0.0;
                mean_v = static_cast<float>(mean);
                std_v  = static_cast<float>(std::sqrt(var));
            }
            std::size_t base = (st * m.n_beta + bi) * 2;
            jsd_out[base + 0] = mean_v;
            jsd_out[base + 1] = std_v;
        }
    }

    std::vector<std::size_t> shape = {
        n_st, static_cast<std::size_t>(m.n_beta), 2
    };
    fs::path tmp = jsd_out_path; tmp += ".tmp";
    write(tmp, jsd_out.data(), shape);
    fs::rename(tmp, jsd_out_path);

    // Sanity: flush any β whose nrep buffer never completed (shouldn't
    // happen, but mirrors Python's warning).
    if (m.save_populations) {
        for (int bi = 0; bi < m.n_beta; ++bi) {
            std::lock_guard<std::mutex> lk(beta_bufs[bi]->mu);
            if (beta_bufs[bi]->filled > 0 &&
                beta_bufs[bi]->filled < m.nrep &&
                !beta_bufs[bi]->data.empty()) {
                std::cerr << "[genpop] WARN β_idx=" << bi
                          << " only " << beta_bufs[bi]->filled
                          << "/" << m.nrep
                          << " reps; population not written.\n";
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cerr << "[genpop] done in " << secs << " s; "
              << "wrote " << jsd_out_path.filename().string()
              << " shape=(" << shape[0] << ", " << shape[1] << ", "
              << shape[2] << ")";
    if (low_ess_count.load() > 0) {
        std::cerr << "  (low-ESS chains: " << low_ess_count.load() << ")";
    }
    std::cerr << "\n";
    return 0;
}
