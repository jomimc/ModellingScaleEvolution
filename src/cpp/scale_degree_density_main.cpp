// scale_degree_density: IS-reweighted cumulative-degree histogram estimator.
//
// Input: a run directory produced by
//        src/tools/export_for_cpp_scale_degree_density.py.
//   <run-dir>/manifest.txt        manifest (key=value)
//   <run-dir>/fitness_table.npy      float32 (1, imax) — absent for log_m
//   <run-dir>/beta_grid.npy       float64 (n_beta,) — 1-element for bbest/log_m
//   <run-dir>/R_pool.npy          float64 (n, 2) — if sampler_R_source=empirical
//
// Output per batch:
//   n_beta=1 (bbest or M_only): batch_b{b:05d}_r{nrep}_s{n_scales}.npy
//                                float32, shape (1950,)
//   n_beta>1 (bgrid):            same filename, shape (n_beta, 1950)
//
// Cache semantics: append-only by default.  With --redo, batches are
// overwritten in place (writing from batch 0); existing files are NOT deleted.
//
// CLI:
//   scale_degree_density <run-dir> [--redo] [--n-batches N]

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <regex>
#include <string>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include "canonical_pmf.hpp"
#include "fitness.hpp"
#include "manifest.hpp"
#include "npy.hpp"
#include "sampler.hpp"
#include "scale_degree_density.hpp"

namespace fs = std::filesystem;
using zprime::scale_degree_density::N_BINS;

struct ExistingBatches {
    int count   = 0;
    int max_idx = -1;
};

static ExistingBatches scan_existing_batches(
    const fs::path& dir, int nrep, int n_scales
) {
    ExistingBatches r;
    if (!fs::exists(dir)) return r;
    std::string pat = "batch_b(\\d{5})_r" + std::to_string(nrep) +
                      "_s" + std::to_string(n_scales) + "\\.npy";
    std::regex re(pat);
    for (auto& e : fs::directory_iterator(dir)) {
        std::smatch sm;
        std::string name = e.path().filename().string();
        if (std::regex_match(name, sm, re)) {
            int b = std::stoi(sm[1]);
            if (b > r.max_idx) r.max_idx = b;
            ++r.count;
        }
    }
    return r;
}

static std::string batch_filename(int b, int nrep, int n_scales) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "batch_b%05d_r%d_s%d.npy", b, nrep, n_scales);
    return std::string(buf);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr
            << "usage: scale_degree_density <run-dir> [--redo] [--n-batches N]\n"
            << "\n"
            << "  Ensures at least N batches exist in <run-dir>,\n"
            << "  computing missing ones (append-only unless --redo).\n"
            << "  N defaults to the manifest's `n_batches` value.\n"
            << "  --redo starts from batch 0, overwriting in place\n"
            << "         (existing batch files are overwritten, not deleted).\n";
        return 1;
    }

    fs::path dir = argv[1];
    bool redo = false;
    int n_batches_override = -1;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--redo") {
            redo = true;
        } else if (a == "--n-batches") {
            if (i + 1 >= argc) {
                std::cerr << "error: --n-batches requires a value\n";
                return 1;
            }
            n_batches_override = std::stoi(argv[++i]);
            if (n_batches_override < 1) {
                std::cerr << "error: --n-batches must be >= 1\n";
                return 1;
            }
        } else {
            std::cerr << "unknown flag: " << a << "\n";
            return 1;
        }
    }

    if (!fs::is_directory(dir)) {
        std::cerr << "error: run dir not found: " << dir << "\n";
        return 1;
    }

    using zprime::Manifest;
    using zprime::npy::read;
    using zprime::npy::write;

    Manifest m = zprime::load_manifest(dir / "manifest.txt");
    const bool is_log_m  = (m.integrand_kind == "log_m");
    const bool is_log_is = (m.integrand_kind == "log_is");

    std::cerr << "[scale_degree_density] " << m.model_name
              << "  n_ints=" << m.n_ints
              << "  nrep=" << m.nrep
              << "  n_scales=" << m.n_scales
              << "  n_batches=" << m.n_batches
              << "  n_beta=" << m.n_beta
              << "  integrand=" << m.integrand_kind
#ifdef _OPENMP
              << "  threads=" << omp_get_max_threads()
#else
              << "  threads=1 (no OpenMP)"
#endif
              << "\n";

    // --- Load fitness table (skipped for log_m and log_is) ----------------
    std::vector<float> fitness_table;
    if (!is_log_m && !is_log_is) {
        fs::path fitness_path = (dir / m.fitness_table_path).lexically_normal();
        auto fitness_arr = read<float>(fitness_path);
        if (fitness_arr.shape.size() != 2 ||
            fitness_arr.shape[0] != static_cast<size_t>(m.n_params_flat) ||
            fitness_arr.shape[1] != static_cast<size_t>(m.imax)) {
            std::cerr << "error: fitness_table shape mismatch (got "
                      << fitness_arr.shape[0] << "x" << fitness_arr.shape[1]
                      << ", expected " << m.n_params_flat << "x" << m.imax
                      << ") at " << fitness_path << "\n";
            return 2;
        }
        fitness_table = std::move(fitness_arr.data);
    }

    // --- Load beta grid (always present; dummy [0.0] for log_m) --------
    std::vector<double> beta_grid;
    {
        fs::path beta_path = (dir / m.beta_grid_path).lexically_normal();
        auto beta_arr = read<double>(beta_path);
        if (beta_arr.numel() != static_cast<size_t>(m.n_beta)) {
            std::cerr << "error: beta_grid size mismatch at " << beta_path << "\n";
            return 2;
        }
        beta_grid = std::move(beta_arr.data);
    }

    // --- Build sampler closure -----------------------------------------
    using zprime::sampler::DiscreteTable;
    using zprime::sampler::uniform_simplex_constrained;

    if (m.sampler != "uniform_simplex_constrained") {
        std::cerr << "error: scale_degree_density only supports "
                     "uniform_simplex_constrained, got: "
                  << m.sampler << "\n";
        return 2;
    }

    DiscreteTable R_pool;
    bool have_R_pool = false;
    if (m.sampler_R_source == "empirical") {
        fs::path r_pool_path = (dir / m.R_pool_path).lexically_normal();
        auto a = read<double>(r_pool_path);
        if (a.shape.size() != 2 || a.shape[1] != 2) {
            std::cerr << "error: R_pool must be (n, 2) at " << r_pool_path << "\n";
            return 2;
        }
        R_pool = zprime::sampler::build_table(a.data.data(), a.shape[0]);
        have_R_pool = true;
    } else if (m.sampler_R_source != "fixed_1200") {
        std::cerr << "error: unknown sampler_R_source: "
                  << m.sampler_R_source << "\n";
        return 2;
    }

    auto sampler_fn = [&](std::mt19937_64& rng, int32_t* out) {
        const DiscreteTable* pool = have_R_pool ? &R_pool : nullptr;
        int R_fixed = have_R_pool ? 0 : 1200;
        uniform_simplex_constrained(R_fixed, pool, m.n_ints, m.n_scales, rng, out);
    };

    // --- Decide which batches to compute --------------------------------
    int K_target = (n_batches_override >= 0) ? n_batches_override : m.n_batches;
    int start_b, n_to_compute;
    if (redo) {
        // Overwrite in place: start from batch 0, write K_target batches.
        // npy::write overwrites existing files; nothing is deleted.
        start_b      = 0;
        n_to_compute = K_target;
        std::cerr << "[scale_degree_density] --redo: writing "
                  << K_target << " batches (overwriting in place)\n";
    } else {
        ExistingBatches ex = scan_existing_batches(dir, m.nrep, m.n_scales);
        n_to_compute = std::max(0, K_target - ex.count);
        start_b      = ex.max_idx + 1;
        if (n_to_compute == 0) {
            std::cerr << "[scale_degree_density] target " << K_target
                      << " batches already exist (" << ex.count
                      << " found); nothing to do.\n";
            return 0;
        }
        std::cerr << "[scale_degree_density] target=" << K_target
                  << "  existing=" << ex.count
                  << "  computing " << n_to_compute << " new batches "
                  << "(indices " << start_b << ".."
                  << (start_b + n_to_compute - 1) << ")\n";
    }

    // --- Loop over batches --------------------------------------------
    // n_beta=1 (bbest or M_only) → 1-D output (N_BINS,).
    // n_beta>1 (bgrid)           → 2-D output (n_beta, N_BINS).
    const bool write_1d = (m.n_beta == 1);

    for (int b = start_b; b < start_b + n_to_compute; ++b) {
        auto t0 = std::chrono::steady_clock::now();

        std::vector<double> hist_d;
        zprime::scale_degree_density::compute_one_batch_scale_degree_density(
            b, m, fitness_table, beta_grid, sampler_fn, hist_d
        );

        // Cast to float32.
        std::vector<float> hist_f(hist_d.size());
        for (size_t i = 0; i < hist_d.size(); ++i) {
            hist_f[i] = static_cast<float>(hist_d[i]);
        }

        std::vector<size_t> shape;
        if (write_1d) {
            shape = {static_cast<size_t>(N_BINS)};
        } else {
            shape = {static_cast<size_t>(m.n_beta),
                     static_cast<size_t>(N_BINS)};
        }

        fs::path path = dir / batch_filename(b, m.nrep, m.n_scales);
        fs::path tmp  = path; tmp += ".tmp";
        write(tmp, hist_f.data(), shape);
        fs::rename(tmp, path);

        auto t1 = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(t1 - t0).count();
        std::cerr << "[scale_degree_density]   batch " << b
                  << "  " << secs << " s\n";
    }
    return 0;
}
