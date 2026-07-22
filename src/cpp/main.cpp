// zprime: brute-force C++ MC estimator for log Z'(β, params).
//
// Input: a run directory produced by src/tools/export_for_cpp.py.
//   <run-dir>/manifest.txt        manifest (key=value)
//   <run-dir>/fitness_table.npy      normalised fitness table, float32
//   <run-dir>/beta_grid.npy       β grid, float64
//   <run-dir>/R_pool.npy          (uniform_simplex_constrained empirical)
//
// The canonical Melody PMF (used by MH cells via the
// canonical_step{,_octave} samplers) is built in-process from the
// (sigma, L, I0) params in the manifest — no PMF sidecar file.
//
// Output: batch_b{b:05d}_r{nrep}_s{n_scales}.npy alongside the inputs.
// Cache is append-only: existing batches are kept; new batches are
// appended until manifest.n_batches total are present.
//
// CLI:
//   zprime <run-dir> [--redo]
//
// Threading is controlled by OMP_NUM_THREADS (default: all cores).

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <regex>
#include <string>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include "canonical_pmf.hpp"
#include "fitness.hpp"
#include "manifest.hpp"
#include "normalize.hpp"
#include "npy.hpp"
#include "sampler.hpp"

namespace fs = std::filesystem;

struct ExistingBatches {
    int count = 0;
    int max_idx = -1;
};

// Scan for files named batch_b{b:05d}_r{nrep}_s{n_scales}.npy; return
// both the count and the highest index.  Matches Python's
// `normalization._list_batches` semantics (filtered by current
// (nrep, n_scales)).
static ExistingBatches scan_existing_batches(
    const fs::path& dir, int nrep, int n_scales
) {
    ExistingBatches r;
    if (!fs::exists(dir)) return r;
    std::string pat = "batch_b(\\d{5})_r" + std::to_string(nrep) +
                      "_s" + std::to_string(n_scales) + "\\.npy";
    std::regex re(pat);
    for (auto& e : fs::directory_iterator(dir)) {
        std::smatch m;
        std::string name = e.path().filename().string();
        if (std::regex_match(name, m, re)) {
            int b = std::stoi(m[1]);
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

static void remove_existing_batches(const fs::path& dir) {
    if (!fs::exists(dir)) return;
    std::regex re("batch_b\\d+_r\\d+_s\\d+\\.npy");
    int n = 0;
    for (auto& e : fs::directory_iterator(dir)) {
        if (std::regex_match(e.path().filename().string(), re)) {
            fs::remove(e.path());
            ++n;
        }
    }
    std::cerr << "[zprime] --redo: removed " << n << " existing batches\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: zprime <run-dir> [--redo] [--n-batches N]\n"
                  << "\n"
                  << "  Ensures at least N batches exist in <run-dir>,\n"
                  << "  computing the missing ones (append-only).\n"
                  << "  N defaults to the manifest's `n_batches` value.\n"
                  << "  --redo wipes existing batches first (destructive).\n";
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

    std::cerr << "[zprime] " << m.model_name
              << "  n_ints=" << m.n_ints
              << "  nrep=" << m.nrep
              << "  n_scales=" << m.n_scales
              << "  n_batches=" << m.n_batches
              << "  n_beta=" << m.n_beta
              << "  n_params=" << m.n_params_flat
#ifdef _OPENMP
              << "  threads=" << omp_get_max_threads()
#else
              << "  threads=1 (no OpenMP)"
#endif
              << "\n";

    fs::path fitness_table_full = (dir / m.fitness_table_path).lexically_normal();
    auto fitness_arr = read<float>(fitness_table_full);
    if (fitness_arr.shape.size() != 2 ||
        fitness_arr.shape[0] != static_cast<size_t>(m.n_params_flat) ||
        fitness_arr.shape[1] != static_cast<size_t>(m.imax)) {
        std::cerr << "error: fitness_table shape mismatch (got "
                  << fitness_arr.shape[0] << "x" << fitness_arr.shape[1]
                  << ", expected " << m.n_params_flat << "x" << m.imax
                  << ") at " << fitness_table_full << "\n";
        return 2;
    }
    fs::path beta_grid_full = (dir / m.beta_grid_path).lexically_normal();
    auto beta_arr = read<double>(beta_grid_full);
    if (beta_arr.numel() != static_cast<size_t>(m.n_beta)) {
        std::cerr << "error: beta_grid size mismatch at "
                  << beta_grid_full << "\n";
        return 2;
    }
    std::vector<double> beta_grid = std::move(beta_arr.data);

    // --- Build sampler closure based on manifest.sampler --------------
    using zprime::sampler::DiscreteTable;
    using zprime::sampler::canonical_step;
    using zprime::sampler::canonical_step_octave;
    using zprime::sampler::uniform_simplex_constrained;

    DiscreteTable canonical_pmf, R_pool;
    bool have_R_pool = false;
    if (m.sampler == "canonical_step" || m.sampler == "canonical_step_octave") {
        // Build the step-size PMF in-process from the canonical params
        // in the manifest.  No sidecar file — keeps the run dir minimal
        // and means a yaml refit instantly propagates.
        canonical_pmf = zprime::canonical_pmf::build_canonical_pmf(
            m.canonical_sigma, m.canonical_L, m.canonical_I0,
            m.canonical_x_min, m.canonical_x_max
        );
    } else if (m.sampler == "uniform_simplex_constrained") {
        if (m.sampler_R_source == "empirical") {
            fs::path r_pool_full = (dir / m.R_pool_path).lexically_normal();
            auto a = read<double>(r_pool_full);
            if (a.shape.size() != 2 || a.shape[1] != 2) {
                std::cerr << "error: R_pool must be (n, 2) at "
                          << r_pool_full << "\n";
                return 2;
            }
            R_pool = zprime::sampler::build_table(a.data.data(), a.shape[0]);
            have_R_pool = true;
        } else if (m.sampler_R_source != "fixed_1200") {
            std::cerr << "error: unknown sampler_R_source: "
                      << m.sampler_R_source << "\n";
            return 2;
        }
    } else {
        std::cerr << "error: unknown sampler: " << m.sampler << "\n";
        return 2;
    }

    auto sampler_fn = [&](std::mt19937_64& rng, int32_t* out) {
        if (m.sampler == "canonical_step") {
            canonical_step(canonical_pmf, m.n_ints, m.n_scales, rng, out);
        } else if (m.sampler == "canonical_step_octave") {
            canonical_step_octave(canonical_pmf, m.sampler_octave_cents,
                                  m.n_ints, m.n_scales, rng, out);
        } else if (m.sampler == "uniform_simplex_constrained") {
            const DiscreteTable* pool = have_R_pool ? &R_pool : nullptr;
            int R_fixed = have_R_pool ? 0 : 1200;
            uniform_simplex_constrained(
                R_fixed, pool,
                m.n_ints, m.n_scales, rng, out
            );
        }
    };

    // --- Decide which batches to compute ------------------------------
    if (redo) {
        remove_existing_batches(dir);
    }
    int K_target = (n_batches_override >= 0) ? n_batches_override : m.n_batches;
    ExistingBatches ex = scan_existing_batches(dir, m.nrep, m.n_scales);
    int n_to_compute = std::max(0, K_target - ex.count);
    int start_b = ex.max_idx + 1;       // start after the highest existing index
    int end_b = start_b + n_to_compute; // append-only: indices may have gaps
    if (n_to_compute == 0) {
        std::cerr << "[zprime] target " << K_target
                  << " batches already exist (" << ex.count << " found, "
                  << "max idx " << ex.max_idx << "); nothing to do.\n";
        return 0;
    }
    std::cerr << "[zprime] target=" << K_target
              << "  existing=" << ex.count
              << "  computing " << n_to_compute << " new batches "
              << "(indices " << start_b << ".." << (end_b - 1) << ")\n";

    // --- Move fitness table into a std::vector so normalize can use it ---
    std::vector<float> fitness_table = std::move(fitness_arr.data);

    // --- Loop over batches --------------------------------------------
    for (int b = start_b; b < end_b; ++b) {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<double> log_z;
        zprime::normalize::compute_one_batch(
            b, m, fitness_table, beta_grid, sampler_fn, log_z
        );

        // Cast to float32 to match Python's cache_dtype.
        std::vector<float> log_z32(log_z.size());
        for (size_t i = 0; i < log_z.size(); ++i) {
            log_z32[i] = static_cast<float>(log_z[i]);
        }
        std::vector<size_t> shape = {
            static_cast<size_t>(m.n_beta),
            static_cast<size_t>(m.n_params_flat),
        };
        fs::path path = dir / batch_filename(b, m.nrep, m.n_scales);
        // Atomic write: write to .tmp then rename.
        fs::path tmp = path; tmp += ".tmp";
        write(tmp, log_z32.data(), shape);
        fs::rename(tmp, path);

        auto t1 = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(t1 - t0).count();
        std::cerr << "[zprime]   batch " << b
                  << "  " << secs << " s\n";
    }
    return 0;
}
