// Production binary for the annealed-SMC population cache (genpop stage 7).
//
// Reads a key=value manifest + its .npy inputs, runs `n_batches` independent
// annealed-SMC chains (smc.hpp) starting at batch index `start_batch`, and
// writes per-batch int16 populations (the reached β prefix) + a small meta
// array.  The python backend (`cpp_backend.run_cpp_populations`) repackages
// these into the canonical `.npz` batch layout `pool_population` reads, so the
// on-disk genpop_pop cache is backend-identical.
//
//   population <manifest_path>
//
// Manifest keys (paths are relative to the manifest's directory):
//   n_ints n_scales n_batches start_batch oversample sweeps dx_max min_step
//   kind(H_only|H_IS|MH_simplex) R_fixed alg(first|circular) fitness_sign
//   is_sigma is_L m_I0 early_stop distinct_floor step_ess_floor
//   score_row_path beta_grid_path [R_pool_path]
//
// Outputs (per batch b): cppbatch_{b:05d}_pops.npy  (n_reached, N, n_ints) i2
//                        cppbatch_{b:05d}_meta.npy  (n_reached, 3) f8
//                                                   columns: ess, distinct, accept

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "manifest.hpp"   // zprime::_detail::strip
#include "npy.hpp"
#include "sampler.hpp"
#include "smc.hpp"

namespace fs = std::filesystem;

namespace {

std::unordered_map<std::string, std::string> parse_manifest(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open manifest: " + path.string());
    std::unordered_map<std::string, std::string> kv;
    std::string line;
    while (std::getline(in, line)) {
        std::string s = zprime::_detail::strip(line);
        if (s.empty() || s[0] == '#') continue;
        auto eq = s.find('=');
        if (eq == std::string::npos)
            throw std::runtime_error("malformed manifest line: " + line);
        kv[zprime::_detail::strip(s.substr(0, eq))] =
            zprime::_detail::strip(s.substr(eq + 1));
    }
    return kv;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: population <manifest_path>\n";
        return 2;
    }
    fs::path manifest_path = argv[1];
    fs::path dir = manifest_path.parent_path();
    auto kv = parse_manifest(manifest_path);

    auto req = [&](const std::string& k) -> const std::string& {
        auto it = kv.find(k);
        if (it == kv.end()) throw std::runtime_error("manifest missing key: " + k);
        return it->second;
    };
    auto opt = [&](const std::string& k, const std::string& d) {
        auto it = kv.find(k); return it == kv.end() ? d : it->second;
    };

    const int n_ints      = std::stoi(req("n_ints"));
    const int n_scales    = std::stoi(req("n_scales"));
    const int n_batches   = std::stoi(req("n_batches"));
    const int start_batch = std::stoi(opt("start_batch", "0"));

    zprime::smc::CellSpec cs;
    cs.n_ints         = n_ints;
    cs.n_scales       = n_scales;
    cs.sir_oversample = std::stoi(req("oversample"));
    cs.n_move_sweeps  = std::stoi(req("sweeps"));
    cs.move_dx_max    = std::stoi(req("dx_max"));
    cs.min_step       = std::stoi(opt("min_step", "1"));
    cs.kind           = zprime::smc::parse_kind(req("kind"));
    cs.R_fixed        = std::stoi(req("R_fixed"));
    cs.alg            = zprime::fitness::parse_interval_alg(req("alg"));
    cs.fitness_sign      = std::stod(req("fitness_sign"));
    cs.is_sigma       = std::stod(opt("is_sigma", "0"));
    cs.is_L           = std::stod(opt("is_L", "0"));
    cs.early_stop     = std::stoi(opt("early_stop", "1")) != 0;
    cs.distinct_floor = std::stoi(opt("distinct_floor", "20"));
    cs.step_ess_floor = std::stod(opt("step_ess_floor", "10"));

    // Inputs.
    auto score = zprime::npy::read<float>(dir / req("score_row_path"));
    auto betas = zprime::npy::read<double>(dir / req("beta_grid_path"));
    cs.score_row = score.data.data();
    cs.imax      = static_cast<int>(score.shape[0]);
    const int n_beta = static_cast<int>(betas.shape[0]);

    // Optional empirical-R pool (V/I); absent => fixed R.
    std::unique_ptr<zprime::sampler::DiscreteTable> R_table;
    std::vector<double> R_pairs;
    if (kv.count("R_pool_path") && !kv["R_pool_path"].empty()) {
        auto rp = zprime::npy::read<double>(dir / kv["R_pool_path"]);  // (n, 2)
        R_pairs = rp.data;
        std::size_t npairs = rp.shape[0];
        R_table = std::make_unique<zprime::sampler::DiscreteTable>(
            zprime::sampler::build_table(R_pairs.data(), npairs));
        cs.R_pool = R_table.get();
    }

    // M-factor table (MH_simplex only); canonical PMF grid is [1, 900).
    std::unique_ptr<zprime::m_factor::Table> m_table;
    if (cs.kind == zprime::smc::Kind::MHSimplex) {
        m_table = std::make_unique<zprime::m_factor::Table>(
            cs.is_sigma, cs.is_L, std::stod(req("m_I0")), 1, 900);
        cs.m_table = m_table.get();
    }

    // --- run batches (independent chains; parallel across batches) --------
    std::random_device rd;
    std::vector<unsigned long long> seeds(n_batches);
    for (int b = 0; b < n_batches; ++b)
        seeds[b] = (static_cast<unsigned long long>(rd()) << 32) ^ rd();

#pragma omp parallel for schedule(dynamic)
    for (int b = 0; b < n_batches; ++b) {
        std::mt19937_64 rng(seeds[b]);
        zprime::smc::ChainScratch sc;
        std::vector<std::int16_t> pops;       // (n_reached * N * n_ints)
        std::vector<double> meta;             // (n_reached * 3)
        int n_reached = 0;

        zprime::smc::run_chain(
            cs, betas.data.data(), n_beta, rng, sc,
            [&](int /*bi*/, const std::int32_t* ints, double ess,
                int distinct, double accept) {
                if (ints == nullptr) return;
                pops.reserve(pops.size() + static_cast<std::size_t>(n_scales) * n_ints);
                for (int k = 0; k < n_scales * n_ints; ++k)
                    pops.push_back(static_cast<std::int16_t>(ints[k]));
                meta.push_back(ess);
                meta.push_back(static_cast<double>(distinct));
                meta.push_back(accept);
                ++n_reached;
            });

        const int bid = start_batch + b;
        char name[64];
        std::snprintf(name, sizeof(name), "cppbatch_%05d_pops.npy", bid);
        std::vector<std::size_t> pshape = {
            static_cast<std::size_t>(n_reached),
            static_cast<std::size_t>(n_scales),
            static_cast<std::size_t>(n_ints)};
        zprime::npy::write(dir / name, pops, pshape);
        std::snprintf(name, sizeof(name), "cppbatch_%05d_meta.npy", bid);
        std::vector<std::size_t> mshape = {static_cast<std::size_t>(n_reached), 3};
        zprime::npy::write(dir / name, meta, mshape);
    }
    return 0;
}
