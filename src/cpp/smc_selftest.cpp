// Standalone validation harness for smc.hpp (NOT a production binary).
//
// Runs `n_batches` annealed-SMC chains over a β grid loaded from disk, pools
// the population at the FINAL β index across batches, and writes it as int16.
// A python driver exports the inputs, runs this, and compares the pooled
// distribution to `run_annealed_sir` for the same cell (gate 5, distributional).
//
//   smc_selftest <dir> n_ints n_scales oversample sweeps dx_max kind \
//                R_fixed sigma L I0 alg fitness_sign n_batches
//
//   dir/score_row.npy  (imax,)   float32
//   dir/beta_grid.npy  (n_beta,) float64   (ascending, already the kept grid)
//   kind: 0=H_only 1=H_IS 2=MH_simplex ;  alg: 0=first 1=circular
// Output: dir/cpp_pops.npy  (M, n_ints) int16  (early-stop OFF here).

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "npy.hpp"
#include "smc.hpp"

int main(int argc, char** argv) {
    if (argc != 15) {
        std::cerr << "usage: smc_selftest <dir> n_ints n_scales oversample "
                     "sweeps dx_max kind R_fixed sigma L I0 alg fitness_sign "
                     "n_batches\n";
        return 2;
    }
    std::filesystem::path dir = argv[1];
    int n_ints       = std::atoi(argv[2]);
    int n_scales     = std::atoi(argv[3]);
    int oversample   = std::atoi(argv[4]);
    int sweeps       = std::atoi(argv[5]);
    int dx_max       = std::atoi(argv[6]);
    int kind_i       = std::atoi(argv[7]);
    int R_fixed      = std::atoi(argv[8]);
    double sigma     = std::atof(argv[9]);
    double L         = std::atof(argv[10]);
    double I0        = std::atof(argv[11]);
    int alg_i        = std::atoi(argv[12]);
    double fitness_sign = std::atof(argv[13]);
    int n_batches    = std::atoi(argv[14]);

    auto score = zprime::npy::read<float>(dir / "score_row.npy");
    auto betas = zprime::npy::read<double>(dir / "beta_grid.npy");
    const int imax   = static_cast<int>(score.shape[0]);
    const int n_beta = static_cast<int>(betas.shape[0]);

    zprime::smc::CellSpec cs;
    cs.R_fixed   = R_fixed;
    cs.R_pool    = nullptr;            // Theory / fixed-R cells only in the selftest
    cs.n_ints    = n_ints;
    cs.score_row = score.data.data();
    cs.imax      = imax;
    cs.alg       = (alg_i == 1) ? zprime::fitness::IntervalAlg::Circular
                                : zprime::fitness::IntervalAlg::First;
    cs.fitness_sign = fitness_sign;
    cs.kind      = static_cast<zprime::smc::Kind>(kind_i);
    cs.is_sigma  = sigma;
    cs.is_L      = L;
    std::unique_ptr<zprime::m_factor::Table> mtab;
    if (cs.kind == zprime::smc::Kind::MHSimplex) {
        mtab = std::make_unique<zprime::m_factor::Table>(sigma, L, I0, 1, 900);
        cs.m_table = mtab.get();
    }
    cs.n_scales       = n_scales;
    cs.sir_oversample = oversample;
    cs.n_move_sweeps  = sweeps;
    cs.move_dx_max    = dx_max;
    cs.early_stop     = false;         // always reach the final β for comparison

    std::vector<std::int16_t> pooled;  // (M * n_ints)
    int pooled_rows = 0;
    double sum_ess = 0, sum_acc = 0; int sum_distinct = 0, reached = 0;

    std::random_device rd;
    for (int b = 0; b < n_batches; ++b) {
        std::mt19937_64 rng(rd());
        zprime::smc::ChainScratch sc;
        const int final_bi = n_beta - 1;
        int stopped = zprime::smc::run_chain(
            cs, betas.data.data(), n_beta, rng, sc,
            [&](int bi, const std::int32_t* ints, double ess,
                int distinct, double accept) {
                if (bi != final_bi || ints == nullptr) return;
                for (int k = 0; k < n_scales * n_ints; ++k)
                    pooled.push_back(static_cast<std::int16_t>(ints[k]));
                pooled_rows += n_scales;
                sum_ess += ess; sum_acc += accept; sum_distinct += distinct;
                ++reached;
            });
        (void)stopped;
    }

    if (reached > 0) {
        std::cerr << "[smc_selftest] batches reached final β: " << reached
                  << "/" << n_batches
                  << "  mean ess=" << (sum_ess / reached)
                  << "  distinct=" << (sum_distinct / reached)
                  << "  accept=" << (sum_acc / reached) << "\n";
    }
    std::vector<std::size_t> shape = {
        static_cast<std::size_t>(pooled_rows), static_cast<std::size_t>(n_ints)
    };
    zprime::npy::write(dir / "cpp_pops.npy", pooled, shape);
    return 0;
}
