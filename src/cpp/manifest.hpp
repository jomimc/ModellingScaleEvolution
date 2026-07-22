// Manifest parser for zprime.
//
// The manifest is a flat `key=value` text file produced by
// `src/tools/export_for_cpp.py`.  Lines starting with `#` are comments.
// All values are strings; the caller interprets them (int/double/etc.).

#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace zprime {

namespace fs = std::filesystem;

struct Manifest {
    // Required keys (parsed eagerly in load_manifest).
    std::string model_name;
    int n_ints = 0;
    int nrep = 0;
    int n_scales = 0;
    int n_batches = 0;
    int imax = 0;
    int n_params_flat = 0;
    int n_beta = 0;
    std::vector<int> param_shape;
    std::string aggregator;
    std::string interval_alg;
    double fitness_sign = -1.0;
    std::string cache_dtype = "float32";

    // Sampler block.
    //   - canonical_step          : MH (non-octave) — steps drawn iid
    //                                from the canonical Melody PMF
    //                                evaluated on [1, 900) cents.
    //   - canonical_step_octave   : as above + largest-remainder
    //                                rescale of each row to sum to
    //                                `sampler_octave_cents`.
    //   - uniform_simplex_constrained : cut-points uniform on
    //                                {steps > 0, Σ = R}.  R is fixed
    //                                (R_source=fixed_1200) or drawn
    //                                per-row (R_source=empirical).
    std::string sampler;
    int sampler_octave_cents = 1200;           // for canonical_step_octave
    std::string sampler_R_source;              // for uniform_simplex_constrained
    int sampler_nmax = 20;
    std::string sampler_scale_type;

    // Canonical Melody PMF parameters (required for canonical_step{,_octave}).
    // Mirror models.yaml `melody.canonical.{sigma, L, I0}`.
    double canonical_sigma = 0.0;
    double canonical_L     = 0.0;
    double canonical_I0    = 0.0;
    // Integer-cent grid the PMF is evaluated on.  Defaults to the
    // canonical [1, 900) range; override via manifest if needed.
    int canonical_x_min = 1;
    int canonical_x_max = 900;                 // exclusive

    // Integrand selector.
    //   - "beta_fitness"           : log integrand(S) = -β · C(S)
    //                                  (MH, H_only).
    //   - "beta_fitness_plus_is"   : log integrand(S) = -β · C(S)
    //                                  + Σ_i log L_IS(S_i; σ, L)
    //                                  (H_IS).
    //   - "beta_fitness_plus_m"    : log integrand(S) = -β · C(S)
    //                                  + Σ_i log P_M(S_i; σ, L, I0)
    //                                  (MH_simplex).
    //   - "log_m"                   : log integrand(S) = Σ_i log P_M(S_i; σ, L, I0)
    //                                  (M_only step density; no β, no fitness).
    std::string integrand_kind = "beta_fitness";

    // Step histogram bin range [step_bin_min, step_bin_max] (inclusive).
    // Used by step_density; ignored by zprime.
    int step_bin_min = 1;
    int step_bin_max = 899;
    // IS likelihood factor parameters (required when
    // integrand_kind == "beta_fitness_plus_is").  σ shares the JND
    // scale with the canonical-PMF σ; L is the IS-factor exponent.
    double is_sigma = 0.0;
    double is_L     = 0.0;

    // Paths to input files, relative to the manifest's directory.
    std::string fitness_table_path = "fitness_table.npy";
    std::string beta_grid_path  = "beta_grid.npy";
    std::string R_pool_path     = "R_pool.npy";

    // Raw map (for diagnostics / future extension).
    std::unordered_map<std::string, std::string> raw;
};

namespace _detail {

inline std::string strip(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::string acc;
    for (char c : s) {
        if (c == ',') {
            if (!acc.empty()) out.push_back(std::stoi(acc));
            acc.clear();
        } else if (!std::isspace(static_cast<unsigned char>(c))) {
            acc += c;
        }
    }
    if (!acc.empty()) out.push_back(std::stoi(acc));
    return out;
}

}  // namespace _detail

inline Manifest load_manifest(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open manifest: " + path.string());

    Manifest m;
    std::string line;
    while (std::getline(in, line)) {
        std::string s = _detail::strip(line);
        if (s.empty() || s[0] == '#') continue;
        auto eq = s.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("malformed manifest line: " + line);
        }
        std::string key = _detail::strip(s.substr(0, eq));
        std::string val = _detail::strip(s.substr(eq + 1));
        m.raw[key] = val;
    }

    auto require = [&](const std::string& k) -> const std::string& {
        auto it = m.raw.find(k);
        if (it == m.raw.end()) {
            throw std::runtime_error("manifest missing required key: " + k);
        }
        return it->second;
    };
    auto optional = [&](const std::string& k, const std::string& def) -> std::string {
        auto it = m.raw.find(k);
        return (it == m.raw.end()) ? def : it->second;
    };

    m.model_name    = require("model_name");
    m.n_ints        = std::stoi(require("n_ints"));
    m.nrep          = std::stoi(require("nrep"));
    m.n_scales      = std::stoi(require("n_scales"));
    m.n_batches     = std::stoi(require("n_batches"));
    m.imax          = std::stoi(require("imax"));
    m.n_params_flat = std::stoi(require("n_params_flat"));
    m.n_beta        = std::stoi(require("n_beta"));
    m.param_shape   = _detail::parse_csv_ints(require("param_shape"));
    m.aggregator    = require("aggregator");
    m.interval_alg  = require("interval_alg");
    m.fitness_sign     = std::stod(require("fitness_sign"));
    m.cache_dtype   = optional("cache_dtype", "float32");

    m.sampler = require("sampler");
    m.sampler_octave_cents = std::stoi(optional("sampler_octave_cents", "1200"));
    m.sampler_R_source     = optional("sampler_R_source", "");
    m.sampler_nmax         = std::stoi(optional("sampler_nmax", "20"));
    m.sampler_scale_type   = optional("sampler_scale_type", "");

    // Canonical PMF params are required for the canonical_step* samplers.
    if (m.sampler == "canonical_step" || m.sampler == "canonical_step_octave") {
        m.canonical_sigma = std::stod(require("canonical_sigma"));
        m.canonical_L     = std::stod(require("canonical_L"));
        m.canonical_I0    = std::stod(require("canonical_I0"));
        m.canonical_x_min = std::stoi(optional("canonical_x_min", "1"));
        m.canonical_x_max = std::stoi(optional("canonical_x_max", "900"));
    }

    m.integrand_kind = optional("integrand_kind", "beta_fitness");
    if (m.integrand_kind == "beta_fitness_plus_is") {
        m.is_sigma = std::stod(require("is_sigma"));
        m.is_L     = std::stod(require("is_L"));
    } else if (m.integrand_kind == "beta_fitness_plus_m") {
        // Full canonical Melody PMF factor: IS·MC product, sum-normalised.
        // (σ, L, I0) from melody.canonical in models.yaml.
        m.canonical_sigma = std::stod(require("canonical_sigma"));
        m.canonical_L     = std::stod(require("canonical_L"));
        m.canonical_I0    = std::stod(require("canonical_I0"));
        m.canonical_x_min = std::stoi(optional("canonical_x_min", "1"));
        m.canonical_x_max = std::stoi(optional("canonical_x_max", "900"));
    } else if (m.integrand_kind == "log_m") {
        // M_only step density: no β, no fitness; just Σ log P_M per scale.
        m.canonical_sigma = std::stod(require("canonical_sigma"));
        m.canonical_L     = std::stod(require("canonical_L"));
        m.canonical_I0    = std::stod(require("canonical_I0"));
        m.canonical_x_min = std::stoi(optional("canonical_x_min", "1"));
        m.canonical_x_max = std::stoi(optional("canonical_x_max", "900"));
    } else if (m.integrand_kind == "log_is") {
        // IS_only step density: no β, no fitness; just Σ log L_IS per scale.
        m.is_sigma = std::stod(require("is_sigma"));
        m.is_L     = std::stod(require("is_L"));
    } else if (m.integrand_kind != "beta_fitness") {
        throw std::runtime_error(
            "unknown integrand_kind: " + m.integrand_kind
        );
    }

    m.step_bin_min = std::stoi(optional("step_bin_min", "1"));
    m.step_bin_max = std::stoi(optional("step_bin_max", "899"));

    m.fitness_table_path = optional("fitness_table_path", "fitness_table.npy");
    m.beta_grid_path  = optional("beta_grid_path",  "beta_grid.npy");
    m.R_pool_path     = optional("R_pool_path",     "R_pool.npy");
    return m;
}

}  // namespace zprime
