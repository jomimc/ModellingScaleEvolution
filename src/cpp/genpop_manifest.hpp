// Manifest parser for the `genpop` binary.
//
// Shares the key=value text format with zprime's Manifest (parsed in
// manifest.hpp) and reuses its `_detail` strip/csv helpers, but defines
// its own struct because the required field set is different.  See
// GENPOP.md for the schema.

#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "manifest.hpp"  // zprime::_detail::strip, parse_csv_ints

namespace zprime::genpop {

namespace fs = std::filesystem;

struct GenpopManifest {
    // Identity.
    std::string mode;                           // "genpop"
    std::string fitness_name;
    std::string params_str;
    std::string hypothesis;
    std::string chain_kind;                     // "mh" or "sir"

    // Chain dimensions.
    int n_ints   = 0;
    int nrep     = 0;
    int n_scales = 0;
    int n_beta   = 0;
    int imax     = 0;

    // Cost / interval.
    std::string interval_alg;                   // "first" or "circular"
    double fitness_sign = -1.0;

    // Octave / sampler.
    bool octave = false;
    int  octave_cents = 1200;

    // SIR-only.
    int sir_oversample = 10;
    std::string R_source;                       // "fixed_1200" or "empirical"

    // MH-only.
    bool bias_ints = true;

    // Save flag.
    bool save_populations = false;

    // Matching ScaleTypes (csv).
    std::vector<std::string> matching_scale_types;

    // Paths to input .npy files, relative to the manifest's directory.
    std::string score_row_path;
    std::string beta_grid_genpop_path;
    std::string step_kde_path;                   // when MH and bias_ints=1
    std::string R_pool_path;                     // when SIR and R_source=empirical
    // empirical_kde_path__{ScaleType} keys → values
    std::unordered_map<std::string, std::string> empirical_kde_paths;

    std::unordered_map<std::string, std::string> raw;
};

namespace _detail {

inline bool parse_bool(const std::string& s) {
    if (s == "1" || s == "true" || s == "True" || s == "yes") return true;
    if (s == "0" || s == "false" || s == "False" || s == "no") return false;
    throw std::runtime_error("manifest: cannot parse bool: " + s);
}

inline std::vector<std::string> parse_csv_strs(const std::string& s) {
    std::vector<std::string> out;
    std::string acc;
    for (char c : s) {
        if (c == ',') {
            std::string t = zprime::_detail::strip(acc);
            if (!t.empty()) out.push_back(std::move(t));
            acc.clear();
        } else {
            acc += c;
        }
    }
    std::string t = zprime::_detail::strip(acc);
    if (!t.empty()) out.push_back(std::move(t));
    return out;
}

}  // namespace _detail

inline GenpopManifest load_manifest(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open manifest: " + path.string());

    GenpopManifest m;
    std::string line;
    while (std::getline(in, line)) {
        std::string s = zprime::_detail::strip(line);
        if (s.empty() || s[0] == '#') continue;
        auto eq = s.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("malformed manifest line: " + line);
        }
        std::string key = zprime::_detail::strip(s.substr(0, eq));
        std::string val = zprime::_detail::strip(s.substr(eq + 1));
        m.raw[key] = val;
    }

    auto require = [&](const std::string& k) -> const std::string& {
        auto it = m.raw.find(k);
        if (it == m.raw.end()) {
            throw std::runtime_error("manifest missing required key: " + k);
        }
        return it->second;
    };
    auto optional = [&](const std::string& k, const std::string& def) {
        auto it = m.raw.find(k);
        return (it == m.raw.end()) ? def : it->second;
    };

    m.mode = optional("mode", "");
    if (m.mode.empty()) m.mode = "genpop";
    if (m.mode != "genpop") {
        throw std::runtime_error(
            "genpop manifest: mode must be 'genpop', got: " + m.mode
        );
    }
    m.fitness_name  = require("fitness_name");
    m.params_str = require("params_str");
    m.hypothesis = require("hypothesis");
    m.chain_kind = require("chain_kind");
    if (m.chain_kind != "mh" && m.chain_kind != "sir") {
        throw std::runtime_error(
            "genpop manifest: chain_kind must be 'mh' or 'sir', got: " +
            m.chain_kind
        );
    }

    m.n_ints   = std::stoi(require("n_ints"));
    m.nrep     = std::stoi(require("nrep"));
    m.n_scales = std::stoi(require("n_scales"));
    m.n_beta   = std::stoi(require("n_beta"));
    m.imax     = std::stoi(require("imax"));

    m.interval_alg = require("interval_alg");
    m.fitness_sign    = std::stod(require("fitness_sign"));

    m.octave        = _detail::parse_bool(optional("octave", "0"));
    m.octave_cents  = std::stoi(optional("octave_cents", "1200"));

    if (m.chain_kind == "sir") {
        m.sir_oversample = std::stoi(require("sir_oversample"));
        m.R_source       = require("R_source");
    }
    if (m.chain_kind == "mh") {
        m.bias_ints = _detail::parse_bool(require("bias_ints"));
    }

    m.save_populations = _detail::parse_bool(optional("save_populations", "0"));

    m.matching_scale_types = _detail::parse_csv_strs(
        require("matching_scale_types")
    );

    m.score_row_path           = require("score_row_path");
    m.beta_grid_genpop_path    = require("beta_grid_genpop_path");
    m.step_kde_path            = optional("step_kde_path", "");
    m.R_pool_path              = optional("R_pool_path", "");

    for (auto& [k, v] : m.raw) {
        const std::string prefix = "empirical_kde_path__";
        if (k.rfind(prefix, 0) == 0) {
            std::string st = k.substr(prefix.size());
            m.empirical_kde_paths[st] = v;
        }
    }
    for (const auto& st : m.matching_scale_types) {
        if (m.empirical_kde_paths.find(st) == m.empirical_kde_paths.end()) {
            throw std::runtime_error(
                "genpop manifest: missing empirical_kde_path__" + st
            );
        }
    }
    return m;
}

}  // namespace zprime::genpop
