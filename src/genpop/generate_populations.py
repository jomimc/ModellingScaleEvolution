"""How one population of scales is drawn at a single (model, params, β, n_ints) cell.

.. deprecated::
    Legacy verbatim port of the original population MC, superseded by the C++
    population backend.  It keeps the original **energy** sign convention
    (``exp(-β · energy)``, where ``energy`` is a cost, lower = better) rather
    than the project-wide fitness convention (``exp(+β · fitness)``).  The
    identifier sweep renamed its internal ``cost`` variables to ``fitness`` for
    vocabulary consistency, but here those variables still hold a *minimised
    energy* — do not read them as higher-is-better.  Left untouched pending
    removal at the GitHub-migration cleanup; see `population_experiments.py`.

This file is the algorithm layer of `genpop`.  It owns the two methods we use
to draw populations and the per-population evaluation against the empirical
scale-degree distribution.  Nothing in here knows about yaml, the β grid, or
file caches — all of that lives next door in `population_experiments.py`.

Two algorithms are exposed via a single public dispatch:

* **MH (Metropolis-Hastings).** Used when the hypothesis is `MH_default` or
  `MH_octave` — the legacy joint Melody+Harmony framing.  Implemented by the
  verbatim port of `ModellingScaleEvolution/Src/generate_scales.py
  ::ScaleGenerator`.  We do *not* refactor the class body even though it
  carries some legacy oddities (hardcoded `move_probA` literal, a
  history-dependent comment, etc.); the rule is *port legacy verbatim*
  (see ``memory:port_legacy_verbatim``).
* **SIR (Sampling-Importance-Resampling).** Used when the hypothesis is one
  of `H_only_{Vocal,Instrumental,Theory}` — the Harmony-only framing whose
  reference is `uniform_simplex_constrained`.  Implemented by `_run_sir`.

Public API
----------
``generate_one_population(*, model, params, beta, n_ints, n_scales, ...)``
    Returns ``(ints, ess)``.  ``ints`` is ``(n_scales, n_ints)`` of integer-
    cent step intervals; ``ess`` is the SIR effective sample size, or NaN
    for the MH path.

``population_jsd(ints, empirical_kdes, scale_types)``
    KDE-smooth the cumulative scale degrees of a generated population and
    return the Jensen–Shannon divergence against each empirical ScaleType's
    pre-built KDE.

``matching_scale_types(model)``
    Which empirical ScaleTypes a given hypothesis is meant to model.
    Hardcoded — see `_MATCHING_SCALE_TYPES`.

``chain_worker(args)``
    Multiprocessing entry point; one chain per worker call.  Exposed
    (rather than `_chain_worker`) because the experiments file pickles it
    into a `Pool.imap_unordered`.

RNG policy
----------
Never seed deterministically (see ``memory:no_deterministic_seeding``).
``chain_worker`` calls ``np.random.seed(None)`` on entry so forked workers
do not share RNG state.
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import gaussian_kde

from config import scale_type_names, scale_types_with_octave
from fitness_functions import FitnessModel, get_all_ints, lookup_table
from precompute import build_table
from scale_sampler import sample as sample_reference
from scales import load_step_kde

# The per-scale Melody factor functions are reused *verbatim* from the
# normalize (`z_estimator`) integrand so genpop's H_IS / MH_simplex SIR
# weight is identical to the one Z' is built from (plan: "do not re-derive
# the IS / M factors").  Their canonical (σ, L, I0) come from the same
# `canonical_params` loaders the normalize wrappers use.
from normalization.z_estimator import (
    _sum_log_canonical_m,
    _sum_log_is_likelihood,
)
from normalization.canonical_params import (
    load_canonical_is_params,
    load_canonical_m_params,
)


# ---------------------------------------------------------------------------
# Legacy MH constants — verbatim from
# ModellingScaleEvolution/Src/generate_scales.py:38-51.
# The two `move_prob*` arrays in `ScaleGenerator._update_move_prob` are
# rebuilt every iteration from these (P1a/P1b/P1c are no longer used inside
# the class body — that's a known legacy quirk preserved by the verbatim port
# — but they're public module constants because external callers grep for
# them when comparing against the legacy module).
# ---------------------------------------------------------------------------

NMAX = 100000

P1a = 0.50           # Probability to generate new scale
P1b = 0.00           # Probability to sample from old scales
P1c = 0.50           # Probability to modify a scale
P2a = 0.20           # Probability to shuffle intervals
P2b = 0.80           # Probability to change a note
DX_MAX = 50          # Maximum value of note change
NSTEP = 1000


# ---------------------------------------------------------------------------
# Hypothesis → empirical ScaleTypes routing.
#
# For each hypothesis a population is drawn under, which empirical
# ScaleType(s) is the comparison meant to target?  Two shapes, both derived
# from the hypothesis name + the `scales:` block in models.yaml (task 04):
#   * the per-ScaleType simplex hypotheses `<family>_<ScaleType>`
#     (H_only_ / H_IS_ / MH_simplex_) target that one named ScaleType — the
#     suffix must be a configured type;
#   * the legacy joint MH_default / MH_octave target every ScaleType sharing
#     that octave-ness (non-octave = V/I, octave = Theory today).
# Reading from config is what lets a custom config route arbitrary types with
# no code change; for the shipped three types this reproduces the old table
# entry-for-entry.
# ---------------------------------------------------------------------------

_SIMPLEX_FAMILY_PREFIXES = ("H_only_", "H_IS_", "MH_simplex_")


def matching_scale_types(model: FitnessModel) -> Tuple[str, ...]:
    """Which empirical ScaleTypes a generated population is compared against.

    Derives the routing from ``model.hypothesis_name`` and the configured
    ScaleTypes.  Raises a clear KeyError for an unroutable hypothesis (or a
    per-type hypothesis whose suffix is not a configured ScaleType).
    """
    hyp = model.hypothesis_name or ""
    if hyp == "MH_default":
        return scale_types_with_octave(False)
    if hyp == "MH_octave":
        return scale_types_with_octave(True)
    for prefix in _SIMPLEX_FAMILY_PREFIXES:
        if hyp.startswith(prefix):
            st = hyp[len(prefix):]
            if st not in scale_type_names():
                raise KeyError(
                    f"hypothesis {hyp!r}: ScaleType {st!r} is not configured; "
                    f"known types are {scale_type_names()} (see models.yaml)."
                )
            return (st,)
    raise KeyError(
        f"hypothesis {hyp!r} not routable for genpop; expected MH_default / "
        f"MH_octave or a <{'|'.join(p.rstrip('_') for p in _SIMPLEX_FAMILY_PREFIXES)}>"
        f"_<ScaleType> name."
    )


def is_h_only(model: FitnessModel) -> bool:
    """True iff the model's hypothesis is one of the H_only_* triple.

    Kept for backward compatibility (external callers grep for it); the
    MH-vs-SIR dispatch now goes through `sir_integrand_kind`.
    """
    return bool(model.hypothesis_name and model.hypothesis_name.startswith("H_only_"))


# Hypothesis-name prefix → SIR integrand kind.  All three simplex models
# are produced by the SIR path; they differ only in the β-independent
# per-scale factor added to the importance weight (see `_run_sir`).  Order
# is irrelevant (the prefixes are disjoint).
_SIR_KIND_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("H_only_",     "H_only"),
    ("H_IS_",       "H_IS"),
    ("MH_simplex_", "MH_simplex"),
)


def sir_integrand_kind(model: FitnessModel) -> Optional[str]:
    """Which SIR integrand `model` uses, or ``None`` for the legacy MH chain.

    Dispatches on ``model.hypothesis_name``:

      * ``H_only_*``     → ``"H_only"``      (log w = −β·C)
      * ``H_IS_*``       → ``"H_IS"``        (log w = −β·C + Σ_i log L_IS)
      * ``MH_simplex_*`` → ``"MH_simplex"``  (log w = −β·C + Σ_i log P_M)

    Returns ``None`` for ``MH_default`` / ``MH_octave`` (the legacy
    `ScaleGenerator` chain, which lacks the truncated-simplex R constraint
    and so is not routed through SIR).
    """
    hyp = model.hypothesis_name or ""
    for prefix, kind in _SIR_KIND_PREFIXES:
        if hyp.startswith(prefix):
            return kind
    return None


# Upper bound on integer-cent intervals used for score-row lookup.  Matches
# `ScaleGenerator.imax` default; the precompute tables in
# `Cache/score_table/` are sized to `[0, _IMAX)`.
_IMAX = 1250

# SIR diagnostics: log a [WARN] when the effective sample size drops below
# this floor at any (β, rep) — it tells the user to raise `--sir-oversample`.
_SIR_ESS_WARN = 50.0


# ===========================================================================
# ScaleGenerator (legacy MH chain) — VERBATIM port.
#
# Source: ModellingScaleEvolution/Src/generate_scales.py:64-346.
# Adaptations from the legacy module body (all marked at point of use):
#   * `EM.get_model_score(self.fitness_fn)` -> `score=` kwarg
#   * `scales_io.load_int_dist()`        -> `scales.load_step_kde()`
#   * `CF.get_all_ints`                  -> `fitness_functions.get_all_ints`
#   * `CF.template_function_single` /
#     `CF.number_unique_intervals`       -> self.scale_fn (kwarg) for the
#                                          C_CI / C_NI branches.
# Class body, variable names, control flow, and the legacy quirks
# (`move_probA` hardcoded literal, dead "sample from old" branch, etc.) are
# unchanged.
# ===========================================================================

class ScaleGenerator(object):
    """Verbatim port of legacy `ScaleGenerator`.  See module docstring."""
    def __init__(self, n_ints, beta_max, fitness_fn, params,
                 score=None, scale_fn=None, **kwargs):

        # Positional arguments
        self.n_ints = n_ints            # Number of step intervals
        self.beta_max = beta_max        # Maximum value of beta
        self.fitness_fn = fitness_fn          # Cost function (string)
        self.fitness_fn_params = params    # Parameters of the fitness function (dict)

        # Default settings
        self.octave = False             # Octave scales will use "circular" all_ints alg instead of "first"
        self.beta_min = 1               # Minimum value of beta
        self.n_step = 10                # Number of steps from beta = 1 to beta = beta_max
        self.n_scales = 10000           # Number of scales generated in a population
        self.imax = 1250                # Maximum interval size used to calculate scores
        self.beta_arr_scale = 'linear'  # Linear vs log scale for beta values
        self.bias_ints = True           # Choose scales based on interval probability also?
        self.early_stop = True          # Stop when evaluation metric has reached a certain value?
        self.low_acc_rate = 0.010       # Stop simulation if acceptance rate is below this level
        self.single_beta = True         # Just run with a single value of beta
        self.uniform_max_int = 500      # Maximum step interval size from uniform distribution

        # Monte Carlo move probabilities (set to global variables)
        self.P1a = P1a
        self.P1b = P1b
        self.P1c = P1c
        self.P2a = P2a
        self.P2b = P2b

        self.dx_max = DX_MAX            # Maximum change of scale degree (global variable)
        self.n_report = 100000          # Number of iterations after which progress is reported

        # Adapter slot: the C_CI / C_NI branches in get_fitness call this
        # callable instead of legacy's CF.template_function_single /
        # CF.number_unique_intervals.  None means those branches will
        # raise; that's fine for fig4c (HP only).
        self.scale_fn = scale_fn

        # Load any setting changes
        for k, v in kwargs.items():
            setattr(self, k, v)

        # Initializing counters
        self.iter = 0
        self.int_populations = []
        self.int_pop_fitness = []

        self.attempt = []
        self.accept = []

        # Pre-loading arrays
        if self.single_beta:
            self.beta_arr = np.array([beta_max])
            self.n_step = 1
        else:
            if self.beta_arr_scale == 'linear':
                self.beta_arr = np.linspace(self.beta_min, self.beta_max, self.n_step)
            else:
                self.beta_arr = np.logspace(np.log10(self.beta_min), np.log10(self.beta_max), self.n_step)

        if self.fitness_fn[0] in 'HI':
            if score is None:
                raise ValueError(
                    f"ScaleGenerator: interval-table fitness ({self.fitness_fn!r}) "
                    f"requires the precomputed score row.  Pass `score=...` "
                    f"to __init__."
                )
            self.score = score

        # Load step interval probability distribution
        self.xgrid, self.prob = load_step_kde()

    def run(self):
        for _ in range(self.n_step):
            self.generate_population()

        for attr in ['int_populations', 'int_pop_fitness']:
            setattr(self, attr, np.array(getattr(self, attr)))


    def generate_population(self):
        print(f"Running iteration {self.iter}")
        beta = self.beta_arr[self.iter]
        self._update_move_prob()
        ints_set, ints_fitness, ints_prob = [], [], []

        count = 0
        attempt = np.zeros(4, float)
        accept = np.zeros(4, float)

        # First scale generated is always accepted
        old_fitness = np.inf
        if self.bias_ints:
            old_int_prob = 0

        if self.iter != 0:
            oi_idx = list(range(len(self.int_populations[-1])))
            oi_prob = np.exp(-beta * self.int_pop_fitness[-1])
            oi_prob = oi_prob / np.sum(oi_prob)

        while len(ints_set) < self.n_scales:
            cointoss = np.random.rand()

            # Only allow moves 1 and 2 if there have been no ints generated
            if len(ints_set) == 0:
                cointoss *= self.move_probA[1]

            if cointoss <= self.move_probA[0]:
                i1 = self.generate_new_ints()
                j = 0

            elif cointoss <= self.move_probA[1]:
                i1 = self.int_populations[-1][np.random.choice(oi_idx, p=oi_prob)]
                j = 1

            else:
                # Only choose the last ints, otherwise there is a history-dependent bias
                # towards scales that were generated first
                i1 = ints_set[-1]

                cointoss = np.random.rand()
                if cointoss < self.move_probB[0]:
                    i1 = self.shuffle_ints(i1)
                    j = 2
                else:
                    i1 = self.change_note(i1)
                    j = 3

            count += 1
            attempt[j] += 1

            # Upper bound on step size
            if np.any(i1 >= 800):
                continue

            # Calculate scale fitness
            fitness = self.get_fitness(i1)

            # Calculate probability of acceptance
            if self.bias_ints:
                # Calculate interval probability
                int_prob = self.get_int_prob(i1)
                scale_prob = np.exp(-beta * (fitness - old_fitness)) * int_prob / old_int_prob
            else:
                scale_prob = np.exp(-beta * (fitness - old_fitness))

            cointoss = np.random.rand()
            # If accept, save ints, fitness, prob, and update counters
            if (scale_prob > cointoss) or (beta == 0):
                ints_set.append(i1)
                ints_fitness.append(fitness)
                ints_prob.append(scale_prob)
                accept[j] += 1
                old_fitness = fitness
                if self.bias_ints:
                    old_int_prob = int_prob

            if (count % self.n_report == 0):
                print(f"Step {count}\n{len(ints_set)} scales accepted")
                print(f"Average fitness = {np.mean(ints_fitness)}")
                print(attempt)
                print(accept / attempt)
                if np.sum(attempt) / np.sum(accept) < self.low_acc_rate:
                    print("Simulation stopped early due to low acceptance!\n")
                    return

        self.int_populations.append(np.array(ints_set))
        self.int_pop_fitness.append(np.array(ints_fitness))

        self.accept.append(accept)
        self.attempt.append(attempt)


        self.iter += 1


    def get_fitness(self, ints):
        modify_fitness_fn = False
        params = {}
        for k, v in self.fitness_fn_params.items():
            if k == 'I/A':
                if v == 'A':
                    if self.octave:
                        ints = get_all_ints(ints, 'circular')
                    else:
                        ints = get_all_ints(ints, 'first')

            elif k == 'CF':
                modify_fitness_fn = True
                modify_fn = {'CF1': lambda x: -x,
                             'CF2': lambda x: (1 / (1 + x))}[v]
            else:
                params[k] = v


        if self.fitness_fn[0] in 'HI':
            ints = np.round(ints.copy()).astype(int)
            ints[ints >= self.imax] = 0
            fitness = np.nanmean(self.score[ints])

        elif self.fitness_fn[:4] == 'C_CI':
            if self.scale_fn is None:
                raise NotImplementedError(
                    "ScaleGenerator: C_CI fitness requires `scale_fn` kwarg "
                    "(legacy CF.template_function_single equivalent)."
                )
            fitness = self.scale_fn(ints, **params)

        elif self.fitness_fn[:4] == 'C_NI':
            if self.scale_fn is None:
                raise NotImplementedError(
                    "ScaleGenerator: C_NI fitness requires `scale_fn` kwarg "
                    "(legacy CF.number_unique_intervals equivalent)."
                )
            fitness = self.scale_fn(ints, **params)

        if modify_fitness_fn:
            return modify_fn(fitness)
        return fitness


    def get_int_prob(self, ints):
        return np.prod(self.prob[np.round(ints).astype(int)])


    def generate_new_ints(self):
        if self.bias_ints:
            ints = np.random.choice(self.xgrid, p=self.prob, size=self.n_ints, replace=True)
        else:
            ints = np.random.rand(self.n_ints) * self.uniform_max_int

        if self.octave:
            ints = ints / (np.sum(ints) / 1200)
        return ints


    def change_note(self, ints):
        new_scale = np.array([-1])
        n = len(ints)
        while np.any(new_scale < 0):
            new_scale = np.cumsum([0] + list(ints))
            dx = (np.random.rand(1) - 0.5) * (2 * self.dx_max)
            if self.octave:
                if n > 2:
                    i = np.random.randint(n - 2) + 1
                else:
                    i = 0
                new_scale[i] = new_scale[i] + dx
                new_scale = np.array(sorted(new_scale % 1200))
            else:
                i = np.random.randint(n - 1) + 1
                new_scale[i] = new_scale[i] + dx
                new_scale = np.array(sorted(new_scale))
        return np.diff(new_scale)


    def shuffle_ints(self, ints):
        ints = np.copy(ints)
        np.random.shuffle(ints)
        return ints


    def reset(self, restart_from=0):
        if restart_from == 0:
            # Initializing counter from scratch
            self.iter = 0
            self.int_populations = []
            self.int_pop_fitness = []

            self.attempt = []
            self.accept = []
        else:
            self.iter = restart_from
            self.int_populations = self.int_populations[:restart_from]
            self.int_pop_fitness = self.int_pop_fitness[:restart_from]

            self.attempt = self.attempt[:restart_from]
            self.accept = self.accept[:restart_from]


    def _update_move_prob(self):
        i = self.iter
        self.move_probA = np.array([0.5, 0.5, 1])
        self.move_probB = np.cumsum([P2a, P2b])


    def get_scale_kde_fn(self, ints):
        return gaussian_kde(np.cumsum(ints, axis=1).ravel(), bw_method=0.05)


    def get_all_scale_kde(self):
        self.kde_fn = []
        for ints in self.int_populations:
            self.kde_fn.append(self.get_scale_kde_fn(ints))


    def evaluate_populations(self, Xref, Yref):
        JSD = []
        if not hasattr(self, "kde_fn"):
            self.get_all_scale_kde()

        for kde in self.kde_fn:
            Ypop = kde(Xref)
            JSD.append(jensenshannon(Yref, Ypop))
        return np.array(JSD)


# ---------------------------------------------------------------------------
# Adapter helpers — bridge between FitnessModel (new pipeline) and the legacy
# ScaleGenerator interface (which wants a flat fitness_fn string and a params
# dict that includes the I/A and CF flags).  Only used by the MH dispatch
# below.
# ---------------------------------------------------------------------------

def _legacy_cfn_string(model: FitnessModel, params: Dict[str, Any]) -> str:
    """Build the legacy flat fitness_fn string from (fitness_name, params).

    Example: ``H_HP`` + ``{n_partials: 3, rho: 1}`` → ``'H_HP_3_1'``.

    The first character of this string drives `ScaleGenerator.get_fitness`'s
    branching (``'H'`` / ``'I'`` → interval-table lookup, ``'C_CI'`` /
    ``'C_NI'`` → scale_fn callable), so we have to preserve the legacy
    naming convention exactly.
    """
    return f"{model.fitness_name or model.name}_" + "_".join(
        str(params[k]) for k in model.param_names
    )


def _legacy_params_dict(params: Dict[str, Any]) -> Dict[str, Any]:
    """Build the legacy params dict for ScaleGenerator.

    Legacy params for H/I models always include ``'I/A':'A'`` (so
    `ScaleGenerator.get_fitness` triggers `get_all_ints` for the all-pairwise
    intervals) and ``'CF':'CF1'`` (post-fitness negation so higher harmonicity
    = lower fitness).  The new pipeline's `fitness_functions` bakes both
    behaviours into the precomputed score table, but the legacy class still
    expects them in the params dict — so we add them here and let the class
    re-do the negation (which is fine because the score table is already
    negated, making the legacy negation a no-op for the table-lookup branch).

    Numeric params (``n_partials``, ``rho``, ...) pass through unchanged;
    `ScaleGenerator.get_fitness` ignores them for the H/I branches (the score
    row already encodes the choice).
    """
    out = {"I/A": "A", "CF": "CF1"}
    for k, v in params.items():
        if k not in ("I/A", "CF"):
            out[k] = v
    return out


def _score_row_for(model: FitnessModel, params: Dict[str, Any]) -> Optional[np.ndarray]:
    """Slice the precompute table down to a 1-D score row for one cell.

    Returns None for scale-direct models (no interval kernel).  The 1-D row
    is indexed by integer cents in [0, _IMAX) and is what
    `ScaleGenerator.get_fitness` and `_batch_fitness` look up against.
    """
    if model.interval_kernel is None:
        return None
    table = build_table(model, redo=False)
    pidx = tuple(model.params[k].index(params[k]) for k in model.param_names)
    return np.asarray(table[pidx], dtype=float)


# ---------------------------------------------------------------------------
# SIR (Sampling-Importance-Resampling) — the H_only alternative to MH.
#
# Under H_only the reference distribution is `uniform_simplex_constrained`
# (the truncated simplex sampler).  We draw `n_draws = sir_oversample *
# n_scales` candidate scales from that reference, weight each by
# `exp(-β · C(scale))`, and multinomially resample down to `n_scales`.
# ESS = 1 / Σ w_i² gives a quality-of-sample diagnostic (lower is worse).
# ---------------------------------------------------------------------------

def _batch_fitness(
    model: FitnessModel,
    ints_batch: np.ndarray,
    score_row: np.ndarray,
) -> np.ndarray:
    """Vectorised scalar fitness for a batch of int-vectors (SIR path).

    Mirrors the legacy `ScaleGenerator.get_fitness` H/I branch with
    ``I/A='A'`` + ``CF='CF1'``:

      1. take all pairwise intervals (`get_all_ints`),
      2. clamp/NaN-mask via `lookup_table`,
      3. nanmean across the pair axis,
      4. negate (CF1 sign flip so larger = more harmonic).

    Input shape ``(n_scales, n_ints)``; returns ``(n_scales,)``.
    """
    alg = "circular" if model.octave else "first"
    all_ints = get_all_ints(ints_batch.astype(float), alg)
    rounded = np.round(all_ints).astype(int)
    scores = lookup_table(score_row, rounded, _IMAX)
    raw = np.nanmean(scores, axis=1)
    return -raw


@lru_cache(maxsize=None)
def _canonical_factor_params(kind: str) -> Tuple:
    """Canonical Melody factor parameters for the SIR weight, cached per process.

    Read from ``melody.canonical`` in models.yaml via the SAME loaders the
    normalize wrappers use, so genpop's IS / M factor is bit-identical to
    the one in `z_estimator._one_rep_logz`.  Cached so the per-chain SIR
    calls don't re-read yaml for every (β, rep).
    """
    if kind == "H_IS":
        p = load_canonical_is_params()
        return (float(p["sigma"]), float(p["L"]))
    if kind == "MH_simplex":
        p = load_canonical_m_params()
        return (float(p["sigma"]), float(p["L"]), float(p["I0"]))
    raise ValueError(f"no canonical factor params for SIR kind {kind!r}")


def _sir_log_factor(kind: str, scales: np.ndarray) -> Optional[np.ndarray]:
    """β-independent per-scale log-factor added to the SIR importance weight.

    Reuses `z_estimator`'s factor functions verbatim (the plan forbids
    re-deriving them).  Shape ``(n_scales,)``; may contain ``-inf`` where a
    step falls outside the IS / M support (handled by the finite mask in
    `_run_sir`).

      * ``"H_only"``     → ``None`` (no factor)
      * ``"H_IS"``       → ``Σ_i log L_IS(S_i; σ, L)``
      * ``"MH_simplex"`` → ``Σ_i log P_M(S_i; σ, L, I0)``
    """
    if kind == "H_only":
        return None
    params = _canonical_factor_params(kind)
    if kind == "H_IS":
        sigma, L = params
        return _sum_log_is_likelihood(scales, sigma=sigma, L=L)
    if kind == "MH_simplex":
        sigma, L, I0 = params
        return _sum_log_canonical_m(scales, sigma=sigma, L=L, I0=I0)
    raise ValueError(f"unknown SIR integrand kind {kind!r}")


def sir_log_weights(
    model: FitnessModel, scales: np.ndarray, beta: float,
    score_row: np.ndarray, kind: str,
) -> np.ndarray:
    """Per-scale SIR log importance weight ``-β·C(S) + factor(kind)``.

    This is the exact per-scale integrand that `normalize`
    (`z_estimator._one_rep_logz`) averages over scales.  It is exposed (not
    private) so the parity harness `tools/genpop_parity_gates.py` (gate 2)
    can pin it to the z_estimator integrand on a shared batch of scales.

    ``scales`` is ``(n_scales, n_ints)`` integer-cent steps (float dtype is
    fine — the sampler emits integers).  Returns ``(n_scales,)``; entries
    may be ``-inf`` (factor out of support) or ``NaN`` (all-out-of-range
    fitness), both filtered by the caller's finite mask.
    """
    fitnesses = _batch_fitness(model, scales, score_row)
    log_w = -float(beta) * fitnesses
    factor = _sir_log_factor(kind, scales)
    if factor is not None:
        log_w = log_w + factor
    return log_w


def _run_sir(
    *,
    model: FitnessModel,
    beta: float,
    n_ints: int,
    n_scales: int,
    score_row: np.ndarray,
    sir_oversample: int,
    kind: str = "H_only",
) -> Tuple[np.ndarray, float]:
    """SIR draw from the `uniform_simplex_constrained` reference, tilted by
    the per-scale integrand for ``kind``.

    The log importance weight is the SAME per-scale integrand that
    `normalize` (`z_estimator._one_rep_logz`) averages over scales::

        H_only:      log w = -β·C(S)
        H_IS:        log w = -β·C(S) + Σ_i log L_IS(S_i; σ, L)
        MH_simplex:  log w = -β·C(S) + Σ_i log P_M(S_i; σ, L, I0)

    The β-independent factor (``∏ L_IS`` or ``∏ P_M``) is applied here at the
    base population; gate 2 (`tools/genpop_parity_gates.py`) pins this to the
    z_estimator integrand.

    Returns ``(ints, ess)`` where ``ints`` is shape ``(n_scales, n_ints)``
    and ``ess = 1 / Σ w_i²`` is the effective sample size before
    multinomial resampling (1 ≤ ess ≤ n_draws).
    """
    n_draws = int(sir_oversample) * int(n_scales)
    ints_raw = sample_reference(
        model.sampler, n_ints, n_draws, **model.sampler_kwargs,
    )
    ints_raw = np.asarray(ints_raw, dtype=float)

    # Importance weights: log-domain for numerical stability before exp.
    log_w = sir_log_weights(model, ints_raw, beta, score_row, kind)
    finite = np.isfinite(log_w)
    if not finite.any():
        return np.empty((0, n_ints), dtype=float), 0.0
    log_w = np.where(finite, log_w, -np.inf)
    log_w -= np.max(log_w[finite])
    w = np.exp(log_w)
    w[~finite] = 0.0
    w_sum = w.sum()
    if not np.isfinite(w_sum) or w_sum <= 0:
        return np.empty((0, n_ints), dtype=float), 0.0
    w /= w_sum
    ess = float(1.0 / np.sum(w * w))
    idx = np.random.choice(n_draws, size=int(n_scales), replace=True, p=w)
    return ints_raw[idx], ess


# ---------------------------------------------------------------------------
# Annealed sequential SIR (stage 3) — the fix for high-β weight degeneracy.
#
# The one-shot `_run_sir` above reweights a single uniform draw by exp(-βC)
# at the *fitted* (high) β, where the importance weights collapse (a handful
# of draws dominate) and the resulting distributions are jagged.  Annealing
# instead climbs the β grid in small steps, warm-starting each β from the
# population at the previous β: it reweights by the *incremental*
# exp(-(β_k − β_{k-1})·C) and resamples.  Small Δβ keeps the per-step ESS
# healthy, so the high-β population is a well-mixed resample of the base draw
# rather than a few survivors.
#
# Without an MCMC rejuvenation move (a v2 enhancement — the legacy MH move
# lacks the truncated-simplex R constraint, so it can't be reused as-is) the
# base draw is the per-chain diversity ceiling: annealing never introduces a
# scale the base draw didn't contain.  Two defences keep this honest:
#   1. a fat base draw (`sir_oversample` paid once, at the lowest β);
#   2. pooling many independent annealing chains (the orchestration layer's
#      "batches") — they impoverish toward *different* survivors, so the
#      pooled distribution stays diverse where a single chain would not.
# `early_stop` stops climbing β once a chain collapses to a near-delta.
# ---------------------------------------------------------------------------

# Early-stop thresholds (overridable by the orchestration / CLI layer).
# Primary: a chain collapsed to fewer than this many distinct scales is a
# near-delta — higher β is uninformative.  Secondary: a single Δβ step whose
# incremental ESS falls below the step floor is an unreliable resample.
_SIR_DISTINCT_FLOOR = 20
_SIR_STEP_ESS_FLOOR = 10.0


def _softmax_weights(log_w: np.ndarray) -> Tuple[np.ndarray, float]:
    """Stable normalised weights + ESS from per-sample log-weights.

    Non-finite log-weights (``-inf`` factor / ``NaN`` fitness) get zero weight.
    Returns ``(w, ess)`` with ``w`` summing to 1 (all-zero and ``ess=0`` when
    no entry is finite or the mass underflows).
    """
    finite = np.isfinite(log_w)
    if not finite.any():
        return np.zeros_like(log_w, dtype=float), 0.0
    shifted = np.where(finite, log_w - np.max(log_w[finite]), -np.inf)
    w = np.exp(shifted)
    w[~finite] = 0.0
    s = w.sum()
    if not np.isfinite(s) or s <= 0:
        return np.zeros_like(log_w, dtype=float), 0.0
    w /= s
    return w, float(1.0 / np.sum(w * w))


def _distinct_count(ints: np.ndarray) -> int:
    """Number of distinct scales (unique rows) in an integer population."""
    if ints.shape[0] == 0:
        return 0
    return int(np.unique(ints, axis=0).shape[0])


# Rejuvenation defaults.  Annealing's resampling collapses each chain's
# genealogy (distinct scales → a few dozen) and biases the high-β marginal;
# the R-preserving Metropolis move below re-diversifies the particles so the
# SMC sampler is unbiased at all β (gate 3).  `dx_max` is the legacy DX_MAX.
_SIR_MOVE_SWEEPS = 10
_SIR_MOVE_DX_MAX = 50
_SIR_MIN_STEP = 1


def _rejuvenate(
    *,
    model: FitnessModel,
    ints: np.ndarray,
    fitness: np.ndarray,
    logF: Optional[np.ndarray],
    beta: float,
    kind: str,
    score_row: np.ndarray,
    n_sweeps: int,
    dx_max: int,
    min_step: int,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float]:
    """``n_sweeps`` R-preserving Metropolis sweeps targeting π_β ∝ exp(−βC)·F.

    Each sweep proposes, for every particle independently, transferring an
    integer ``δ`` of cents from one randomly chosen step to another (so the
    scale's total range ``R = Σ steps`` and the per-particle R-distribution
    are preserved exactly), and accepts with probability
    ``min(1, exp(−β·ΔC + Δlog F))``.  The proposal is symmetric (the reverse
    transfer has equal proposal probability), so the move is a valid
    Metropolis kernel with stationary distribution π_β restricted to integer
    step-vectors with every step ≥ ``min_step``.

    This is the diversity-restoring step that makes annealed SIR unbiased at
    high β (without it, repeated resampling collapses each chain to a few
    dozen distinct scales — see gate 3 / the genpop refactor notes).

    Parameters mirror `run_annealed_sir`.  ``fitness`` and ``logF`` are the
    per-particle ``C(S)`` and ``Σ log factor`` (``logF`` is ``None`` for
    H_only); both are kept in sync with the accepted moves so the caller can
    reuse them for the next β's incremental reweight without recomputing.

    Returns ``(ints, fitness, logF, mean_accept_rate)``.
    """
    n, n_ints = ints.shape
    if n_ints < 2 or n_sweeps <= 0:
        return ints, fitness, logF, float("nan")
    ints = np.ascontiguousarray(ints, dtype=np.int64)
    fitness = np.asarray(fitness, dtype=float).copy()
    has_factor = kind != "H_only"
    if has_factor and logF is None:
        logF = _sir_log_factor(kind, ints.astype(float))
    if logF is not None:
        logF = np.asarray(logF, dtype=float).copy()

    rows = np.arange(n)
    accepts = 0
    total = 0
    for _ in range(int(n_sweeps)):
        i = np.random.randint(0, n_ints, size=n)
        # j != i: offset by a uniform 1..n_ints-1 (mod n_ints).
        j = (i + 1 + np.random.randint(0, n_ints - 1, size=n)) % n_ints
        delta = np.random.randint(1, int(dx_max) + 1, size=n)
        # Donor must stay ≥ min_step; recipient only grows, so it stays valid.
        valid = (ints[rows, i] - delta) >= min_step

        prop = ints.copy()
        prop[rows, i] -= delta
        prop[rows, j] += delta

        fitness_prop = _batch_fitness(model, prop.astype(float), score_row)
        dlogp = -float(beta) * (fitness_prop - fitness)
        if has_factor:
            logF_prop = _sir_log_factor(kind, prop.astype(float))
            dlogp = dlogp + (logF_prop - logF)

        u = np.log(np.random.rand(n))
        acc = valid & np.isfinite(dlogp) & (u < dlogp)
        if acc.any():
            ints[acc] = prop[acc]
            fitness[acc] = fitness_prop[acc]
            if has_factor:
                logF[acc] = logF_prop[acc]
        accepts += int(acc.sum())
        total += n

    rate = accepts / total if total else float("nan")
    return ints, fitness, logF, rate


def run_annealed_sir(
    *,
    model: FitnessModel,
    betas: np.ndarray,
    n_ints: int,
    n_scales: int,
    score_row: np.ndarray,
    kind: str,
    sir_oversample: int = 20,
    n_move_sweeps: int = _SIR_MOVE_SWEEPS,
    move_dx_max: int = _SIR_MOVE_DX_MAX,
    min_step: int = _SIR_MIN_STEP,
    early_stop: bool = True,
    distinct_floor: int = _SIR_DISTINCT_FLOOR,
    step_ess_floor: float = _SIR_STEP_ESS_FLOOR,
    base_population: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[list, Dict[str, Any]]:
    """One annealed SMC chain over an ascending β grid (the stage-3 core).

    Produces one population per β by warm-starting each β from the previous.
    Each β does three things:

      1. **reweight** the current particles by the incremental
         ``exp(-(β_k − β_{k-1})·C)`` (the β-independent factor ``∏L_IS`` /
         ``∏P_M`` is baked into the base resample and cancels in every ratio,
         so the target stays identical to `normalize`'s);
      2. **resample** to N particles;
      3. **rejuvenate** with ``n_move_sweeps`` R-preserving Metropolis sweeps
         (`_rejuvenate`) that re-diversify the particle set.

    Step 3 is what makes the SMC sampler unbiased at high β: without it,
    repeated resampling collapses each chain to a few dozen distinct scales
    and biases the marginal (gate 3 caught exactly this).  The base (lowest) β
    does a fat one-shot SIR draw, then is itself rejuvenated.

    Parameters
    ----------
    betas : ascending 1-D β values to produce populations at.  ``betas[0]`` is
        the base (or the β of a supplied ``base_population``).
    n_scales : population size N carried through the chain.
    sir_oversample : base-draw multiplier (``n_draws = oversample · N``);
        paid once, at ``betas[0]``.  Higher β reuse the particles (no draw).
    n_move_sweeps, move_dx_max, min_step : rejuvenation knobs forwarded to
        `_rejuvenate` (number of Metropolis sweeps per β, max cents per
        transfer, and the minimum allowed step).
    early_stop : stop climbing β once the population collapses (distinct-scale
        count < ``distinct_floor`` or a step ESS < ``step_ess_floor``).  Pass
        False to force the full grid.
    base_population : optional ``(ints, fitness)`` to warm-start from instead of a
        fresh base draw — the resumable cache (stage 5) passes the nearest
        saved lower-β population here so a re-run continues annealing upward.
        ``ints`` is ``(N, n_ints)`` integer cents; ``fitness`` is the matching
        per-particle ``C(S)`` (so incremental reweighting needs no recompute).

    Returns
    -------
    pops : list parallel to ``betas``; ``pops[i]`` is the ``(N, n_ints)``
        int16 population at ``betas[i]``, or ``None`` for a β not reached
        (early-stopped, or a degenerate base draw).
    meta : dict with per-β ``ess`` (index 0 = base-draw ESS, or NaN when
        warm-started; index i>0 = incremental step ESS), ``distinct`` counts,
        ``accept`` (mean rejuvenation acceptance rate per β), ``stopped_at``
        (β index of the last produced population, −1 if none), and
        ``stopped_reason``.
    """
    betas = np.asarray(betas, dtype=float)
    n_b = len(betas)
    pops: list = [None] * n_b
    ess_list: list = [float("nan")] * n_b
    distinct_list: list = [0] * n_b
    accept_list: list = [float("nan")] * n_b
    has_factor = kind != "H_only"

    def _meta(stopped_at: int, reason: str) -> Dict[str, Any]:
        return {
            "ess": ess_list,
            "distinct": distinct_list,
            "accept": accept_list,
            "stopped_at": stopped_at,
            "stopped_reason": reason,
            "betas": betas,
        }

    def _rejuv(ints_i, fitness_i, logF_i, beta_i, slot):
        ints_o, fitness_o, logF_o, rate = _rejuvenate(
            model=model, ints=np.rint(ints_i).astype(np.int64), fitness=fitness_i,
            logF=logF_i, beta=beta_i, kind=kind, score_row=score_row,
            n_sweeps=n_move_sweeps, dx_max=move_dx_max, min_step=min_step,
        )
        accept_list[slot] = rate
        return ints_o, fitness_o, logF_o

    # --- base β (fresh draw) or warm-start from a saved lower-β population ---
    logF_cur: Optional[np.ndarray]
    if base_population is not None:
        ints_cur = np.asarray(base_population[0], dtype=float)
        fitness_cur = np.asarray(base_population[1], dtype=float)
        logF_cur = _sir_log_factor(kind, ints_cur) if has_factor else None
        # ess_list[0] stays NaN: a resumed population carries no base-draw ESS.
    else:
        n_draws = int(sir_oversample) * int(n_scales)
        ints_raw = np.asarray(
            sample_reference(
                model.sampler, n_ints, n_draws, **model.sampler_kwargs,
            ),
            dtype=float,
        )
        fitness_raw = _batch_fitness(model, ints_raw, score_row)
        # Full base weight = -β_base·C + factor (factor baked in here once).
        log_w = -float(betas[0]) * fitness_raw
        factor = _sir_log_factor(kind, ints_raw)
        if factor is not None:
            log_w = log_w + factor
        w, ess = _softmax_weights(log_w)
        if ess <= 0:
            return pops, _meta(-1, "degenerate base draw")
        idx = np.random.choice(n_draws, size=int(n_scales), replace=True, p=w)
        ints_cur = ints_raw[idx]
        fitness_cur = fitness_raw[idx]
        logF_cur = factor[idx] if (factor is not None) else None
        ess_list[0] = ess

    # Rejuvenate the base population too (restores diversity lost to the base
    # resample before we start climbing).
    ints_cur, fitness_cur, logF_cur = _rejuv(ints_cur, fitness_cur, logF_cur, betas[0], 0)
    pops[0] = np.rint(ints_cur).astype(np.int16)
    distinct_list[0] = _distinct_count(ints_cur)
    if early_stop and distinct_list[0] < distinct_floor:
        return pops, _meta(0, f"distinct {distinct_list[0]} < {distinct_floor} at base")

    # --- anneal upward: reweight by fitness, resample, then rejuvenate ---
    for i in range(1, n_b):
        delta = float(betas[i] - betas[i - 1])
        log_w = -delta * fitness_cur          # factor cancels in the β-ratio
        w, ess = _softmax_weights(log_w)
        if ess <= 0:
            return pops, _meta(i - 1, f"degenerate step at β={betas[i]:.3g}")
        idx = np.random.choice(int(n_scales), size=int(n_scales), replace=True, p=w)
        ints_cur = ints_cur[idx]
        fitness_cur = fitness_cur[idx]
        if logF_cur is not None:
            logF_cur = logF_cur[idx]
        ess_list[i] = ess
        ints_cur, fitness_cur, logF_cur = _rejuv(
            ints_cur, fitness_cur, logF_cur, betas[i], i)
        pops[i] = np.rint(ints_cur).astype(np.int16)
        distinct_list[i] = _distinct_count(ints_cur)
        if early_stop:
            if distinct_list[i] < distinct_floor:
                return pops, _meta(
                    i, f"distinct {distinct_list[i]} < {distinct_floor} "
                       f"at β={betas[i]:.3g}")
            if ess < step_ess_floor:
                return pops, _meta(
                    i, f"step ESS {ess:.1f} < {step_ess_floor:g} "
                       f"at β={betas[i]:.3g}")

    return pops, _meta(n_b - 1, "")


# ---------------------------------------------------------------------------
# Public dispatch: MH or SIR.
# ---------------------------------------------------------------------------

def generate_one_population(
    *,
    model: FitnessModel,
    params: Dict[str, Any],
    beta: float,
    n_ints: int,
    n_scales: int,
    bias_ints: bool = True,
    sir_oversample: int = 10,
    score_row: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Draw one population at a single cell.

    Dispatch (via `sir_integrand_kind`):

      * `H_only_*` / `H_IS_*` / `MH_simplex_*` → SIR (with the matching
        per-scale factor — see `_run_sir`)
      * otherwise (MH_default / MH_octave)     → MH via `ScaleGenerator`

    `score_row` may be passed in for efficiency when the caller is sweeping
    over β at fixed (fitness, params); otherwise it is built on demand.

    Returns ``(ints, ess)``.  ``ess`` is NaN on the MH path; the SIR
    effective sample size otherwise.  On a degenerate SIR run (no finite
    weights), ``ints`` comes back with shape ``(0, n_ints)``.
    """
    # Both MH (for the H/I branch of ScaleGenerator.get_fitness) and SIR
    # need the precomputed score row for interval-kernel fitnesses.  The sweep
    # caller pre-builds it once per cell to save n_chains disk reads, but
    # standalone callers — including validation — don't bother and rely on
    # this auto-build.  Scale-direct fitnesses (interval_kernel=None) skip it;
    # ScaleGenerator's C_CI / C_NI branches use `scale_fn` instead.
    if score_row is None and model.interval_kernel is not None:
        score_row = _score_row_for(model, params)

    kind = sir_integrand_kind(model)
    if kind is not None:
        if score_row is None:
            raise ValueError(
                f"generate_one_population: the SIR path ({kind}) requires an "
                f"interval kernel (fitness={model.name!r} has no interval_kernel)."
            )
        return _run_sir(
            model=model, beta=beta, n_ints=n_ints, n_scales=n_scales,
            score_row=score_row, sir_oversample=sir_oversample, kind=kind,
        )

    # MH path: build the adapter strings/dicts the legacy class expects,
    # run a single-β chain.
    cfn_legacy = _legacy_cfn_string(model, params)
    legacy_params = _legacy_params_dict(params)
    gen = ScaleGenerator(
        n_ints, float(beta), cfn_legacy, legacy_params,
        score=score_row, scale_fn=getattr(model, "scale_fn", None),
        octave=model.octave, bias_ints=bias_ints,
        n_scales=n_scales,
    )
    gen.run()
    if len(gen.int_populations) == 0:
        # `low_acc_rate` early-stop path: legacy returns nothing.  Caller
        # downstream propagates NaN through JSD.
        return np.empty((0, n_ints), dtype=float), float("nan")
    return np.asarray(gen.int_populations[0], dtype=float), float("nan")


# ---------------------------------------------------------------------------
# Empirical scale-degree KDE loader.
#
# Each worker process loads (and caches in its own address space) the
# empirical scale-degree KDEs needed for JSD comparison.  The cache file
# itself is built once by `figdata.build_scale_degree_kde` and is shared.
# ---------------------------------------------------------------------------

def _load_empirical_kdes(n_ints: int) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Return {ScaleType: (X, Y)} for the empirical scale-degree KDE at this
    n_ints, building the underlying figdata cache on first call."""
    from figdata.build_empirical import build_scale_degree_kde

    cache = build_scale_degree_kde(redo=False)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for k, xy in cache.items():
        # The cache also stores a 'meta' string key alongside the (st, n)
        # tuple keys.  Skip non-tuple entries.
        if not isinstance(k, tuple) or len(k) != 2:
            continue
        st, n = k
        if int(n) == int(n_ints):
            out[st] = (np.asarray(xy[0]), np.asarray(xy[1]))
    return out


def population_jsd(
    ints: np.ndarray,
    empirical_kdes: Dict[str, Tuple[np.ndarray, np.ndarray]],
    scale_types: Tuple[str, ...],
) -> np.ndarray:
    """KDE the cumulative scale-degree distribution of a population and
    return JSD vs each requested empirical ScaleType.

    Returns one JSD value per ScaleType in `scale_types`, NaN where the
    population is degenerate (fewer than 2 scales) or the empirical KDE is
    missing.  Bandwidth 0.05 matches legacy `generate_scales.evaluate_one`.
    """
    if ints.ndim != 2 or ints.shape[0] < 2:
        return np.full(len(scale_types), np.nan)
    kde_fn = gaussian_kde(
        np.cumsum(ints, axis=1).ravel().astype(float), bw_method=0.05,
    )
    out = np.full(len(scale_types), np.nan, dtype=float)
    for i, st in enumerate(scale_types):
        if st not in empirical_kdes:
            continue
        Xref, Yref = empirical_kdes[st]
        Ypop = kde_fn(Xref)
        if Ypop.sum() <= 0 or Yref.sum() <= 0:
            continue
        out[i] = float(jensenshannon(Yref, Ypop))
    return out


# ---------------------------------------------------------------------------
# Multiprocessing worker.  Top-level function so `Pool.imap_unordered` can
# pickle it.  Called from `population_experiments.py`.
# ---------------------------------------------------------------------------

def chain_worker(args):
    """One (model, params, β, n_ints, rep) chain.  Optionally computes JSD;
    optionally returns the population array.

    Re-seeds the RNG to system entropy so forked workers don't share state
    (see `memory:no_deterministic_seeding`).

    `args` is the tuple packed by the experiments file::

        (model, params, beta, beta_idx, n_ints,
         n_scales, bias_ints, sir_oversample,
         rep_idx, score_row, compute_jsd, return_ints)

    Returns ``(beta_idx, rep_idx, ints_or_None, jsd_vec_or_None, elapsed, ess)``.
    """
    np.random.seed(None)
    (model, params, beta, beta_idx, n_ints,
     n_scales, bias_ints, sir_oversample,
     rep_idx, score_row, compute_jsd, return_ints) = args

    t0 = time.time()
    ints, ess = generate_one_population(
        model=model, params=params, beta=float(beta), n_ints=n_ints,
        n_scales=n_scales, bias_ints=bias_ints,
        sir_oversample=sir_oversample, score_row=score_row,
    )
    elapsed = time.time() - t0

    jsd_vec = None
    if compute_jsd:
        matching = matching_scale_types(model)
        empirical_kdes = _load_empirical_kdes(n_ints)
        jsd_vec = population_jsd(ints, empirical_kdes, matching)

    ints_out = ints.astype(np.float32, copy=False) if return_ints else None
    return (beta_idx, rep_idx, ints_out, jsd_vec, elapsed, ess)
