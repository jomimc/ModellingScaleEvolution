"""Population generator (MH MCMC) and JSD sweep.

`ScaleGenerator` is a verbatim port of
`ModellingScaleEvolution/Src/generate_scales.py::ScaleGenerator` -- class
body unchanged.  Two import-level lookups are adapted to the new pipeline
(`EM.get_model_score` -> precomputed `score` kwarg passed via __init__;
`scales_io.load_int_dist` -> `io_data.load_step_kde`).  The C_CI / C_NI
branches of `get_cost` are reachable but require a `scale_fn` kwarg --
fig4c only exercises the H_/I_ branches, so this is plumbed but unused
for now.

Wrappers around the class are new code: they fuse legacy's separate
generate + evaluate passes into a single nrep-loop per cell and write
one mean/std-of-JSD file per (cost × params × hypothesis × n_ints).

Cache layout (per user's spec):
    _cache/genpop_jsd/{cost}__{params_str}__{hyp}__n{N}.npy
    shape = (n_st_matching, n_β, 2)   # last axis: (mean, std) over reps
    For MH_default  : shape (2, 68, 2) -- Vocal, Instrumental
    For MH_octave   : shape (1, 68, 2) -- Theory

RNG policy: never seed deterministically (see
`memory:no_deterministic_seeding`).  Each multiprocessing worker calls
`np.random.seed(None)` on entry so forked workers don't share RNG state.

Routing (matches `model_comparison.py`):
    Vocal / Instrumental  ->  MH_default  (non-octave, interval_alg=first)
    Theory                ->  MH_octave   (octave,    interval_alg=circular)
"""
from __future__ import annotations

import time
from multiprocessing import Pool
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import gaussian_kde

from cache import cache_path
from config import compose, load_costs, load_hypotheses
from cost_functions import CostModel, get_all_ints, lookup_table
from scales import load_step_kde
from log import info, stage
from precompute import build_table
from scale_sampler import sample as sample_reference


# ---------------------------------------------------------------------------
# Legacy module-level constants -- verbatim from
# ModellingScaleEvolution/Src/generate_scales.py:38-51.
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
# Hypothesis routing.
# ---------------------------------------------------------------------------

_HYP_FOR_THEORY = "MH_octave"
_HYP_FOR_VOCAL_INSTRUMENTAL = "MH_default"

# Hypothesis tuples consumed by `sweep_jsd`'s `reference` flag.  Mirrors
# the MH / H_only split used in `model_comparison._REFERENCES`.
_HYPS_FOR_MH = ("MH_default", "MH_octave")
_HYPS_FOR_H_ONLY = ("H_only_Vocal", "H_only_Instrumental", "H_only_Theory")

_MATCHING_SCALE_TYPES: Dict[str, Tuple[str, ...]] = {
    "MH_default": ("Vocal", "Instrumental"),
    "MH_octave":  ("Theory",),
    "H_only_Vocal":        ("Vocal",),
    "H_only_Instrumental": ("Instrumental",),
    "H_only_Theory":       ("Theory",),
}

# Upper bound on integer-cent interval used for score-row lookup.  Matches
# `ScaleGenerator.imax` default; the precompute tables in `_cache/score_table/`
# are sized to `[0, _IMAX)`.
_IMAX = 1250

# SIR (H_only) defaults.
_SIR_OVERSAMPLE_DEFAULT = 10   # n_draws = oversample * n_scales
_SIR_ESS_WARN = 50.0           # log a WARN when ESS drops below this


def _is_h_only(hypothesis: str) -> bool:
    return hypothesis.startswith("H_only_")


# ---------------------------------------------------------------------------
# ScaleGenerator -- verbatim port of legacy
# ModellingScaleEvolution/Src/generate_scales.py:64-346.
#
# Adaptations (the only diffs from legacy):
#   * `EM.get_model_score(self.cost_fn)` -> passed in as `score=` kwarg.
#   * `scales_io.load_int_dist()`        -> `io_data.load_step_kde()`.
#   * `CF.get_all_ints`                  -> `cost_functions.get_all_ints`.
#   * `CF.template_function_single` /
#     `CF.number_unique_intervals`       -> `self.scale_fn(...)` from
#                                           kwarg when set, else raise.
# Class body, variable names, control flow, and the legacy bugs
# (`move_probA` hardcoded literal, dead "sample from old" branch, etc.)
# are unchanged.
# ---------------------------------------------------------------------------

class ScaleGenerator(object):
    """Verbatim port of legacy `ScaleGenerator`.  See module docstring."""
    def __init__(self, n_ints, beta_max, cost_fn, params,
                 score=None, scale_fn=None, **kwargs):

        # Positional arguments
        self.n_ints = n_ints            # Number of step intervals
        self.beta_max = beta_max        # Maximum value of beta
        self.cost_fn = cost_fn          # Cost function (string)
        self.cost_fn_params = params    # Parameters of the cost function (dict)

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

        # Adapter slot: the C_CI / C_NI branches in get_cost call this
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
        self.int_pop_cost = []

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

        if self.cost_fn[0] in 'HI':
            if score is None:
                raise ValueError(
                    f"ScaleGenerator: interval-table cost ({self.cost_fn!r}) "
                    f"requires the precomputed score row.  Pass `score=...` "
                    f"to __init__."
                )
            self.score = score

        # Load step interval probability distribution
        self.xgrid, self.prob = load_step_kde()

    def run(self):
        for _ in range(self.n_step):
            self.generate_population()

        for attr in ['int_populations', 'int_pop_cost']:
            setattr(self, attr, np.array(getattr(self, attr)))


    def generate_population(self):
        print(f"Running iteration {self.iter}")
        beta = self.beta_arr[self.iter]
        self._update_move_prob()
        ints_set, ints_cost, ints_prob = [], [], []

        count = 0
        attempt = np.zeros(4, float)
        accept = np.zeros(4, float)

        # First scale generated is always accepted
        old_cost = np.inf
        if self.bias_ints:
            old_int_prob = 0

        if self.iter != 0:
            oi_idx = list(range(len(self.int_populations[-1])))
            oi_prob = np.exp(-beta * self.int_pop_cost[-1])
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

            # Calculate scale cost
            cost = self.get_cost(i1)

            # Calculate probability of acceptance
            if self.bias_ints:
                # Calculate interval probability
                int_prob = self.get_int_prob(i1)
                scale_prob = np.exp(-beta * (cost - old_cost)) * int_prob / old_int_prob
            else:
                scale_prob = np.exp(-beta * (cost - old_cost))

            cointoss = np.random.rand()
            # If accept, save ints, cost, prob, and update counters
            if (scale_prob > cointoss) or (beta == 0):
                ints_set.append(i1)
                ints_cost.append(cost)
                ints_prob.append(scale_prob)
                accept[j] += 1
                old_cost = cost
                if self.bias_ints:
                    old_int_prob = int_prob

            if (count % self.n_report == 0):
                print(f"Step {count}\n{len(ints_set)} scales accepted")
                print(f"Average cost = {np.mean(ints_cost)}")
                print(attempt)
                print(accept / attempt)
                if np.sum(attempt) / np.sum(accept) < self.low_acc_rate:
                    print("Simulation stopped early due to low acceptance!\n")
                    return

        self.int_populations.append(np.array(ints_set))
        self.int_pop_cost.append(np.array(ints_cost))

        self.accept.append(accept)
        self.attempt.append(attempt)


        self.iter += 1


    def get_cost(self, ints):
        modify_cost_fn = False
        params = {}
        for k, v in self.cost_fn_params.items():
            if k == 'I/A':
                if v == 'A':
                    if self.octave:
                        ints = get_all_ints(ints, 'circular')
                    else:
                        ints = get_all_ints(ints, 'first')

            elif k == 'CF':
                modify_cost_fn = True
                modify_fn = {'CF1': lambda x: -x,
                             'CF2': lambda x: (1 / (1 + x))}[v]
            else:
                params[k] = v


        if self.cost_fn[0] in 'HI':
            ints = np.round(ints.copy()).astype(int)
            ints[ints >= self.imax] = 0
            cost = np.nanmean(self.score[ints])

        elif self.cost_fn[:4] == 'C_CI':
            if self.scale_fn is None:
                raise NotImplementedError(
                    "ScaleGenerator: C_CI cost requires `scale_fn` kwarg "
                    "(legacy CF.template_function_single equivalent)."
                )
            cost = self.scale_fn(ints, **params)

        elif self.cost_fn[:4] == 'C_NI':
            if self.scale_fn is None:
                raise NotImplementedError(
                    "ScaleGenerator: C_NI cost requires `scale_fn` kwarg "
                    "(legacy CF.number_unique_intervals equivalent)."
                )
            cost = self.scale_fn(ints, **params)

        if modify_cost_fn:
            return modify_fn(cost)
        return cost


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
            self.int_pop_cost = []

            self.attempt = []
            self.accept = []
        else:
            self.iter = restart_from
            self.int_populations = self.int_populations[:restart_from]
            self.int_pop_cost = self.int_pop_cost[:restart_from]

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
# Wrappers (NEW code -- map new-pipeline data structures to ScaleGenerator
# and orchestrate the per-cell file layout).
# ---------------------------------------------------------------------------

# Legacy defaults reaffirmed at the wrapper layer.
_NREP_DEFAULT = 10
_N_SCALES_DEFAULT = 10000
_BIAS_INTS_DEFAULT = True

# Genpop uses the legacy β grid from
# `ModellingScaleEvolution/Src/generate_scales.py::selected_models`,
# *NOT* `defaults.beta_grid()` (which is the LLR-side grid -- different
# range and density).  See memory:port_legacy_verbatim.
_GENPOP_BETA_GRID = np.logspace(-4, 2, 61)


def genpop_beta_grid() -> np.ndarray:
    """Return the β grid used by `genpop_jsd` and `genpop_save`."""
    return _GENPOP_BETA_GRID.copy()


def _load_empirical_kdes(n_ints: int) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Return {scale_type: (X, Y)} for the empirical scale-degree KDE at
    this n_ints, building the cache on first call."""
    from figdata.build_empirical import build_scale_degree_kde

    cache = build_scale_degree_kde(redo=False)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for k, xy in cache.items():
        # Skip the 'meta' string key alongside the (st, n) tuples.
        if not isinstance(k, tuple) or len(k) != 2:
            continue
        st, n = k
        if int(n) == int(n_ints):
            out[st] = (np.asarray(xy[0]), np.asarray(xy[1]))
    return out


def _params_str(model: CostModel, params: Dict[str, Any]) -> str:
    """Filesystem-safe encoding of one param-combo dict: 'k=v_k=v'."""
    return "_".join(f"{k}={params[k]}" for k in model.param_names)


def _legacy_cfn_string(model: CostModel, params: Dict[str, Any]) -> str:
    """Build the legacy flat cost_fn string from (cost_name, params).

    E.g. H_HP + {n_partials: 3, rho: 1} -> 'H_HP_3_1'.  Used so the
    class's `cost_fn[0] in 'HI'` dispatch fires correctly.
    """
    return f"{model.cost_name or model.name}_" + "_".join(
        str(params[k]) for k in model.param_names
    )


def _legacy_params_dict(params: Dict[str, Any]) -> Dict[str, Any]:
    """Build the legacy params dict for ScaleGenerator.

    Legacy params for H/I models always include 'I/A':'A' (trigger
    `get_all_ints`) and 'CF':'CF1' (post-cost negation).  The new
    pipeline's `costs_from_table` bakes both behaviours in via
    `interval_alg` + the -1 cost_sign, so we mirror them here.

    Numeric params (n_partials, rho, ...) are passed through;
    `ScaleGenerator.get_cost` ignores them for H/I branches (the score
    row already encodes the choice).
    """
    out = {"I/A": "A", "CF": "CF1"}
    for k, v in params.items():
        if k not in ("I/A", "CF"):
            out[k] = v
    return out


def _score_row_for(model: CostModel, params: Dict[str, Any]) -> Optional[np.ndarray]:
    """Slice the precompute table down to a 1D score row for one cell.

    Returns None for scale-direct models (no interval-table).
    """
    if model.interval_kernel is None:
        return None
    table = build_table(model, redo=False)
    pidx = tuple(model.params[k].index(params[k]) for k in model.param_names)
    return np.asarray(table[pidx], dtype=float)


def _batch_cost(
    model: CostModel,
    ints_batch: np.ndarray,
    score_row: np.ndarray,
) -> np.ndarray:
    """Vectorised scalar cost for a batch of int-vectors (H_only SIR path).

    Mirrors the legacy `ScaleGenerator.get_cost` H/I branch with
    `'I/A'='A'` + `'CF'='CF1'`:
      - take all pairwise intervals (`get_all_ints`),
      - clamp/NaN-mask via `lookup_table`,
      - nanmean over the pair axis,
      - negate (CF1 sign flip so larger = more harmonic).

    Input shape `(n_scales, n_ints)`; returns `(n_scales,)`.
    """
    alg = "circular" if model.octave else "first"
    all_ints = get_all_ints(ints_batch.astype(float), alg)
    rounded = np.round(all_ints).astype(int)
    scores = lookup_table(score_row, rounded, _IMAX)
    raw = np.nanmean(scores, axis=1)
    return -raw


def _run_sir(
    *,
    model: CostModel,
    beta: float,
    n_ints: int,
    n_scales: int,
    score_row: np.ndarray,
    sir_oversample: int,
) -> Tuple[np.ndarray, float]:
    """SIR draw from H_only's `uniform_simplex_constrained` reference,
    tilted by `exp(-β · C)`.

    Returns `(ints, ess)` where `ints` is shape `(n_scales, n_ints)`
    and `ess = 1 / Σ w_i²` is the effective sample size before
    multinomial resampling (lower bound ≈ 1, upper bound = n_draws).
    """
    n_draws = int(sir_oversample) * int(n_scales)
    ints_raw = sample_reference(
        model.sampler, n_ints, n_draws, **model.sampler_kwargs,
    )
    ints_raw = np.asarray(ints_raw, dtype=float)

    costs = _batch_cost(model, ints_raw, score_row)
    log_w = -float(beta) * costs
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


def _run_one_chain(
    *,
    model: CostModel,
    params: Dict[str, Any],
    beta: float,
    n_ints: int,
    hypothesis: str,
    n_scales: int,
    bias_ints: bool,
    score_row: Optional[np.ndarray],
    sir_oversample: int,
) -> Tuple[np.ndarray, float]:
    """Run one chain at a single (model, params, β, n_ints, hyp) cell.

    Dispatch:
      - H_only_*  ->  SIR (independent draws from uniform_simplex_constrained,
                      cost-weighted, multinomial-resampled)
      - else      ->  MH via `ScaleGenerator` (verbatim legacy chain)

    Returns `(ints, ess)`.  `ess` is NaN for MH; the SIR effective sample
    size otherwise.
    """
    if _is_h_only(hypothesis):
        if score_row is None:
            raise ValueError(
                f"_run_one_chain: H_only path requires score_row "
                f"(cost={model.name!r} has no interval kernel?)"
            )
        return _run_sir(
            model=model, beta=beta, n_ints=n_ints, n_scales=n_scales,
            score_row=score_row, sir_oversample=sir_oversample,
        )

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
        return np.empty((0, n_ints), dtype=float), float("nan")
    return np.asarray(gen.int_populations[0], dtype=float), float("nan")


def _ints_to_jsd(
    ints: np.ndarray,
    empirical_kdes: Dict[str, Tuple[np.ndarray, np.ndarray]],
    matching: Tuple[str, ...],
) -> np.ndarray:
    """KDE the cumulative scale-degree distribution and return JSD vs
    each matching ScaleType's empirical KDE.  Bandwidth 0.05 matches
    legacy `generate_scales.evaluate_one`."""
    if ints.ndim != 2 or ints.shape[0] < 2:
        return np.full(len(matching), np.nan)
    kde_fn = gaussian_kde(
        np.cumsum(ints, axis=1).ravel().astype(float), bw_method=0.05,
    )
    out = np.full(len(matching), np.nan, dtype=float)
    for i, st in enumerate(matching):
        if st not in empirical_kdes:
            continue
        Xref, Yref = empirical_kdes[st]
        Ypop = kde_fn(Xref)
        if Ypop.sum() <= 0 or Yref.sum() <= 0:
            continue
        out[i] = float(jensenshannon(Yref, Ypop))
    return out


def _chain_worker(args):
    """Unified parallel worker: one (cost, params, β, n_ints, hyp, rep)
    chain.  Optionally computes JSD; optionally returns the population.

    Re-seeds RNG to system entropy so forked workers don't share state.
    See memory:no_deterministic_seeding.
    """
    np.random.seed(None)
    (model, params, beta, beta_idx, n_ints, hypothesis,
     n_scales, bias_ints, sir_oversample,
     rep_idx, score_row, compute_jsd, return_ints) = args
    t0 = time.time()
    ints, ess = _run_one_chain(
        model=model, params=params, beta=float(beta), n_ints=n_ints,
        hypothesis=hypothesis, n_scales=n_scales, bias_ints=bias_ints,
        score_row=score_row, sir_oversample=sir_oversample,
    )
    elapsed = time.time() - t0

    jsd_vec = None
    if compute_jsd:
        matching = _MATCHING_SCALE_TYPES[hypothesis]
        empirical_kdes = _load_empirical_kdes(n_ints)
        jsd_vec = _ints_to_jsd(ints, empirical_kdes, matching)

    ints_out = ints.astype(np.float32, copy=False) if return_ints else None
    return (beta_idx, rep_idx, ints_out, jsd_vec, elapsed, ess)


def _expand_params_subset(
    model: CostModel, params_subset: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    combos = list(model.param_combos())
    if not params_subset:
        return combos
    out: List[Dict[str, Any]] = []
    for combo in combos:
        if all(combo.get(k) == v for k, v in params_subset.items()):
            out.append(combo)
    if not out:
        raise KeyError(
            f"params_subset {params_subset} matched zero combos in {model.name}; "
            f"valid keys/values: "
            f"{ {k: model.params[k] for k in model.param_names} }"
        )
    return out


def sweep_jsd(
    *,
    reference: str = "mh",
    only: Optional[Iterable[str]] = None,
    n_ints_list: Iterable[int] = (7,),
    params_subset: Optional[Dict[str, Any]] = None,
    jobs: int = 1,
    redo: bool = False,
    nrep: int = _NREP_DEFAULT,
    n_scales: int = _N_SCALES_DEFAULT,
    bias_ints: bool = _BIAS_INTS_DEFAULT,
    sir_oversample: int = _SIR_OVERSAMPLE_DEFAULT,
    save_populations: bool = False,
) -> Dict[str, Dict[Tuple[str, str, int], np.ndarray]]:
    """For every enabled cost × routed hypothesis × (params_combo) × n_ints,
    run nrep chains over the active β grid and save the
    (n_st_matching, n_β, 2) mean/std-of-JSD array.

    `reference` selects which hypothesis tuple to iterate over:
      - `"mh"`     -> MH_default + MH_octave (legacy default)
      - `"h_only"` -> H_only_Vocal + H_only_Instrumental + H_only_Theory
                     (SIR with `uniform_simplex_constrained` reference)

    When `save_populations=True`, the per-(β, rep) populations are also
    written to `_cache/genpop_save/{cost}__{params}__{hyp}__n{N}__b{β}.npy`
    as each β finishes — the same layout `genpop_save` produces, so
    figure code can consume either source.

    Output JSD: one cache file per (cost, params_combo, hyp, n_ints) at
    `_cache/genpop_jsd/{cost}__{params_str}__{hyp}__n{N}.npy`.

    Returns a nested dict keyed by `(cost_name, params_str, hyp_name, n_ints)`.
    """
    if reference == "mh":
        hyp_tuple = _HYPS_FOR_MH
    elif reference == "h_only":
        hyp_tuple = _HYPS_FOR_H_ONLY
    else:
        raise ValueError(
            f"reference must be 'mh' or 'h_only', got {reference!r}"
        )

    costs = load_costs(include_disabled=False)
    if only is not None:
        only_set = set(only)
        unknown = sorted(only_set - costs.keys())
        if unknown:
            raise KeyError(f"unknown cost(s): {unknown}; known: {sorted(costs)}")
        costs = {k: v for k, v in costs.items() if k in only_set}

    hyps = load_hypotheses(include_disabled=True)
    for needed in hyp_tuple:
        if needed not in hyps:
            raise KeyError(f"models.yaml is missing hypothesis {needed!r}")

    beta_grid = genpop_beta_grid()

    out: Dict[str, Dict[Tuple[str, str, int], np.ndarray]] = {}
    sweep_t0 = time.time()
    chains_run = 0
    chain_max_elapsed = 0.0
    chain_max_label = ""
    low_ess_count = 0

    with stage("genpop_jsd"):
        for cost_name, cost_spec in costs.items():
            for hyp_name in hyp_tuple:
                model = compose(cost_spec, hyps[hyp_name])
                matching = _MATCHING_SCALE_TYPES[hyp_name]
                combos = _expand_params_subset(model, params_subset)

                for n_ints in n_ints_list:
                    n_ints = int(n_ints)

                    for combo in combos:
                        pstr = _params_str(model, combo)
                        cache_key = (
                            f"{cost_name}__{pstr}__{hyp_name}__n{n_ints}"
                            f""
                        )
                        cache_file = cache_path("genpop_jsd", cache_key, ext="npy")

                        if cache_file.exists() and not redo and not save_populations:
                            info(f"[genpop_jsd] using cache {cache_file.name}")
                            out.setdefault(cost_name, {})[(pstr, hyp_name, n_ints)] = \
                                np.load(cache_file)
                            continue

                        n_chains = len(beta_grid) * nrep
                        info(
                            f"[genpop_jsd] {cost_name} {pstr} × {hyp_name} "
                            f"n_ints={n_ints}: {len(beta_grid)} β × {nrep} reps "
                            f"= {n_chains} chains, jobs={jobs}, "
                            f"matching ScaleTypes={matching}, "
                            f"save_populations={save_populations}"
                        )

                        # Pre-slice the score table once per cell so workers
                        # don't have to re-load it from disk per chain.
                        score_row = _score_row_for(model, combo)

                        jobs_list = [
                            (model, combo, float(beta), bi, n_ints,
                             hyp_name, n_scales, bias_ints, sir_oversample,
                             r, score_row, True, bool(save_populations))
                            for bi, beta in enumerate(beta_grid)
                            for r in range(nrep)
                        ]

                        # Per-rep JSD buffer: (n_β, nrep, n_st_matching).
                        jsd_per_rep = np.full(
                            (len(beta_grid), nrep, len(matching)),
                            np.nan, dtype=float,
                        )

                        # Per-β population buffers, allocated lazily and
                        # written+freed as soon as nrep reps complete for
                        # that β.  Worst-case footprint is bounded by the
                        # number of β's with at least one rep still in
                        # flight (≈ jobs in practice).
                        pops_pending: Dict[int, Tuple[np.ndarray, int]] = {}

                        def _accumulate(bi, ri, ints_out, jsd_vec, elapsed, ess):
                            nonlocal chains_run, chain_max_elapsed
                            nonlocal chain_max_label, low_ess_count
                            jsd_per_rep[bi, ri, :] = jsd_vec
                            chains_run += 1
                            if elapsed > chain_max_elapsed:
                                chain_max_elapsed = elapsed
                                chain_max_label = (
                                    f"{cost_name} {pstr} "
                                    f"β={beta_grid[bi]:.3g} rep={ri} "
                                    f"hyp={hyp_name} n={n_ints}"
                                )
                            ess_txt = (
                                f" ess={ess:.1f}"
                                if np.isfinite(ess) else ""
                            )
                            info(
                                f"  [chain] {cost_name} {pstr} "
                                f"β={beta_grid[bi]:.3g} rep={ri} "
                                f"jsd={jsd_vec.round(4).tolist()} "
                                f"elapsed={elapsed:.2f}s{ess_txt}"
                            )
                            if np.isfinite(ess) and ess < _SIR_ESS_WARN:
                                low_ess_count += 1
                                info(
                                    f"  [WARN] low ESS ({ess:.1f} < "
                                    f"{_SIR_ESS_WARN:g}) at {cost_name} "
                                    f"{pstr} β={beta_grid[bi]:.3g} "
                                    f"rep={ri} hyp={hyp_name} -- raise "
                                    f"--sir-oversample to stabilise."
                                )
                            if save_populations and ints_out is not None:
                                if bi not in pops_pending:
                                    pops_pending[bi] = (
                                        np.full(
                                            (nrep, n_scales, n_ints),
                                            np.nan, dtype=np.float32,
                                        ),
                                        0,
                                    )
                                buf, cnt = pops_pending[bi]
                                if ints_out.shape == (n_scales, n_ints):
                                    buf[ri] = ints_out
                                else:
                                    info(
                                        f"  [warn] β={beta_grid[bi]:.3g} "
                                        f"rep={ri} got shape={ints_out.shape}, "
                                        f"expected ({n_scales},{n_ints}); "
                                        f"leaving NaN"
                                    )
                                cnt += 1
                                pops_pending[bi] = (buf, cnt)
                                if cnt == nrep:
                                    beta_label = _beta_str(
                                        float(beta_grid[bi]), beta_grid,
                                    )
                                    save_key = (
                                        f"{cost_name}__{pstr}__{hyp_name}"
                                        f"__n{n_ints}__b{beta_label}"
                                        f""
                                    )
                                    save_file = cache_path(
                                        "genpop_save", save_key, ext="npy",
                                    )
                                    if save_file.exists() and not redo:
                                        info(
                                            f"  [save_populations] keeping "
                                            f"existing {save_file.name}"
                                        )
                                    else:
                                        save_file.parent.mkdir(
                                            parents=True, exist_ok=True,
                                        )
                                        np.save(save_file, buf)
                                        info(
                                            f"  [save_populations] wrote "
                                            f"{save_file.name}: "
                                            f"shape={buf.shape}"
                                        )
                                    del pops_pending[bi]

                        t0 = time.time()
                        if jobs <= 1:
                            for cell in jobs_list:
                                _accumulate(*_chain_worker(cell))
                        else:
                            with Pool(jobs) as pool:
                                for result in pool.imap_unordered(
                                    _chain_worker, jobs_list,
                                    chunksize=max(1, len(jobs_list) // (jobs * 4)),
                                ):
                                    _accumulate(*result)

                        if pops_pending:
                            info(
                                f"  [warn] {len(pops_pending)} β-buffers "
                                f"did not reach nrep={nrep} reps -- "
                                f"populations for those β not saved."
                            )

                        # Aggregate over reps -> (n_st, n_β, 2): (mean, std).
                        # jsd_per_rep is (n_β, nrep, n_st); transpose to
                        # (n_st, n_β, nrep) then collapse rep axis.
                        per_st = np.transpose(jsd_per_rep, (2, 0, 1))
                        mean_arr = np.nanmean(per_st, axis=-1)
                        std_arr = np.nanstd(per_st, axis=-1)
                        jsd_arr = np.stack([mean_arr, std_arr], axis=-1).astype(np.float32)

                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        np.save(cache_file, jsd_arr)
                        elapsed_cell = time.time() - t0
                        info(
                            f"  [done] saved {cache_file.name}: "
                            f"shape={jsd_arr.shape}, cell_wall={elapsed_cell:.1f}s"
                        )
                        out.setdefault(cost_name, {})[(pstr, hyp_name, n_ints)] = jsd_arr

    total = time.time() - sweep_t0
    summary = (
        f"[genpop_jsd] sweep complete: {chains_run} chains run, "
        f"total wall={total:.1f}s, "
        f"slowest chain={chain_max_elapsed:.2f}s [{chain_max_label}]"
    )
    if low_ess_count:
        summary += f", low-ESS chains={low_ess_count}"
    info(summary)
    return out


# ---------------------------------------------------------------------------
# genpop_save -- per-cell population save.
#
# Stores the raw nrep × n_scales populations (vs. genpop_jsd's
# aggregates).  One file per (cost, params, hyp, n_ints, β) cell at
# `_cache/genpop_save/{cost}__{params}__{hyp}__n{N}__b{β}.npy`.
#
# Three β-selection modes:
#   * caller passes `beta`         -> save one cell at that literal β
#   * caller passes `beta_index`   -> save one cell at beta_grid[index]
#   * neither given                -> auto: read `_cache/genpop_jsd/` and
#                                     save one cell per matching ScaleType
#                                     at its argmin-β (collisions skipped)
# ---------------------------------------------------------------------------

def _beta_str(beta: float, beta_grid: np.ndarray) -> str:
    """Format `beta` with the fewest sig figs that keep `beta_grid` distinct.

    Filename tokens want to round-trip back to a specific β cell, so we
    pick the smallest precision at which every grid entry serialises to
    a unique string and reuse it for `beta`.
    """
    grid = np.asarray(beta_grid, dtype=float)
    for digits in range(1, 13):
        labels = [f"{b:.{digits}g}" for b in grid]
        if len(set(labels)) == len(grid):
            return f"{float(beta):.{digits}g}"
    return f"{float(beta):.13g}"


def _resolve_params(model: CostModel, params: Dict[str, Any]) -> Dict[str, Any]:
    """Return the canonical combo dict for `params`, validated against `model`."""
    missing = [k for k in model.param_names if k not in params]
    if missing:
        raise KeyError(
            f"genpop_scale: params missing keys {missing}; "
            f"required: {list(model.param_names)}"
        )
    canonical = {k: params[k] for k in model.param_names}
    combos = list(model.param_combos())
    if canonical not in combos:
        raise KeyError(
            f"genpop_scale: params {canonical} not in {model.name} grid; "
            f"valid values: {{k: model.params[k] for k in {list(model.param_names)}}}"
        )
    return canonical


def _save_one_cell(
    *,
    model: CostModel,
    cost: str,
    params: Dict[str, Any],
    hypothesis: str,
    n_ints: int,
    beta: float,
    beta_label: str,
    nrep: int,
    n_scales: int,
    bias_ints: bool,
    sir_oversample: int,
    jobs: int,
    redo: bool,
):
    """Run nrep chains at one (cost × params × hyp × n_ints × β) cell
    and write the population array to `_cache/genpop_save/`.

    Dispatches MH vs SIR via `_chain_worker` (see `_run_one_chain`).
    Reused by both the explicit and auto code paths of `genpop_save`.
    """
    pstr = _params_str(model, params)
    cache_key = (
        f"{cost}__{pstr}__{hypothesis}__n{n_ints}__b{beta_label}"
    )
    cache_file = cache_path("genpop_save", cache_key, ext="npy")

    if cache_file.exists() and not redo:
        info(f"[genpop_save] using cache {cache_file.name}")
        return cache_file

    score_row = _score_row_for(model, params)
    jobs_list = [
        (model, params, float(beta), 0, n_ints, hypothesis,
         int(n_scales), bool(bias_ints), int(sir_oversample),
         r, score_row, False, True)
        for r in range(int(nrep))
    ]

    pops = np.full((int(nrep), int(n_scales), n_ints), np.nan, dtype=np.float32)

    info(
        f"[genpop_save] {cost} {pstr} × {hypothesis} "
        f"n_ints={n_ints} β={beta_label}: "
        f"{nrep} reps × {n_scales} scales, jobs={jobs}"
    )
    t0 = time.time()
    low_ess_count = 0

    def _store(_bi, ri, ints, _jsd, elapsed, ess):
        nonlocal low_ess_count
        if ints is not None and ints.ndim == 2 \
                and ints.shape == (n_scales, n_ints):
            pops[ri] = ints
        else:
            shape = None if ints is None else ints.shape
            info(
                f"  [warn] rep={ri} got shape={shape}, "
                f"expected ({n_scales},{n_ints}); leaving NaN"
            )
        ess_txt = f" ess={ess:.1f}" if np.isfinite(ess) else ""
        info(
            f"  [chain] {cost} {pstr} β={beta_label} rep={ri} "
            f"elapsed={elapsed:.2f}s{ess_txt}"
        )
        if np.isfinite(ess) and ess < _SIR_ESS_WARN:
            low_ess_count += 1
            info(
                f"  [WARN] low ESS ({ess:.1f} < {_SIR_ESS_WARN:g}) -- "
                f"raise --sir-oversample to stabilise."
            )

    if jobs <= 1:
        for cell in jobs_list:
            _store(*_chain_worker(cell))
    else:
        with Pool(jobs) as pool:
            for result in pool.imap_unordered(
                _chain_worker, jobs_list,
                chunksize=max(1, len(jobs_list) // (jobs * 4)),
            ):
                _store(*result)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_file, pops)
    info(
        f"  [done] saved {cache_file.name}: shape={pops.shape}, "
        f"wall={time.time() - t0:.1f}s"
        + (f", low-ESS={low_ess_count}" if low_ess_count else "")
    )
    return cache_file


def _lookup_argmin_beta(
    *,
    cost: str,
    pstr: str,
    hypothesis: str,
    n_ints: int,
    beta_grid: np.ndarray,
) -> Dict[str, Tuple[float, float, int]]:
    """Read `_cache/genpop_jsd/` and return argmin-β per matching ScaleType.

    Returns {scale_type: (β_value, jsd_mean_at_argmin, β_index)}.
    Raises FileNotFoundError if the JSD cache is missing.
    """
    cache_key = f"{cost}__{pstr}__{hypothesis}__n{n_ints}"
    path = cache_path("genpop_jsd", cache_key, ext="npy")
    if not path.exists():
        raise FileNotFoundError(
            f"missing genpop_jsd cache: {path}\n"
            f"run: python pipeline.py genpop_jsd --only {cost} "
            f"--n-ints {n_ints} (and supply --params if needed)"
        )
    jsd_arr = np.load(path)
    matching = _MATCHING_SCALE_TYPES[hypothesis]
    if jsd_arr.ndim != 3 or jsd_arr.shape[0] != len(matching) \
            or jsd_arr.shape[1] != len(beta_grid):
        raise ValueError(
            f"genpop_jsd cache {path.name} has shape {jsd_arr.shape}, "
            f"expected ({len(matching)}, {len(beta_grid)}, 2)"
        )
    out: Dict[str, Tuple[float, float, int]] = {}
    for i, st in enumerate(matching):
        means = jsd_arr[i, :, 0]
        if not np.isfinite(means).any():
            raise ValueError(
                f"all JSD-mean values NaN for {cost} × {hypothesis} "
                f"params={pstr} ScaleType={st}"
            )
        bi = int(np.nanargmin(means))
        out[st] = (float(beta_grid[bi]), float(means[bi]), bi)
    return out


def genpop_save(
    *,
    cost: str,
    params: Dict[str, Any],
    hypothesis: str,
    n_ints: int,
    beta: Optional[float] = None,
    beta_index: Optional[int] = None,
    nrep: int = _NREP_DEFAULT,
    n_scales: int = _N_SCALES_DEFAULT,
    bias_ints: bool = _BIAS_INTS_DEFAULT,
    sir_oversample: int = _SIR_OVERSAMPLE_DEFAULT,
    jobs: int = 1,
    redo: bool = False,
) -> List:
    """Generate and cache populations for one (cost × params × hyp)
    × n_ints.  Dispatches MH (legacy `ScaleGenerator`) for MH_* hypotheses
    and SIR (cost-weighted `uniform_simplex_constrained` draws) for
    `H_only_*` hypotheses -- see `_run_one_chain` for the split.
    `sir_oversample` controls SIR's raw draw pool (`n_draws =
    sir_oversample * n_scales`).

    β is chosen by one of three modes:

      * `beta` given            -> save one cell at that literal β
      * `beta_index` given      -> save one cell at beta_grid[index]
      * neither given           -> auto: read `_cache/genpop_jsd/` and
                                   save one cell per matching ScaleType
                                   at its argmin-β

    Passing both `beta` and `beta_index` raises ValueError.

    Output: `_cache/genpop_save/{cost}__{params}__{hyp}__n{N}__b{β}.npy`
    of shape `(nrep, n_scales, n_ints)` in float32 per saved cell.  Auto
    mode prints the chosen β per ScaleType before running; if two
    ScaleTypes resolve to the same β, the second is skipped (same file).
    Returns the list of saved (or reused) cache paths.
    """
    if beta is not None and beta_index is not None:
        raise ValueError(
            "genpop_save: pass at most one of `beta` or `beta_index`; "
            "omit both to auto-pick argmin-β per matching ScaleType."
        )

    costs = load_costs(include_disabled=False)
    if cost not in costs:
        raise KeyError(f"unknown cost {cost!r}; known: {sorted(costs)}")
    hyps = load_hypotheses(include_disabled=True)
    if hypothesis not in hyps:
        raise KeyError(
            f"unknown hypothesis {hypothesis!r}; known: {sorted(hyps)}"
        )
    if hypothesis not in _MATCHING_SCALE_TYPES:
        raise KeyError(
            f"hypothesis {hypothesis!r} not routable for genpop_save; "
            f"expected one of {sorted(_MATCHING_SCALE_TYPES)}"
        )

    model = compose(costs[cost], hyps[hypothesis])
    combo = _resolve_params(model, params)
    pstr = _params_str(model, combo)
    n_ints = int(n_ints)

    beta_grid = genpop_beta_grid().astype(float)

    explicit = (beta is not None) or (beta_index is not None)
    saved = []
    with stage("genpop_save"):
        if explicit:
            if beta_index is not None:
                bi = int(beta_index)
                if not (0 <= bi < len(beta_grid)):
                    raise IndexError(
                        f"beta_index={bi} out of range [0,{len(beta_grid)})"
                    )
                beta_val = float(beta_grid[bi])
            else:
                beta_val = float(beta)
            beta_label = _beta_str(beta_val, beta_grid)
            info(
                f"[genpop_save] explicit β: {cost} {pstr} × {hypothesis} "
                f"n_ints={n_ints} β={beta_label}"
            )
            saved.append(_save_one_cell(
                model=model, cost=cost, params=combo, hypothesis=hypothesis,
                n_ints=n_ints, beta=beta_val, beta_label=beta_label,
                nrep=nrep, n_scales=n_scales, bias_ints=bias_ints,
                sir_oversample=sir_oversample, jobs=jobs, redo=redo,
                
            ))
        else:
            matching = _MATCHING_SCALE_TYPES[hypothesis]
            info(
                f"[genpop_save] auto-β for {cost} {pstr} × {hypothesis} "
                f"n_ints={n_ints}: matching ScaleTypes={list(matching)}"
            )
            argmin_by_st = _lookup_argmin_beta(
                cost=cost, pstr=pstr, hypothesis=hypothesis,
                n_ints=n_ints, beta_grid=beta_grid, 
            )
            for st in matching:
                beta_val, jsd_val, bi = argmin_by_st[st]
                info(
                    f"  [plan] ScaleType={st}: argmin-β = "
                    f"{_beta_str(beta_val, beta_grid)} "
                    f"(β_index={bi}, JSD_mean={jsd_val:.4f})"
                )
            seen: Dict[str, str] = {}
            for st in matching:
                beta_val, _, _ = argmin_by_st[st]
                beta_label = _beta_str(beta_val, beta_grid)
                if beta_label in seen:
                    info(
                        f"  [reuse] ScaleType={st}: β={beta_label} matches "
                        f"{seen[beta_label]} -- single file covers both"
                    )
                    continue
                seen[beta_label] = st
                saved.append(_save_one_cell(
                    model=model, cost=cost, params=combo, hypothesis=hypothesis,
                    n_ints=n_ints, beta=beta_val, beta_label=beta_label,
                    nrep=nrep, n_scales=n_scales, bias_ints=bias_ints,
                    sir_oversample=sir_oversample,
                    jobs=jobs, redo=redo, 
                ))
    return saved
