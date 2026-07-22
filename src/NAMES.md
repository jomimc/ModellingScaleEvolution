# Naming: paper ↔ code

Quick reference mapping the paper's terminology to the code's shorthand, plus
the one sign-convention seam a reader needs to know about.

## Vocabulary

| Code | Paper / meaning |
|------|-----------------|
| `fitness` | A per-scale **score** $F(S)$ that a force assigns to a scale (**higher = better**), *before* selection strength. The code used to call this `cost`; the paper calls it fitness. A model's likelihood is `exp(β · fitness)`; a composite model sums the strength-weighted fitness components of its forces. |
| `β` (`beta`) | The **selection strength** — a separate multiplier on a fitness, not part of the fitness itself. For the H/I force it is the swept `β`; for Interval Spacing it is `L`, for Motor Constraint `1/I0`. |
| `hi_model` / `hi_fitness` | A harmonicity/interference **model** — the H/I "model" hyperparameter (`H_GP`, `I_HK`, …). It scores an interval; its scale-average is *one* β-free fitness component. **It is a component of a fitness, not a fitness itself.** Formerly "cost function". |
| `FitnessModel`, `fitness_functions/` | The model dataclass and its registry package (formerly `CostModel`, `cost_functions/`). |

## Model shorthands (code ↔ paper)

Authoritative map in code: `figs/_common.py::MODEL_LABELS`.

| Code | Paper |
|------|-------|
| `M_only` | Melody |
| `IS_only` | Interval Spacing |
| `H_only` | Harmonicity / Interference (H/I alone) |
| `H_IS` | Harmony |
| `MH_simplex` | Full |

## Harmonicity/interference models — the `hi_model`s (code ↔ paper)

These are the H/I **models** selected by `--fitness` (a shorthand flag name); each
is one β-free component of a model's fitness, not a fitness in its own right.
Authoritative map in code: `figs/_common.py::FITNESS_LABELS`.

| Code | Paper |
|------|-------|
| `H_GP` | Gill-Purves |
| `H_GFO` | Octave-Fifth |
| `H_HP` | Milne-Harrison-Pearce |
| `I_HK` | Hutchinson-Knopoff |
| `I_SE` | Sethares |
| `I_BE` | Berezovsky |

## Sign-convention seam (important)

The paper maximises **fitness** (higher = better). The code carries this in two
numerically identical forms:

- **Pure-Python path** (`scoring`, `kernels`, `z_estimator`, `per_scale_evidence/*`,
  `step_density`, `scale_degree_density`, `nulls/scorer`): true fitness — integrand
  `exp(+β · fitness)`, `fitness_sign = +1`.
- **C++ backend** (`src/cpp/`) + its export manifests + the **deprecated** genpop
  (`generate_populations.py`, `population_experiments.py`, `population_cache.py`):
  the equivalent **energy** form — `fitness_sign = -1`, so the stored value is
  `energy = -score` and the integrand is `exp(-β · energy) ≡ exp(+β · fitness)`.
  `log Z` and `δ log P` are invariant under this, so both paths produce identical
  numbers.

**Rule:** never "fix" a `-β` to `+β` in the C++ or genpop code — the sign lives in
`fitness_sign`, not in the exponent.

## Known follow-up

All-caps constant identifiers and capitalised prose ("Cost" → "Fitness") have been
unified. The code is now consistent throughout.
