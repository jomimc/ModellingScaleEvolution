"""Stage 5: per-empirical-scale log densities under each model.

For every empirical scale ``S_i`` (with ScaleType ``T_i``, n_ints
``N_i``, scale range ``R_i = sum(S_i)``), each per-model wrapper here
computes::

    e_MH:      log p_MH(S_i; β, params)      = +β · fitness(S_i, p)
                                              − log Z_MH(β, p, N_i)
    e_H_only:  log p_H_only(S_i; β, params)  = +β · fitness(S_i, p)
                                              − log V_cell(T_i, N_i)
                                              − log Z_H_only(β, p, N_i)
    e_H_IS:    log p_H_IS(S_i; β, params)    = +β · fitness(S_i, p)
                                              + Σ_j log L_IS(S_i,j; σ, L)
                                              − log V_cell(T_i, N_i)
                                              − log Z_H_IS(β, p, N_i)
    e_M_only:  log p_M_only(S_i; source)     = Σ_j log P_E(S_i,j; source)
                                              − log V_cell(T_i, N_i)
                                              − log Z_M_only(T_i, N_i, source)

``log V_cell`` is cell-level (constant across scales of the same
``(T_i, N_i)``): ``log V(1200, N_i)`` analytically for Theory,
``log V_pooled`` over the empirical R bootstrap pool for V/I. These V
terms cancel exactly in any H/M log-likelihood ratio, but each model's
evidence is reported with V included so the per-scale arrays are valid
log densities in their own right.

MH does **not** include a ``log p_E_step(S)`` term per scale — this
follows the legacy convention. In the m_vs_mh ("MH vs M_only")
direct-ratio LR the step density appears identically on both sides and
cancels; the rewrite preserves this contract.

Cells outside a model's scope (e.g. MH_octave applied to V/I scales)
get ``NaN`` rows so the per-scale array is the same shape across all
models for a given dataset.

Results are not cached — they are recomputed on every call from the
cached Z and empirical fitnesses (no MC involved, fast enough to skip).

Shape: ``(n_emp_scales, n_β, *param_shape)`` for fitness-based models,
``(n_emp_scales,)`` for M_only. Scales are ordered as in
``scales.load_all_scales()``.
"""
