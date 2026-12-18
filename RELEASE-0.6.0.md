# Riemann-CTT Reservoir 0.6.0 — 2026-12-19
- New library API: `ReservoirEnsemble` — 4 reservoirs sharing
  one config/learned theta (internal seeds seed/+10000/+20000/
  +30000), each with validation-tail lambda-selected ridge
  readout, mean prediction. `fit` / `step` (continues from
  training series) / `predict_series` (reset + washout) /
  `lambdas` / `reset`.
- Evidence (PROTOCOL_V14 + RESULTS_V14, pre-registered,
  fresh seeds, paired vs single reservoir + fixed
  lambda=1e-3): frozen Lorenz 0.569 vs 0.632 (0.899x,
  wins 19/20), NARMA 0.216 vs 0.262, Mackey 0.016 vs
  0.067, memory 0.381 vs 0.432; with (1+1)-ES theta
  Lorenz 0.310 vs 0.426 (0.726x), NARMA 0.149 vs 0.177,
  memory 0.057 vs 0.079. 0 catastrophes. Gate was revised
  from single-seed max to p90 + max<=1.05x after V11-V13
  (documented in PROTOCOL_V14.md; V11-V13 FAIL verdicts
  stand under their gate).
- Lambda selection alone is not recommended: Lorenz tail
  catastrophes in V11-V13, evo max 0.933 in V14. The
  ensemble tames it. Fixed lambda=1e-3 badly
  over-regularises smooth tasks (Mackey 0.237x pooled).
- Cost: 4x reservoir runs + readouts vs single.
- One invalid NARMA series (seed 379, target diverges
  pre-model, all variants NaN) excluded/replaced under
  PROTOCOL_V14_AMENDMENT.md.
- 12/12 Rust tests, std-only, zero dependencies. Frozen
  single remains available; ensemble is opt-in.
- Claims unchanged: gamma distribution helps, zeros-in-order
  not claimed, not a new kind of AI, Lorenz still trails
  LSTM (V7 0.196, descriptive).
