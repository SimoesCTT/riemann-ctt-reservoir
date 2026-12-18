# V10 protocol — rolling-origin validation objective for Lorenz
# (written before running test seeds, 2026-12-18, daily run)

V9 (32 seeds) killed blocked-CV: cv4 cost typical-case
performance for both optimisers; plain (1+1)-ES single-segment
stays best (Lorenz mean 0.353). V8's own diagnosis named the
flaw: cv4 folds train on future blocks, so it is not
forecasting-honest. V10 tests the named successor:
rolling-origin (expanding-window, forward-only) validation.

## Fixed from V7-V9 (no changes)
Theta 53 dims (48 log-frequency offsets bound +-0.7; 5 global
log-scales bound +-1; phase dropped), theta=0 frozen included.
Splits washout 200 / train 1500 / validation 500 / test 1000,
series 3200. Ridge lambda=1e-3, stride-2 train rows per
objective evaluation. Final: ridge refit train+validation,
test NRMSE. Budget 121 objective evaluations per optimiser
job. Evo sigma0=0.15, CMA sigma0=0.20. Common random numbers
per (optimiser, seed). Lambda=0.5 worst-segment weight, fixed
a priori (same as V8/V9, never tuned).

## New objective: rolling-origin (ro)
Pre-test region in 4 blocks of 500 (feats indices; feats[i]
pairs with y[i+200]). Three forward folds, readout always
trained only on past blocks:
- fold 1: train B1 (0-500),        validate B2 (500-1000)
- fold 2: train B1+B2 (0-1000),    validate B3 (1000-1500)
- fold 3: train B1+B2+B3 (0-1500), validate B4 (1500-2000)
Fold score = MSE / var(y[200..2200]) (common denominator, as
cv4). Objective = mean_fold + 0.5 * worst_fold. Non-finite
fold -> objective 1e6. Note fold 3 is the V7 single segment
(up to denominator); folds 1-2 add earlier-regime evidence
without future leakage. Implementation:
rust/examples/bench_v10.rs (copy of bench_v9.rs + Ro mode +
evo_ro/cma_ro variants; output tag V10). Seed 999 smoke only,
no tuning on any seed.

## Primary test
Lorenz, fresh seeds **213-222 inclusive (10 seeds**, untouched
by V1-V9; 203-212 were V9's unrun sanity reservation and stay
unused). Variants: frozen, evo11, evo_ro, cma, cma_ro.
Catastrophe = test NRMSE > 1.0. Report mean, median, max,
catastrophe count, per-seed table, paired wins, exact
two-sided sign tests, plain-validation vs test gaps.
Baselines evo11/cma re-run on the same seeds with common
random numbers (paired comparison, not cross-seed).

## Decision rule (pre-registered)
- SUPPORTED for an optimiser iff its ro variant has: 0
  catastrophes, mean <= matched single baseline mean, median
  <= 1.10x baseline median, max <= baseline max.
- If SUPPORTED for either optimiser: run sanity (candidate vs
  matched baseline, NARMA-10 + delay-15 memory, fresh seeds
  223-232, budget 121; pass = no catastrophes and candidate
  mean <= 1.10x baseline on both) before any ship discussion.
  A 10-seed Lorenz pass alone does NOT ship v0.6.0; V9 showed
  a 10-seed validation-objective win can be a fluctuation, so
  shipping additionally needs a 30+ seed confirmatory Lorenz
  run. This run's ceiling is "promising, confirm next".
- If neither SUPPORTED: rolling-origin joins cv4 as a
  negative result; plain single-segment stands; next
  candidates per V9 (larger CMA budget, per-task presets,
  real long series).
- No "stability fixed", no zeros-in-order, no "new kind of
  AI" language regardless of outcome. Lorenz vs LSTM (V7
  0.196, different seeds) descriptive only.

## Compute
40 optimiser jobs + 10 frozen at ~0.5-0.75 s/objective eval,
121 evals/job, 4 threads on ~1.46 effective CPUs: roughly
35-45 min wall. Runner restart-safe like V9: lines appended
to benchmarks/results_v10_lorenz.txt, completed lines skipped.
