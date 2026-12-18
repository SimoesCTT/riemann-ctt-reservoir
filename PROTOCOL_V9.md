# V9 protocol — 32-seed Lorenz catastrophe-rate test
# (written before running test seeds, 2026-12-18)

Americo approved running the existing Riemann workspace code
(2026-12-18 09:33 SGT) and chose the stronger test before shipping:
"Run 30+ seed test first". V8 (seeds 161-170) found cv4 improves
CMA-ES Lorenz mean/median/max but neither baseline catastrophised,
so catastrophe prevention was unproven. V9 measures the rate on
more fresh seeds.

## Fixed from V7/V8 (no changes)
Theta 53 dims (48 log-frequency offsets bound +-0.7; 5 global
log-scales bound +-1; phase dropped), theta=0 frozen included.
Splits washout 200 / train 1500 / validation 500 / test 1000,
series 3200. Ridge lambda=1e-3, stride-2 train rows per objective
evaluation. Final: ridge refit train+validation, test NRMSE.
Budget 121 objective evaluations per optimiser job. Evo
sigma0=0.15, CMA sigma0=0.20. Common random numbers per
(optimiser, seed). cv4 objective exactly as V8: 4 blocked folds
over pre-test blocks B1..B4, fold score MSE / var(y[200..2200]),
objective mean_fold + 0.5*worst_fold, non-finite -> 1e6.
Implementation: rust/examples/bench_v9.rs, a copy of bench_v8.rs
with only the output tag changed (V8 -> V9); no numerical change.
Seed 999 smoke only, no tuning on any seed.

## Primary test
Lorenz, fresh seeds **171-202 inclusive (32 seeds**, untouched by
V1-V8). Variants: frozen, evo11, evo_cv4, cma, cma_cv4.
Catastrophe = test NRMSE > 1.0. Report mean, median, max,
catastrophe count/rate, per-seed table, paired wins, exact
two-sided sign tests, plain-validation vs test gaps.

## Ship gate for v0.6.0 (pre-registered)
All of:
1. cv4 does not increase catastrophes vs matched single-segment
   baseline for either optimiser.
2. At least one cv4 variant improves or matches its matched
   baseline on mean AND max, with median <= 1.10x baseline median
   (no material median regression). Candidate = such a cv4
   variant with lowest Lorenz mean (tie: lower median, then evo).
3. Sanity: candidate vs its matched baseline on NARMA-10 and
   delay-15 memory, fresh seeds 203-212 (10 each), budget 121:
   no catastrophes and candidate mean <= 1.10x baseline mean on
   both tasks. (Sanity runs only if 1+2 pass; no fallback to the
   other cv4 variant if sanity fails.)
4. Library: cv4 objective exposed in crate API with a cv4-specific
   test; full Rust test suite passes.

If both single-segment baselines again have zero catastrophes,
v0.6.0 may still ship as a modest CMA/evo validation improvement
only if the gate passes, explicitly stating catastrophe
prevention was not demonstrated. No "stability fixed", no
zeros-in-order, no "new kind of AI" language (v4 verdict stands).
Lorenz vs LSTM (V7 0.196, different seeds) reported descriptively.

## Compute
128 Lorenz jobs (32x4 optimiser variants) + 32 frozen + up to
40 sanity jobs at ~0.52 s (single) / ~0.73 s (cv4) per objective
on ~1.46 effective CPUs: roughly 2-2.5 h wall. Runner is
restart-safe: per-(variant,task,seed) lines appended to
benchmarks/results_v9_*.txt, completed lines skipped on re-run.
