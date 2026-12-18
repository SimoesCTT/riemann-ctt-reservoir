# V8 protocol — multi-segment validation for Lorenz stability
# (written before running test seeds, 2026-12-18; local only, no release)

Americo's direction (2026-12-18 ~04:52 SGT): "Continue with our AI
take it all the way". V7 shipped as v0.5.0; its named next step was
multi-segment validation / stability penalty for Lorenz, not more
evals. This experiment runs that step locally. Nothing is pushed,
published, or posted from V8; shipping as v0.6.0 is a separate
decision after results.

## Problem being tested
V7 (1+1)-ES on Lorenz seed 152: validation NRMSE 0.094 -> test
2.258 (mean 0.547 vs median 0.372 over seeds 151-160). Hill-climbing
on a single 500-step validation segment selected a theta that fits
that regime and explodes on the test regime. CMA-ES (population)
had no catastrophic seed (mean 0.375) but still lost Lorenz to
LSTM (0.196). V8 does not try to beat LSTM; it tests whether the
validation objective itself can be made stability-aware.

## Hypothesis
Penalising the worst segment/fold across several pre-test regimes,
instead of scoring one 500-step validation block, selects theta
whose reservoir features + ridge readout generalise across regimes.
Prediction: fewer/no catastrophic test seeds (NRMSE > 1.0), lower
worst-seed test NRMSE, at little or no cost to mean/median.

## Fixed from V7 (no changes)
Theta 53 dims (48 log-frequency offsets, bound +-0.7; 5 global
log-scales, bound +-1; phase dropped), theta=0 is the frozen
reservoir and is included in every budget. Splits: washout 200,
train 1500, validation 500, test 1000, series 3200. Ridge
lambda=1e-3, train rows stride-2 at every objective evaluation.
Final score: ridge refit on train+validation, test NRMSE.
Budget **121 objective evaluations** per job, exactly as V7.
Evo sigma0=0.15, CMA sigma0=0.20 (both frozen from V7 tuning).
Fresh test seeds **161-170** (10; untouched by V1-V7).
Common random numbers: optimiser seed depends only on
(optimiser, seed), identical across objective variants, so
single-vs-multi comparisons are paired in both data and RNG stream.

## Variants (Lorenz primary)
Pre-test labelled region = features[0..2000] (targets y[200..2200]),
split into 4 contiguous blocks B1..B4 of 500. V7 objective trains
the readout on B1-B3 and validates on B4.

- `evo11`, `cma`: single-segment baselines, V7 objective exactly
  (validation MSE / train variance).
- `evo_ms5`, `cma_ms5`: same readout training (B1-B3); B4 split
  into 5 contiguous segments of 100; segment score = segment MSE /
  train variance (so mean of segments = V7 objective exactly);
  objective = mean_seg + 0.5 * worst_seg.
- `evo_cv4`, `cma_cv4`: 4-fold blocked cross-validation over
  B1..B4; fold k trains readout on the other 3 blocks (stride-2,
  same row count as V7) and validates on block k; fold score =
  fold MSE / variance of all pre-test targets y[200..2200]
  (common denominator across folds); objective =
  mean_fold + 0.5 * worst_fold.
- `frozen`: theta=0 reference, same seeds/splits.

Lambda=0.5 and K (5 segments / 4 folds) are fixed a priori, not
tuned: worst segment/fold then carries ~47-50% of total objective
weight. No lambda/K tuning on any seed, so no tuning-seed leakage
question arises. Reservoir features are computed once per
evaluation and shared across folds/segments; only ridge refits
multiply, so budget in evaluations is matched (wall time per eval
is somewhat higher for cv4; reported, not hidden).

Declared limitations of cv4: readout training for a fold includes
blocks later in time than the validation block. Features are
causal and no test data is touched, but this is blocked CV for
theta stability selection, not a forecasting-honest rolling-origin
estimate. ms5 is the forecasting-honest cheap ablation (validation
strictly after training, as V7).

Non-finite guard (all variants): a non-finite segment/fold MSE is
mapped to objective 1e6 instead of propagating NaN. This only
changes behaviour where V7's objective was NaN (undefined /
CMA sort panic risk); finite objectives are bit-identical to V7
for the baselines.

Reporting-only extra: plain V7 validation NRMSE at the selected
theta is computed once after selection for val-vs-test gap
reporting. It is not used for selection and not counted in the
121-eval budget.

## Sanity check (NARMA + memory, no-regression)
Winner = multi-segment variant with lowest Lorenz test mean
(tie-break: lower median, then cv4 over ms5, then evo over cma).
Winner and its matched single-segment baseline are then run on
NARMA-10 and delay-15 memory, seeds 161-170, budget 121, same
protocol. This is a regression check on tasks where the reservoir
already beats LSTM/GRU 10/10, not independent confirmation of the
Lorenz claim. Mackey-Glass is omitted (V7 tie, least informative
for stability) to keep compute bounded.

## Success criteria (pre-registered)
Primary comparison: cv4 vs matched single-segment baseline, per
optimiser, Lorenz seeds 161-170. Catastrophe = test NRMSE > 1.0.

- SUPPORTED: for at least one optimiser, cv4 has 0/10
  catastrophes AND mean <= baseline mean AND median <= 1.10x
  baseline median AND max <= baseline max.
- PARTIAL: some multi-segment variant (ms5 or cv4) has 0/10
  catastrophes and (mean <= 1.10x matched baseline OR max
  strictly below matched baseline max), but SUPPORTED is not met;
  or ms5 meets the SUPPORTED conditions but cv4 does not (claim
  then limited to the cheap split).
- FAILED: every multi-segment variant either has >=1 catastrophe
  or is >10% worse than its matched baseline on both mean and
  median.

Pre-declared caveat: if both baselines have 0 catastrophes on
these fresh seeds, catastrophe *prevention* is untested by this
run (nothing to prevent); the verdict then rests on mean/median/
max trade-offs and must say so. 10 seeds cannot estimate a rare
catastrophe rate precisely either way.

Ship-as-v0.6.0 recommendation requires SUPPORTED plus sanity
pass (winner mean within +10% relative of matched baseline on
both NARMA and memory, no catastrophes there). PARTIAL or FAILED
=> do not ship as a headline improvement.

## Reporting
Mean AND median, max, catastrophe count, per-seed Lorenz table,
paired wins and exact two-sided sign tests (descriptive; 9/10
needed for p<0.05 at n=10, so significance is not the success
gate for a stability intervention). Honest verdict against the
criteria above; negative results as-is. No zeros-in-order claim,
no "new kind of AI" language (v4 verdict stands).

## Compute bound
~0.52 s per single-segment objective on this VM; Lorenz
6 variants x 10 seeds x 121 evals on 4 threads ~= 17 min;
sanity 2 variants x 2 tasks x 10 seeds ~= 11 min. Frozen
reference is 1 eval + final score per seed. Seed 999 may be used
for implementation smoke tests (objective identity vs V7,
timing) before test seeds; no design choices are tuned on it.

## Amendment 2026-12-18 (compute bound; before any multi-segment result)
This VM provides ~1.5 shared CPUs, not 4: measured objective
~0.52 s single / ~0.73 s cv4, so the full plan (Lorenz 60 jobs +
sanity 40 jobs) would take ~75 min wall, over the ~45 min bound.
Reduction, declared before seeing any ms5/cv4 result (only frozen
and 7/10 evo11 baseline Lorenz lines had printed when a runtime
restart killed the first batch; those are deterministic and were
re-run/verified):
- ms5 ablation (`evo_ms5`, `cma_ms5`) DROPPED. Primary comparison
  unchanged: `evo_cv4` vs `evo11` and `cma_cv4` vs `cma`, Lorenz
  seeds 161-170, budget 121. The PARTIAL clause's ms5 branch is
  moot; SUPPORTED/FAILED definitions otherwise stand, with
  "multi-segment variant" now meaning the two cv4 variants.
- Sanity check reduced to seeds 161-165 (5 seeds, budget 121,
  winner + matched baseline on NARMA + memory). Gross-regression
  check only; 5-seed means are noisy and will be reported as such.
- Winner selection unchanged among cv4 variants.
- Further bound (same amendment, measured ~1.46 effective CPUs):
  sanity runs only if the Lorenz verdict is SUPPORTED (the only
  case where shipping is on the table and regression matters),
  at seeds 161-164 (4 seeds). If PARTIAL/FAILED, sanity is
  skipped and stated as such; Lorenz primary keeps all 10 seeds.
