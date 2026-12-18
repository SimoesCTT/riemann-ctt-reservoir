# V11 protocol — readout-side variance reduction
# (written before running test seeds, 2026-12-19)

V9/V10 killed validation-objective changes (blocked-CV,
rolling-origin): both cost typical-case performance. V11 tests
two readout-side candidates that do not touch the perturbation
objective, theta, or reservoir dynamics. Both are cheap enough
to test on 20 fresh seeds x 4 tasks, unlike another 121-eval
optimiser variant.

## Candidates (vs shipped baseline)
Baseline: single reservoir (internal seed = task seed),
theta=0 frozen for Stage A, final ridge readout on
train+validation (2000 rows) with fixed lambda=1e-3
(`fit_fixed`), exactly the V7-V10 `final_score`.
1. `lamsel`: same single reservoir, final readout via
   `RidgeReadout::fit` (lambda chosen from
   [1e-6..1.0] by validation tail of the 2000 train+val rows,
   then refit on all 2000). This API already exists in the
   library but the V6-V10 harness bypassed it with fixed
   lambda. Cost: negligible.
2. `ens4`: mean prediction of 4 reservoirs sharing theta,
   internal seeds seed, seed+10000, seed+20000, seed+30000
   (gamma frequencies are seed-independent; w_in and forcing
   maps differ), each with its own fixed-lambda readout.
   Cost: 4x reservoir runs + readouts at inference/final fit.
`ens4_lamsel` is computed and reported as exploratory only;
it cannot pass the gate (no post-hoc combination shopping).

## Fixed from V7-V10
Tasks/splits: washout 200 / train 1500 / validation 500 /
test 1000, series 3200, final refit train+validation, test
NRMSE. Theta 53 dims where applicable. No tuning on any seed;
seed 999 smoke only (identity: single_fixed at theta=0 must
match bench_v10 frozen final_score path; ens4 member 1 ==
baseline reservoir).

## Stage A (primary, frozen)
Lorenz, NARMA-10, Mackey-Glass, delay-15 memory; fresh seeds
301-320 inclusive (20/task, untouched by V1-V10/phase runs).
All variants share the same series per (task, seed); paired
comparison. Report mean/median/max, catastrophes (>1.0),
paired wins, exact two-sided sign tests, chosen lambdas.

## Stage A gate (per candidate, pre-registered)
Pass iff ALL of:
- Lorenz mean <= 0.95x baseline mean, median <= baseline
  median, max <= baseline max, 0 catastrophes;
- Lorenz paired wins >= 12/20;
- NARMA/Mackey/memory mean each <= 1.05x baseline mean,
  0 catastrophes on every task.
The 0.95 Lorenz bar exists because ens4 costs 4x compute;
lamsel is held to the same bar to avoid candidate shopping.

## Stage B (only if a candidate passes Stage A)
Confirmatory with learned theta: (1+1)-ES, budget 121,
single-segment objective, sigma0=0.15, common random numbers
as V7-V10; fresh seeds 321-330, Lorenz + NARMA + memory.
Candidate applied only at final readout (ens4 members share
the learned theta). Pass iff: Lorenz mean <= baseline mean,
median <= 1.10x baseline median, max <= baseline max,
0 catastrophes; NARMA/memory mean <= 1.10x baseline.
Ship discussion only if Stage A AND Stage B pass. A Stage A
pass alone ships nothing (V8/V9 lesson).

## Claims discipline
No zeros-in-order, no "new kind of AI", no stability-fixed
language regardless of outcome. Lorenz vs LSTM (V7 0.196,
different seeds) descriptive only. If both candidates fail,
plain single/fixed-lambda stands and V11 joins V9/V10 as a
negative result; next candidates remain larger CMA budget,
per-task presets, real long series.
