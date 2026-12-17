# V7 protocol — larger direct Phase B, CMA-ES, LSTM/GRU baselines
# (written before running test seeds, 2026-12-18)

Americo's directions: keep developing after v6 perturbation learning;
**phase offsets are dropped** (v6: phase-only perturbation did almost
nothing). V7 theta is frequency/global only. No phase-only variant, no
phase coordinates in theta at all.

## Theta (53 dims, theta=0 is exactly the frozen v0.2 reservoir)
- 48 per-oscillator log-frequency offsets (freq *= exp(offset), bound ±0.7)
- 5 global log-scales: input gain, forcing gain, field alpha,
  field weight, Q factor (bound ±1)
`Config.phase_offsets` remains in the API for compatibility but is
unused by V7 (all zero).

## Splits (identical to V6, every variant incl. LSTM/GRU)
Washout 200, ridge/train 1500, validation 500 (perturbation objective /
selection / early stopping only), test 1000 (untouched until final
scoring). Series length 3200. Tasks: NARMA-10, Mackey-Glass +10,
Lorenz x->z+5, delay-15 memory. Fresh seeds **151-160** (10; V6 used
131-150). Objective: validation MSE / train variance, ridge refit
(fixed lambda=1e-3, train rows stride-2) at every evaluation, exactly
as V6. Final reservoir score: ridge refit on train+validation,
lambda=1e-3, test NRMSE. Best-on-validation checkpoint returned,
theta=0 included in every budget.

## Direct full-reservoir perturbation (larger Phase B)
Budget **121 objective evaluations** per job (~3x V6 Phase B's 41),
directly on the full reservoir (no osc transfer):
- `evo11`: (1+1)-ES, sigma0=0.15 (V6 seed-999 tuned), all 53 coords.
- `cma`: full CMA-ES (Hansen equations, Jacobi eigendecomposition,
  std-only Rust), population lambda=4+floor(3 ln 53)=15, mu=7,
  samples clamped to bounds, best-evaluated checkpoint. Sigma0 tuned
  on seed 999 only (osc-mode proxy, budget 301, sigma in
  {0.05, 0.10, 0.20}, chosen by mean validation NRMSE over 4 tasks),
  then frozen. Amendment with chosen sigma declared before test seeds.
- `random`: random-search control, freq offsets N(0,0.2), global
  N(0,0.3), clamped, same budget. If evo/CMA do not beat random, the
  gain is selection, not learning.
- `frozen_full`: theta=0 baseline, same seeds/splits.

## LSTM / GRU baselines (numpy, benchmarks/lstm_gru_v7.py)
Same series (dumped by bench_v7 from the Rust task generators, so
identical data), same splits. Input and target standardised by
train-segment statistics. Adam, gradient clip 1.0, truncated BPTT
chunk 64 with state carried across chunks (detached), washout 200
warmup with no loss, max 60 epochs, early stopping patience 8 on
validation NRMSE. After early stopping, retrain on train+validation
for the selected number of epochs from the same initialisation
(mirroring the reservoir's train+val ridge refit), then test.
Hyper-parameters tuned on seed 999 only: hidden in {32,64}, lr in
{0.003,0.01}, per cell type, chosen by mean validation NRMSE over
4 tasks, then frozen. Amendment declared before test seeds.
Parameter counts and wall times reported; compute is NOT matched
between reservoir perturbation and gradient training, and no
compute-matched claim will be made.

## Speed change (declared)
SpectralField derivative fields are computed with exact real spectral
differentiation matrices instead of 18 inverse DFTs per step
(mathematically identical for the dealias-masked state; verified
against pre-change golden feature checksums to <1e-9 relative).
This changes floating-point summation order only. It exists so the
121-eval direct-full budget is feasible on this VM.

## Success criteria (pre-registered)
- CMA-ES SUPPORTED as the better optimiser here: beats evo11 paired
  sign-test p<0.05 on >=3/4 tasks AND beats random on >=2/4.
  PARTIAL: beats random >=2/4 but not evo11. FAILED otherwise.
  Note CMA gets only 8 generations at this budget in 53 dims; a
  failure is a budget-regime result, not a general CMA verdict.
- Freq/global-only learning SUPPORTED: best of evo11/CMA beats
  frozen_full paired p<0.05 on >=3/4 tasks and random on >=2/4
  (i.e. dropping phase did not kill perturbation learning).
- Reservoir vs LSTM/GRU: claim reservoir superiority only if the
  best reservoir variant beats BOTH LSTM and GRU paired p<0.05 on
  >=3/4 tasks. Otherwise report the actual pecking order per task.
Report means, paired wins, exact two-sided sign tests, val-vs-test
gap. No "new kind of AI" language; v4 verdict stands. Negative
results reported as-is.

## Amendment 2026-12-18 (after seed-999 tuning, before any test-seed run)
CMA sigma tuning (seed 999, osc proxy, budget 301): mean validation
NRMSE sigma=0.05 -> 0.273, sigma=0.10 -> 0.244, sigma=0.20 -> 0.231.
**CMA sigma0 frozen at 0.20.** (Frozen osc seed-999 test for scale:
NARMA 0.285, Mackey 0.283, Lorenz 0.658, memory 0.422; CMA sigma=0.20
osc test 0.214 / 0.127 / 0.465 / 0.065.)
LSTM/GRU tuning (seed 999, mean validation NRMSE over 4 tasks):
LSTM h32/lr.003 0.528, h32/lr.01 0.427, **h64/lr.003 0.417**,
h64/lr.01 0.423. GRU **h32/lr.003 0.404**, h32/lr.01 0.408,
h64/lr.003 0.409, h64/lr.01 0.422.
**Frozen: LSTM hidden=64 lr=0.003; GRU hidden=32 lr=0.003.**
Note seed-999 val: RNNs are far better on Lorenz (~0.15-0.28) and
Mackey, far worse on delay-15 memory (~0.82-0.92) than the reservoir.
