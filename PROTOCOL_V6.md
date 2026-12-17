# V6 protocol — perturbation learning (written before running, 2026-12-18)

Americo's suggestion after BPTT failed (v5: trainable loses to frozen
0/20 paired on NARMA/Mackey/Lorenz): learn by **perturbation** —
derivative-free optimisation around the frozen reservoir, structure
and ridge readout intact, no backprop through time.

## Parameterisation
Theta (101 dims, theta=0 is exactly the frozen v0.2 reservoir):
- 48 per-oscillator log-frequency offsets (freq *= exp(offset), bound ±0.7)
- 48 per-oscillator input-coupling phase offsets (radians, bound ±π)
- 5 global log-scales: input gain, forcing gain, field alpha,
  field weight, Q factor (bound ±1)
Objective: validation MSE / train variance, ridge readout refit
(fixed lambda=1e-3) on the train segment at every evaluation.
Splits, identical for every variant incl. baselines: washout 200,
ridge train 1500, validation 500 (perturbation objective/selection
only), test 1000 (untouched until final scoring). Final ridge refit
on train+validation with lambda selection. All perturbation methods
return best-on-validation checkpoint (theta=0 included in budget).

## Methods (equal objective-evaluation budgets)
- SPSA (simultaneous perturbation, 2 evals/iter, standard gain exponents)
- NES (antithetic natural evolution strategies, 4 mirrored pairs/gen)
- (1+1)-ES evolutionary hill climbing, 1/5-rule sigma adaptation
- phase_evo: (1+1)-ES on the 48 phase offsets only (Americo's phase idea isolated)
- global_evo: (1+1)-ES on global scales only
- random: random-search control, matched perturbation scales, same budget.
  If SPSA/NES/evo do not beat random, the gain is selection, not learning.
- spsa_log: SPSA from log-spaced frequencies (does gamma init still matter?)

## Phases (compute-driven, declared up front)
Full-reservoir objective eval ≈0.9s (field step dominates); osc-only
≈0.02s. So:
- Phase A (osc): perturbation on oscillator bank only, budget 401 evals,
  20 fresh seeds 131–150, tasks NARMA-10 / Mackey+10 / Lorenz /
  delay-15. Theta dims 97–99 (forcing/alpha/field-weight) inert and
  clamped to 0. Final scores: osc test AND transfer of learned theta
  to the full reservoir (no further tuning). Baselines on same splits:
  frozen_osc, frozen_full, train_gamma (BPTT, v5 method).
- Phase B (full): direct full-reservoir perturbation, budget 81 evals,
  12 seeds 131–142, methods SPSA + (1+1)-ES + random control.
  Compared against frozen_full on the same 12 seeds (from Phase A runs).

## Hyper-parameters
Tuned on seed 999 only (outside test set), osc mode: SPSA a in
{0.005,0.02,0.08} (c=0.05), NES lr in {0.003,0.01,0.03} (sigma=0.05),
evo sigma0 in {0.02,0.05,0.15}; phase sigma0=0.3, global sigma0=0.15
fixed a priori. Chosen values then frozen for both phases. Disclosure
of chosen values in RESULTS_V6.

## Success criteria (pre-registered)
- SUPPORTED (perturbation is a working learning method here):
  best perturbation method beats frozen_osc paired sign-test p<0.05 on
  >=3/4 tasks (Phase A) AND beats random control on >=2/4, AND either
  transfer-to-full or Phase B beats frozen_full paired p<0.05 on >=2/4.
- PARTIAL: beats frozen_osc but not random (selection effect), or
  osc gains do not transfer to full reservoir.
- FAILED: no method beats frozen_osc, or validation gains evaporate
  on test (val overfitting) across tasks.
Report val-vs-test gap per method (overfitting diagnostic), paired
wins and exact two-sided sign tests. No "new kind of AI" language;
v4 verdict stands regardless. Negative results reported as-is.

## Amendment 2026-12-18 (after seed-999 tuning, before any test-seed run)
Tuning on seed 999 (osc, budget 401) chose by mean validation NRMSE:
SPSA a=0.08 (c=0.05), NES lr=0.03 (sigma=0.05), evo sigma0=0.15.
Compute on this VM (~1.5 effective cores) forced budget reductions,
declared before test results exist: Phase A budget 401->301 evals,
ablations (global_evo, spsa_log) 12 seeds 131-142 instead of 20;
Phase B budget 81->41 evals, 10 seeds 131-140. Objective ridge train
rows subsampled stride-2 (750 rows) as a cheaper proxy; final readout
fixed lambda=1e-3 for every variant (instead of lambda selection),
same for frozen baselines, so within-V6 comparisons stay fair.
