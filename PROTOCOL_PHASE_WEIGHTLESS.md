# Protocol — phase coefficients as a weightless readout head
# (written before running test seeds, 2026-12-18, scheduled explore run)

## Question
Can phase coefficients alone carry a task — i.e. replace the trained
ridge readout weights with per-oscillator phase angles of fixed equal
magnitude ("weightless" task head: the reservoir itself is already
seed-generated, so what is stored per task is the head)?

## Why this is not the already-tested phase-only perturbation
V6 phase-only input-coupling offsets did almost nothing, and theory
says why: rotating a complex oscillator whose Re/Im both reach a
retrained linear readout is an orthogonal change of basis the readout
undoes exactly (isotropic ridge included). Phase can only do work if
the readout is NOT free. So here the readout magnitudes are frozen
equal and the phases are the only per-oscillator parameters:

  yhat(t) = bias + (s/sqrt(48)) * sum_k Re[exp(-i phi_k) z_k(t)]
          = bias + (s/sqrt(48)) * sum_k (cos phi_k Re z_k + sin phi_k Im z_k)

Stored head: 48 angles + s + bias. Quantised to 4 bits/angle that is
24 bytes + 2 scalars, vs the frozen-full ridge head (528 features:
mean+scale+weights = 1585 f64, ~12.7 KB). The reservoir weights are
generated from the seed in both cases and are not stored per task;
"weightless" is claimed only for the task head, nothing more.

## Variants (all same frozen reservoir, theta=0, same splits)
Baselines / controls:
- frozen_full : v0.2/v0.5 frozen reservoir, all 528 features, ridge
  lambda=1e-3 (the shipped default head). Primary baseline.
- osc_ridge   : ridge on oscillator Re/Im only (96 weights). Isolates
  the cost of dropping field+quadratic features from the cost of the
  phase constraint itself.
- re_ridge    : ridge on Re z only (48 real weights, parameter-count
  matched to 48 phases; amplitude-style control).
- phase_random: best-of-9 (zero + 8 seeded random) phase sets, only
  s/bias fit. Control that phase *learning* matters.
- sign96      : 1-bit weights (+-1/sqrt(96)) on standardised Re/Im,
  coordinate flips. Bit-matched control (96 bits = 2-bit phases).
Phase heads (exact alternating coordinate descent, see below):
- phase_raw   : raw z_k, 48 continuous phases.
- phase_unit  : unit phasors z_k/|z_k| (amplitude discarded entirely:
  phase-only representation AND phase-only parameters).
- phase_std   : quadratures standardised on train (stored mean/scale
  counted against it; semi-weightless reference).
- phase_unit_all: unit phasors of oscillator z (48) + field spectral
  modes (168 complex pairs) = 216 phases. Tests whether the field
  features' value survives phasor-only readout.
- phase_raw_q2/q3/q4: phase_raw quantised to 4/8/16 levels per angle
  (12/18/24 bytes) then discrete coordinate polish.

## Fitting (fixed a priori, no tuning on test seeds)
Splits as V7 final: washout 200, fit on rows 0..2000 (y[200..2200]),
test rows 2000..3000 (y[2200..3200]), series 3200. Phase fitting:
alternating exact coordinate descent — given phases, s/bias by OLS;
given s/bias, each phi_k exact optimum against the residual excluding
k (unit vector proportional to s*[sum r Re z, sum r Im z]). Sweeps
until relative train-MSE improvement < 1e-12 or 100 sweeps. Restarts:
phi=0 plus 8 seeded random inits, best train MSE kept (selection on
the training objective only, never on test). Discrete polish: exact
best level per coordinate given residual, s/bias refit each sweep.
sign96: init sign of correlation, exact flips, same convergence rule.
Seed 999 smoke only (correctness/timing), no hyper-parameter changes
after seeing it beyond bug fixes.

## Benchmark
Tasks NARMA-10, Mackey-Glass +10, Lorenz x->z+5, delay-15 memory
(same generators as bench_v10). Fresh seeds 233-242 inclusive
(10 seeds; V10 is using 213-222, 223-232 reserved for its sanity).
Report per task: mean/median/max test NRMSE per variant, paired wins
of phase_raw vs phase_random and vs osc_ridge, exact two-sided sign
tests, head storage bytes. Historical v0.2/v0.3 numbers are
descriptive only (different seeds/splits); same-seed frozen_full is
the v0.2-equivalent baseline. v0.3's phase front-end was an audio
representation, not a readout head, so no like-for-like v0.3 number
exists on these tasks — stated, not papered over.

## Decision rules (pre-registered)
- STRONG (ship-worthy optional weightless head): phase_raw or
  phase_unit mean <= 1.25x frozen_full mean on >= 3/4 tasks, zero
  catastrophes (test NRMSE > 1.0), and beats phase_random paired
  >= 8/10 on >= 3/4 tasks. Only then consider repo API + store /
  AI Lounge update, and only after the concurrent V10 run lands
  (same lib.rs; do not collide).
- USEFUL (document as experimental, no store claim): phase head
  <= 2x frozen_full AND <= 1.5x osc_ridge on >= 3/4 tasks (most loss
  is dropping field/quad features, not the phase constraint).
- Quantised claim: q4 within 1.10x of continuous phase_raw mean on
  >= 3/4 tasks supports a "24-byte head" statement at whatever tier
  the continuous head reached.
- Otherwise: negative result — phase coefficients are not the key to
  a weightless head on these tasks; publish the numbers in-repo,
  no store/AI Lounge update, no "weightless" marketing language.
- No zeros-in-order, no "new kind of AI" language regardless.

## Amendment 2026-12-18 (after seed-999 explore, before any test seed)
Seed-999 smoke/explore (never a test seed) showed: equal magnitudes
force irrelevant oscillators in as noise (phase_raw train NRMSE far
above osc_ridge); ridge-phase init is a worse local optimum than
random restarts (optimiser landscape is nasty, restarts stay); greedy
subset selection over a unit-phasor pool (oscillator + coherence-pair
+ field modes) was the only variant near frozen_full on any task
(Lorenz/Mackey), and a frequency magnitude codebook mag_k ~ f_k^alpha
helped NARMA/memory. Greedy classes are not nested (1/sqrt(m)
rescaling), so train MSE can worsen as m grows: early stopping on
train MSE is required. The pool also contains dead field modes
(dealias-masked, identically zero): excluded by train RMS < 1e-12,
a structural rule, not tuned.
Added variants, same splits/seeds/decision tiers (STRONG/USEFUL now
apply to any phase variant, not only phase_raw/phase_unit):
- phase_freqcodebook: alpha in {-2,-1.5,...,2} train-selected
  (zero+2 random inits per alpha, final refit 9 inits), magnitudes
  computed from known frequencies, 1 extra stored scalar.
- phase_sel_es: greedy forward selection over 48 raw oscillator
  pairs, cap m=32, snapshot at best train MSE (early stop).
- phase_pool_sel_es: same over unit-phasor pool (48 osc + 47
  coherence pairs + alive field modes), cap m=32, early stop.
  Stored: selected indices + phases (mask-equivalent) + s + bias.
- w4_96 control: 4-bit weights (16 levels in [-1,1]) on standardised
  oscillator quadratures, init quantised osc_ridge, discrete
  coordinate polish. 48 bytes + standardisation stats. Tests whether
  phase storage beats plain weight quantisation at similar bytes.
Run mode parallelised over 4 threads (jobs independent; results
sorted in stats). No other changes.
